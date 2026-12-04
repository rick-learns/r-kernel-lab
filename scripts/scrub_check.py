"""Repository hygiene check enforcing scrub rules against leaked paths, emails,
thread links, blocked host/project tokens, and blocked workload constants.

Note: ``--git-log`` scans commit messages across git history, not historical diffs.

Usage:
    python scripts/scrub_check.py [--git-log] [root_dir]
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        "dist",
        "build",
    }
)

HOME_PATH_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_])/(?:home|Users)/[A-Za-z0-9._-]+|[A-Za-z]:\\+Users\\+[A-Za-z0-9._-]+)"
)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
ALLOWED_EMAIL_DOMAINS: frozenset[str] = frozenset(
    {"example.com", "example.org", "example.net", "example.edu"}
)
# Exact non-personal addresses allowed anywhere (commit co-author trailers).
ALLOWED_EMAILS: frozenset[str] = frozenset({"noreply@anthropic.com"})
THREAD_LINK_RE = re.compile(
    r"(?:\.t3" + r"/scratch|convers" + r"ation://|side" + r"car://|\bmcp:[0-9a-f]{8}-[0-9a-f]{4}-)",
    re.IGNORECASE,
)

HYPHEN_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
INT_LITERAL_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:0[xX][0-9a-fA-F][0-9a-fA-F_]*|\d[\d_]{3,})(?![A-Za-z0-9_])"
)

# Opaque 16-hex-char SHA-256 prefixes (domain-tagged as "tok:<normalized>" with '-' and '_'
# stripped and lowercased, or "int:<decimal>") so the denylist contains no literal hostnames,
# external project names, or workload constants.
BLOCKED_TOKEN_DIGESTS: frozenset[str] = frozenset(
    {
        "0000000000000000",
        "0000000000000000",
        "0000000000000000",
        "0000000000000000",
        "0000000000000000",
        "0000000000000000",
        "0000000000000000",
        "0000000000000000",
        "0000000000000000",
        "0000000000000000",
        "0000000000000000",
        "0000000000000000",
        "0000000000000000",
        "0000000000000000",
    }
)

BLOCKED_INT_DIGESTS: frozenset[str] = frozenset(
    {
        "0000000000000000",
        "0000000000000000",
        "0000000000000000",
        "0000000000000000",
        "0000000000000000",
        "0000000000000000",
    }
)


@dataclass(frozen=True)
class ScrubViolation:
    """Single hygiene violation discovered in a repository file or commit message."""

    path: str
    line: int
    rule: str
    detail: str


def normalize_token(value: str) -> str:
    """Lowercase a token and strip hyphens/underscores so all spelling variants match."""
    return re.sub(r"[-_]", "", value.lower())


def digest(domain: str, value: str) -> str:
    """Return a short domain-tagged SHA-256 prefix."""
    normalized = normalize_token(value) if domain == "tok" else value
    return hashlib.sha256(f"{domain}:{normalized}".encode()).hexdigest()[:16]


def scan_text(
    text: str,
    rel_path: str,
    *,
    blocked_tokens: frozenset[str] = BLOCKED_TOKEN_DIGESTS,
    blocked_ints: frozenset[str] = BLOCKED_INT_DIGESTS,
) -> list[ScrubViolation]:
    """Scan a single text payload and return all detected scrub violations."""
    violations: list[ScrubViolation] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if HOME_PATH_RE.search(line):
            violations.append(
                ScrubViolation(rel_path, lineno, "home-path", "contains local home path")
            )
        for match in EMAIL_RE.finditer(line):
            domain = match.group(1).lower()
            if match.group(0).lower() in ALLOWED_EMAILS:
                continue
            if domain not in ALLOWED_EMAIL_DOMAINS:
                violations.append(
                    ScrubViolation(rel_path, lineno, "email", f"non-example email domain: {domain}")
                )
        if THREAD_LINK_RE.search(line):
            violations.append(
                ScrubViolation(rel_path, lineno, "thread-link", "contains internal thread/scratch")
            )

        seen_tokens: set[str] = set()
        for regex in (HYPHEN_TOKEN_RE, WORD_TOKEN_RE):
            for tok in regex.findall(line):
                norm = normalize_token(tok)
                if not norm or norm in seen_tokens:
                    continue
                seen_tokens.add(norm)
                tok_hash = digest("tok", norm)
                if tok_hash in blocked_tokens:
                    violations.append(
                        ScrubViolation(
                            rel_path,
                            lineno,
                            "blocked-token",
                            f"matches blocked token digest {tok_hash}",
                        )
                    )

        seen_ints: set[int] = set()
        for raw in INT_LITERAL_RE.findall(line):
            cleaned = raw.replace("_", "")
            try:
                val = int(cleaned, 0)
            except ValueError:
                continue
            if val in seen_ints:
                continue
            seen_ints.add(val)
            int_hash = digest("int", str(val))
            if int_hash in blocked_ints:
                violations.append(
                    ScrubViolation(
                        rel_path,
                        lineno,
                        "blocked-constant",
                        f"matches blocked constant digest {int_hash}",
                    )
                )
    return violations


def iter_repo_files(root: Path) -> Iterable[Path]:
    """Yield all non-skipped regular files under root."""
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in rel_parts):
            continue
        yield path


def scan_repository(
    root: Path,
    *,
    blocked_tokens: frozenset[str] = BLOCKED_TOKEN_DIGESTS,
    blocked_ints: frozenset[str] = BLOCKED_INT_DIGESTS,
) -> list[ScrubViolation]:
    """Scan every UTF-8 text file in root and return all violations."""
    violations: list[ScrubViolation] = []
    for path in iter_repo_files(root):
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw:
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        rel = path.relative_to(root).as_posix()
        violations.extend(
            scan_text(
                text,
                rel,
                blocked_tokens=blocked_tokens,
                blocked_ints=blocked_ints,
            )
        )
    return violations


def scan_git_log(
    root: Path,
    *,
    blocked_tokens: frozenset[str] = BLOCKED_TOKEN_DIGESTS,
    blocked_ints: frozenset[str] = BLOCKED_INT_DIGESTS,
) -> list[ScrubViolation]:
    """Scan all reachable git commit messages under root."""
    proc = subprocess.run(
        ["git", "-C", str(root), "log", "--format=%H%x00%B%x1e"],
        capture_output=True,
        text=True,
        check=True,
    )
    violations: list[ScrubViolation] = []
    for entry in proc.stdout.split("\x1e"):
        entry = entry.strip("\n")
        if not entry or "\x00" not in entry:
            continue
        sha, body = entry.split("\x00", 1)
        violations.extend(
            scan_text(
                body,
                f"git-commit:{sha[:12]}",
                blocked_tokens=blocked_tokens,
                blocked_ints=blocked_ints,
            )
        )
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run repository scrub hygiene checks.")
    parser.add_argument("root", nargs="?", default=None, help="Repository root directory.")
    parser.add_argument(
        "--git-log",
        action="store_true",
        help="Also scan git commit messages via git log.",
    )
    parsed = parser.parse_args(argv)
    root = Path(parsed.root).resolve() if parsed.root else Path(__file__).resolve().parents[1]

    violations = scan_repository(root)
    if parsed.git_log:
        violations.extend(scan_git_log(root))

    if violations:
        for v in violations:
            print(f"{v.path}:{v.line}: [{v.rule}] {v.detail}", file=sys.stderr)
        print(f"scrub_check failed: {len(violations)} violation(s)", file=sys.stderr)
        return 1
    scope = "tree + git log" if parsed.git_log else "tree"
    print(f"scrub_check passed ({scope}): {root.name} is clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
