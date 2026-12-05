"""Repository hygiene check enforcing scrub rules against leaked paths, emails,
thread links, and external private denylist entries.

Private denylist entries are NEVER stored in tracked source code. At runtime they
are loaded from (in order):
1. ``--denylist-file <path>`` if supplied;
2. The ``SCRUB_DENYLIST`` environment variable (newline-separated entries);
3. A local gitignored ``.scrub-denylist`` file at the repository root, if present.

Use ``--require-denylist`` (enabled in CI) to fail closed when no private denylist
entries are provided.

Note:
- ``--git-log`` scans commit messages across git history, not historical diffs.
- Bare hex constants without a ``0x`` prefix (e.g. 8 hex digits in a string or comment) are
  not matched by ``INT_LITERAL_RE``; to block bare hex forms, also add each constant as a
  plain token line in the runtime denylist secret.

Usage:
    python scripts/scrub_check.py [--git-log] [--require-denylist] [root_dir]
"""

from __future__ import annotations

import argparse
import os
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
SKIP_FILES: frozenset[str] = frozenset({".scrub-denylist"})

HOME_PATH_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_])/(?:home|Users)/[A-Za-z0-9._-]+|[A-Za-z]:\\+Users\\+[A-Za-z0-9._-]+)"
)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
ALLOWED_EMAIL_DOMAINS: frozenset[str] = frozenset(
    {"example.com", "example.org", "example.net", "example.edu"}
)
# Exact non-personal addresses allowed anywhere (commit co-author and bot sign-off trailers).
ALLOWED_EMAILS: frozenset[str] = frozenset({"noreply@anthropic.com", "support@github.com"})
THREAD_LINK_RE = re.compile(
    r"(?:\.t3" + r"/scratch|convers" + r"ation://|side" + r"car://|\bmcp:[0-9a-f]{8}-[0-9a-f]{4}-)",
    re.IGNORECASE,
)

HYPHEN_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
INT_LITERAL_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:0[xX][0-9a-fA-F][0-9a-fA-F_]*|\d[\d_]{3,})(?![A-Za-z0-9_])"
)
SINGLE_TOKEN_ENTRY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

ENV_DENYLIST_VAR = "SCRUB_DENYLIST"
LOCAL_DENYLIST_NAME = ".scrub-denylist"


@dataclass(frozen=True)
class Denylist:
    """Parsed runtime denylist containing normalized tokens, integers, and literal substrings."""

    tokens: frozenset[str] = frozenset()
    ints: frozenset[int] = frozenset()
    substrings: frozenset[str] = frozenset()

    @property
    def is_empty(self) -> bool:
        return not (self.tokens or self.ints or self.substrings)

    @property
    def entry_count(self) -> int:
        return len(self.tokens) + len(self.ints) + len(self.substrings)


@dataclass(frozen=True)
class ScrubViolation:
    """Single hygiene violation discovered in a repository file or commit message."""

    path: str
    line: int
    rule: str
    detail: str


def normalize_token(value: str) -> str:
    """Lowercase a token and strip hyphens/underscores so spelling variants match."""
    return re.sub(r"[-_]", "", value.lower())


def parse_denylist(text: str) -> Denylist:
    """Parse newline-separated denylist entries (ignoring blank lines and '#' comments).

    - Integer literals (decimal or 0x hex, optional '_' digit separators) match any
      equivalent integer literal regardless of base or separators.
    - Single identifier/hyphenated tokens match case-insensitively with '-'/'_' stripped.
    - Multi-word or punctuation entries match case-insensitively as substrings.
    """
    tokens: set[str] = set()
    ints: set[int] = set()
    substrings: set[str] = set()

    for raw_line in text.splitlines():
        entry = raw_line.strip()
        if not entry or entry.startswith("#"):
            continue
        cleaned_int = entry.replace("_", "")
        if re.fullmatch(r"(?:0[xX][0-9a-fA-F]+|\d+)", cleaned_int):
            ints.add(int(cleaned_int, 0))
            continue
        if SINGLE_TOKEN_ENTRY_RE.fullmatch(entry):
            norm = normalize_token(entry)
            if norm:
                tokens.add(norm)
            continue
        substrings.add(entry.lower())

    return Denylist(
        tokens=frozenset(tokens),
        ints=frozenset(ints),
        substrings=frozenset(substrings),
    )


def load_denylist(
    root: Path,
    *,
    env_var: str = ENV_DENYLIST_VAR,
    denylist_file: Path | None = None,
) -> tuple[Denylist, str]:
    """Load runtime denylist from file, env var, or local gitignored .scrub-denylist.

    Returns ``(denylist, source_description)``.
    """
    if denylist_file is not None:
        if not denylist_file.is_file():
            raise FileNotFoundError(f"denylist file not found: {denylist_file}")
        return parse_denylist(denylist_file.read_text(encoding="utf-8")), f"file:{denylist_file}"

    env_value = os.environ.get(env_var, "")
    if env_value.strip():
        return parse_denylist(env_value), f"env:{env_var}"

    local_path = root / LOCAL_DENYLIST_NAME
    if local_path.is_file():
        return parse_denylist(local_path.read_text(encoding="utf-8")), f"file:{LOCAL_DENYLIST_NAME}"

    return Denylist(), "none"


def scan_text(
    text: str,
    rel_path: str,
    *,
    denylist: Denylist | None = None,
) -> list[ScrubViolation]:
    """Scan a single text payload and return all detected scrub violations."""
    active = denylist or Denylist()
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

        if active.tokens:
            seen_tokens: set[str] = set()
            for regex in (HYPHEN_TOKEN_RE, WORD_TOKEN_RE):
                for tok in regex.findall(line):
                    norm = normalize_token(tok)
                    if not norm or norm in seen_tokens:
                        continue
                    seen_tokens.add(norm)
                    if norm in active.tokens:
                        violations.append(
                            ScrubViolation(
                                rel_path,
                                lineno,
                                "blocked-token",
                                "matches private denylist token",
                            )
                        )

        if active.ints:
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
                if val in active.ints:
                    violations.append(
                        ScrubViolation(
                            rel_path,
                            lineno,
                            "blocked-constant",
                            "matches private denylist constant",
                        )
                    )

        if active.substrings:
            lowered = line.lower()
            for sub in active.substrings:
                if sub in lowered:
                    violations.append(
                        ScrubViolation(
                            rel_path,
                            lineno,
                            "blocked-pattern",
                            "matches private denylist pattern",
                        )
                    )
                    break

    return violations


def iter_repo_files(root: Path) -> Iterable[Path]:
    """Yield all non-skipped regular files under root."""
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in rel_parts):
            continue
        if path.name in SKIP_FILES:
            continue
        yield path


def scan_repository(
    root: Path,
    *,
    denylist: Denylist | None = None,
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
        violations.extend(scan_text(text, rel, denylist=denylist))
    return violations


def scan_git_log(
    root: Path,
    *,
    denylist: Denylist | None = None,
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
        violations.extend(scan_text(body, f"git-commit:{sha[:12]}", denylist=denylist))
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run repository scrub hygiene checks.")
    parser.add_argument("root", nargs="?", default=None, help="Repository root directory.")
    parser.add_argument(
        "--git-log",
        action="store_true",
        help="Also scan git commit messages via git log.",
    )
    parser.add_argument(
        "--denylist-file",
        type=Path,
        default=None,
        help="Explicit path to a newline-separated denylist file.",
    )
    parser.add_argument(
        "--require-denylist",
        action="store_true",
        help="Fail closed if no private denylist entries were loaded (used in CI).",
    )
    parsed = parser.parse_args(argv)
    root = Path(parsed.root).resolve() if parsed.root else Path(__file__).resolve().parents[1]

    try:
        denylist, source = load_denylist(root, denylist_file=parsed.denylist_file)
    except FileNotFoundError as exc:
        print(f"scrub_check error: {exc}", file=sys.stderr)
        return 2

    if parsed.require_denylist and denylist.is_empty:
        print(
            f"scrub_check failed: --require-denylist set, but neither {ENV_DENYLIST_VAR} "
            f"nor {LOCAL_DENYLIST_NAME} supplied any denylist entries",
            file=sys.stderr,
        )
        return 2

    violations = scan_repository(root, denylist=denylist)
    if parsed.git_log:
        violations.extend(scan_git_log(root, denylist=denylist))

    if violations:
        for v in violations:
            print(f"{v.path}:{v.line}: [{v.rule}] {v.detail}", file=sys.stderr)
        print(f"scrub_check failed: {len(violations)} violation(s)", file=sys.stderr)
        return 1
    scope = "tree + git log" if parsed.git_log else "tree"
    print(
        f"scrub_check passed ({scope}, denylist={source} [{denylist.entry_count} entries]): "
        f"{root.name} is clean"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
