"""Tests for the repository scrub checker and live scan of this repository."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_scrub_module() -> ModuleType:
    script_path = REPO_ROOT / "scripts" / "scrub_check.py"
    spec = importlib.util.spec_from_file_location("scrub_check", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["scrub_check"] = mod
    spec.loader.exec_module(mod)
    return mod


scrub_check = _load_scrub_module()


def test_repository_and_git_log_pass_scrub_check() -> None:
    assert scrub_check.scan_repository(REPO_ROOT) == []
    if (REPO_ROOT / ".git").exists():
        assert scrub_check.scan_git_log(REPO_ROOT) == []


def test_detects_home_paths() -> None:
    sample = "path = '/" + "home/alice/work'\nwin = 'C:\\\\" + "Users\\\\bob\\\\repo'\n"
    violations = scrub_check.scan_text(sample, "synthetic.py")
    assert [v.rule for v in violations] == ["home-path", "home-path"]


def test_detects_non_example_emails_and_allows_rfc2606() -> None:
    sample = "bad = 'dev" + "@real-company.io'\ngood = 'doc@example.com'\n"
    violations = scrub_check.scan_text(sample, "synthetic.py")
    assert len(violations) == 1
    assert violations[0].rule == "email"
    assert violations[0].line == 1


def test_allows_coauthor_noreply_but_not_other_addresses_at_that_domain() -> None:
    domain = "anthropic" + ".com"
    sample = f"Co-Authored-By: Bot <noreply@{domain}>\nother = 'someone@{domain}'\n"
    violations = scrub_check.scan_text(sample, "synthetic.py")
    assert [v.line for v in violations] == [2]


def test_detects_thread_links() -> None:
    sample = "ref = 'convers" + "ation://1234-5678'\n"
    violations = scrub_check.scan_text(sample, "synthetic.py")
    assert [v.rule for v in violations] == ["thread-link"]


def test_detects_normalized_tokens_and_digit_separated_constants() -> None:
    tok_digest = scrub_check.digest("tok", "secret-host-99")
    int_digest = scrub_check.digest("int", str(0xCAFEBABE))
    sample = (
        "a = 'SECRET-HOST-99'\n"
        "b = 'secret_host_99'\n"
        "c = 'SecretHost99'\n"
        "val_hex = 0xCAFE_BABE\n"
        "val_dec = 3_405_691_582\n"
    )
    violations = scrub_check.scan_text(
        sample,
        "synthetic.py",
        blocked_tokens=frozenset({tok_digest}),
        blocked_ints=frozenset({int_digest}),
    )
    assert [(v.line, v.rule) for v in violations] == [
        (1, "blocked-token"),
        (2, "blocked-token"),
        (3, "blocked-token"),
        (4, "blocked-constant"),
        (5, "blocked-constant"),
    ]
