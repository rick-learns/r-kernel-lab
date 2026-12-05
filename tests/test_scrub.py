"""Tests for the repository scrub checker and live scan of this repository."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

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
    denylist, _ = scrub_check.load_denylist(REPO_ROOT)
    assert scrub_check.scan_repository(REPO_ROOT, denylist=denylist) == []
    if (REPO_ROOT / ".git").exists():
        assert scrub_check.scan_git_log(REPO_ROOT, denylist=denylist) == []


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


def test_allows_dependabot_signoff_but_not_other_addresses_at_that_domain() -> None:
    domain = "github" + ".com"
    sample = f"Signed-off-by: dependabot[bot] <support@{domain}>\nother = 'someone@{domain}'\n"
    violations = scrub_check.scan_text(sample, "git-commit:synthetic")
    assert [v.line for v in violations] == [2]


def test_detects_thread_links() -> None:
    sample = "ref = 'convers" + "ation://1234-5678'\n"
    violations = scrub_check.scan_text(sample, "synthetic.py")
    assert [v.rule for v in violations] == ["thread-link"]


def test_parse_denylist_matches_normalized_tokens_ints_and_substrings() -> None:
    denylist = scrub_check.parse_denylist(
        "# comment line\n\nsecret-host-99\n0xCAFEBABE\ninternal phrase!\n"
    )
    sample = (
        "a = 'SECRET-HOST-99'\n"
        "b = 'secret_host_99'\n"
        "c = 'SecretHost99'\n"
        "val_hex = 0xCAFE_BABE\n"
        "val_dec = 3_405_691_582\n"
        "note = 'contains INTERNAL PHRASE! here'\n"
    )
    violations = scrub_check.scan_text(sample, "synthetic.py", denylist=denylist)
    assert [(v.line, v.rule) for v in violations] == [
        (1, "blocked-token"),
        (2, "blocked-token"),
        (3, "blocked-token"),
        (4, "blocked-constant"),
        (5, "blocked-constant"),
        (6, "blocked-pattern"),
    ]


def test_require_denylist_fails_closed_when_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "clean.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.delenv("SCRUB_DENYLIST", raising=False)
    assert scrub_check.main(["--require-denylist", str(tmp_path)]) == 2


def test_require_denylist_loads_env_and_local_file_and_skips_local_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "clean.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setenv("SCRUB_DENYLIST", "forbidden-token\n")
    assert scrub_check.main(["--require-denylist", str(tmp_path)]) == 0

    (tmp_path / "leak.py").write_text("y = 'forbidden_token'\n", encoding="utf-8")
    assert scrub_check.main(["--require-denylist", str(tmp_path)]) == 1
    (tmp_path / "leak.py").unlink()

    monkeypatch.delenv("SCRUB_DENYLIST", raising=False)
    (tmp_path / ".scrub-denylist").write_text("forbidden-token\n", encoding="utf-8")
    # Local .scrub-denylist itself must be skipped when scanning the tree.
    assert scrub_check.main(["--require-denylist", str(tmp_path)]) == 0
