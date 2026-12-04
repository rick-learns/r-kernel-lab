"""Sealed verification runner executing serialized programs over test suites."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kernel_lab.audit import AuditPolicy
from kernel_lab.isa import Engine, MachineConfig, Program, validate_program
from kernel_lab.verify._sealed_worker import encode_config, evaluate_case
from kernel_lab.verify.cases import CaseKind, TestCase
from kernel_lab.verify.scoring import CaseResult, ScoreSummary, score_results


class VerificationError(RuntimeError):
    """Raised when the sealed verification harness itself crashes or times out."""


@dataclass(frozen=True)
class VerificationReport:
    """Complete verification artifact: score summary, per-case outcomes, and content digest."""

    summary: ScoreSummary
    case_results: tuple[CaseResult, ...]
    program_sha256: str
    isolated: bool


def program_digest(program: Program) -> str:
    """Compute a deterministic SHA-256 digest of a serialized Program."""
    canonical = json.dumps(program.to_json_obj(), separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _parse_case_result(raw: dict[str, Any]) -> CaseResult:
    return CaseResult(
        name=str(raw["name"]),
        kind=CaseKind(raw["kind"]),
        passed=bool(raw["passed"]),
        cycles=None if raw["cycles"] is None else int(raw["cycles"]),
        error=None if raw["error"] is None else str(raw["error"]),
        mismatches=int(raw.get("mismatches", 0)),
    )


def _encode_policy(policy: AuditPolicy | None) -> dict[str, bool] | None:
    if policy is None:
        return None
    return {
        "allow_read_old": policy.allow_read_old,
        "allow_unwritten_scratch": policy.allow_unwritten_scratch,
        "require_jump_free": policy.require_jump_free,
    }


def _run_sealed_chunk(
    work_dir: Path,
    chunk_id: int,
    program_json: list[dict[str, list[list[Any]]]],
    config_json: dict[str, Any],
    cases: Sequence[TestCase],
    *,
    timeout_seconds: float,
    audit_policy: AuditPolicy | None,
) -> list[CaseResult]:
    in_path = work_dir / f"chunk_{chunk_id}.in.json"
    out_path = work_dir / f"chunk_{chunk_id}.out.json"
    payload = {
        "config": config_json,
        "program": program_json,
        "audit_policy": _encode_policy(audit_policy),
        "cases": [c.to_json_obj() for c in cases],
    }
    in_path.write_text(json.dumps(payload), encoding="utf-8")

    cmd = [
        sys.executable,
        "-I",
        "-B",
        "-m",
        "kernel_lab.verify._sealed_worker",
        str(in_path),
        str(out_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise VerificationError(
            f"sealed worker chunk {chunk_id} timed out after {timeout_seconds}s"
        ) from exc

    if proc.returncode != 0:
        detail = proc.stderr.strip()[-400:] or f"exit code {proc.returncode}"
        raise VerificationError(f"sealed worker chunk {chunk_id} failed: {detail}")

    raw_results = json.loads(out_path.read_text(encoding="utf-8"))
    return [_parse_case_result(item) for item in raw_results]


class SealedRunner:
    """Runs serialized VLIW programs in isolated subprocesses (or in-process for fast loops)."""

    def __init__(
        self,
        config: MachineConfig,
        *,
        isolated: bool = True,
        workers: int = 1,
        timeout_seconds: float = 60.0,
        audit_policy: AuditPolicy | None = None,
    ) -> None:
        if workers < 1:
            raise ValueError(f"workers must be >= 1, got {workers}")
        if timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}")
        self.config = config
        self.isolated = isolated
        self.workers = workers
        self.timeout_seconds = timeout_seconds
        self.audit_policy = audit_policy

    def run_cases(self, program: Program, cases: Sequence[TestCase]) -> list[CaseResult]:
        """Execute all cases against a pre-validated program, preserving case order."""
        if not cases:
            return []

        if not self.isolated:
            return [
                _parse_case_result(
                    evaluate_case(
                        program,
                        self.config,
                        case,
                        audit_policy=self.audit_policy,
                    )
                )
                for case in cases
            ]

        program_json = program.to_json_obj()
        config_json = encode_config(self.config)
        n_workers = min(self.workers, len(cases))
        chunk_size = -(-len(cases) // n_workers)
        chunks = [cases[i : i + chunk_size] for i in range(0, len(cases), chunk_size)]

        with tempfile.TemporaryDirectory(prefix="kernel_lab_verify_") as tmp:
            work_dir = Path(tmp)
            if len(chunks) == 1:
                return _run_sealed_chunk(
                    work_dir,
                    0,
                    program_json,
                    config_json,
                    chunks[0],
                    timeout_seconds=self.timeout_seconds,
                    audit_policy=self.audit_policy,
                )

            with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
                futures = [
                    pool.submit(
                        _run_sealed_chunk,
                        work_dir,
                        idx,
                        program_json,
                        config_json,
                        chunk,
                        timeout_seconds=self.timeout_seconds,
                        audit_policy=self.audit_policy,
                    )
                    for idx, chunk in enumerate(chunks)
                ]
                ordered: list[CaseResult] = []
                for fut in futures:
                    ordered.extend(fut.result())
                return ordered


def verify_program(
    program: Program,
    config: MachineConfig,
    cases: Sequence[TestCase],
    *,
    isolated: bool = True,
    workers: int = 1,
    timeout_seconds: float = 60.0,
    audit_policy: AuditPolicy | None = None,
    score_all_cases_for_jumps: bool = False,
) -> VerificationReport:
    """Validate, execute (sealed by default), and score a Program over a test suite."""
    facts = validate_program(program, config)
    digest = program_digest(program)
    runner = SealedRunner(
        config,
        isolated=isolated,
        workers=workers,
        timeout_seconds=timeout_seconds,
        audit_policy=audit_policy,
    )
    results = runner.run_cases(program, cases)
    all_unit_latency = all(config.latency(eng) == 1 for eng in Engine)
    summary = score_results(
        results,
        facts,
        strict_static_match=all_unit_latency,
        score_all_cases_for_jumps=score_all_cases_for_jumps,
    )
    return VerificationReport(
        summary=summary,
        case_results=tuple(results),
        program_sha256=digest,
        isolated=isolated,
    )
