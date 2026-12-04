"""Sealed verification runner executing serialized programs over test suites."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kernel_lab.audit import AuditPolicy, audit_static_validated
from kernel_lab.isa import MachineConfig, Program, ValidatedProgram, validate_program
from kernel_lab.verify.cases import CaseKind, TestCase
from kernel_lab.verify.codec import (
    config_digest,
    encode_config,
    encode_policy,
    evaluate_case,
    program_digest,
)
from kernel_lab.verify.scoring import CaseResult, ScoreSummary, score_results


class VerificationError(RuntimeError):
    """Raised when the sealed verification harness itself crashes or times out."""


@dataclass(frozen=True)
class VerificationReport:
    """Complete verification artifact: score summary, per-case outcomes, and content digests."""

    summary: ScoreSummary
    case_results: tuple[CaseResult, ...]
    program_sha256: str
    config_sha256: str
    isolated: bool


def _parse_case_result(raw: dict[str, Any]) -> CaseResult:
    return CaseResult(
        name=str(raw["name"]),
        kind=CaseKind(raw["kind"]),
        passed=bool(raw["passed"]),
        cycles=None if raw["cycles"] is None else int(raw["cycles"]),
        error=None if raw["error"] is None else str(raw["error"]),
        mismatches=int(raw.get("mismatches", 0)),
    )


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
        "audit_policy": encode_policy(audit_policy),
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

    def run_cases(
        self,
        validated: ValidatedProgram,
        cases: Sequence[TestCase],
    ) -> list[CaseResult]:
        """Execute all cases against a ValidatedProgram, preserving case order."""
        if validated.config != self.config:
            raise ValueError("ValidatedProgram config does not match SealedRunner config")
        if not cases:
            return []

        if not self.isolated:
            return [
                _parse_case_result(
                    evaluate_case(
                        validated,
                        case,
                        audit_policy=self.audit_policy,
                    )
                )
                for case in cases
            ]

        program_json = validated.program.to_json_obj()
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
) -> VerificationReport:
    """Validate, audit (if requested), execute (sealed by default), and score a Program."""
    validated = validate_program(program, config)
    facts = validated.facts
    p_digest = program_digest(program)
    c_digest = config_digest(config)

    if audit_policy is not None:
        static_report = audit_static_validated(validated, policy=audit_policy)
        if not static_report.ok:
            mode = "fixed" if facts.jump_free else "worst-case-observed"
            failed_summary = ScoreSummary(
                verdict="failed",
                jump_free=facts.jump_free,
                score=None,
                score_mode=mode,
                total_cases=len(cases),
                passed_cases=0,
                failed_cases=len(cases),
                random_distribution=None,
                edge_cycles={},
                forced_cycles={},
                facts=facts,
                failure_reason=f"static audit failed: {'; '.join(static_report.issues)}",
            )
            return VerificationReport(
                summary=failed_summary,
                case_results=(),
                program_sha256=p_digest,
                config_sha256=c_digest,
                isolated=isolated,
            )

    runner = SealedRunner(
        config,
        isolated=isolated,
        workers=workers,
        timeout_seconds=timeout_seconds,
        audit_policy=audit_policy,
    )
    results = runner.run_cases(validated, cases)
    summary = score_results(results, facts, strict_static_match=True)
    return VerificationReport(
        summary=summary,
        case_results=tuple(results),
        program_sha256=p_digest,
        config_sha256=c_digest,
        isolated=isolated,
    )
