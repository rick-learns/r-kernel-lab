"""Structured pipeline reports and human-/JSON-readable formatting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kernel_lab.audit import StaticAuditReport
from kernel_lab.bounds import BoundsReport
from kernel_lab.isa import Engine
from kernel_lab.pack import PackResult
from kernel_lab.verify import VerificationReport


@dataclass(frozen=True)
class PipelineReport:
    """End-to-end result of running a KernelDesign through graph -> bounds -> pack -> verify."""

    design_name: str
    config_name: str
    node_count: int
    engine_counts: dict[Engine, int]
    bounds: BoundsReport
    pack: PackResult
    static_audit: StaticAuditReport
    verification: VerificationReport
    base_seed: int | None = None

    @property
    def bound_consistent(self) -> bool:
        """True iff a verified score exists and is at least ``bounds.overall_bound``."""
        score = self.verification.summary.score
        return score is not None and score >= self.bounds.overall_bound

    @property
    def score_matches_pack(self) -> bool:
        """True iff the verified cycle score matches ``pack.total_cycles``."""
        return self.verification.summary.score == self.pack.total_cycles

    @property
    def accepted(self) -> bool:
        return (
            self.static_audit.ok
            and self.verification.summary.accepted
            and self.bound_consistent
            and self.score_matches_pack
        )

    @property
    def gap_to_bound(self) -> int:
        return self.pack.total_cycles - self.bounds.overall_bound

    @property
    def efficiency(self) -> float:
        if self.pack.total_cycles <= 0:
            return 1.0
        return round(self.bounds.overall_bound / self.pack.total_cycles, 4)


def format_report(report: PipelineReport) -> str:
    """Render a concise, human-readable summary table for a PipelineReport."""
    counts_str = ", ".join(
        f"{eng.value}={report.engine_counts[eng]}" for eng in Engine if report.engine_counts[eng]
    )
    binding_str = ", ".join(report.bounds.binding)
    verdict = report.verification.summary.verdict.upper()
    score = report.verification.summary.score

    lines = [
        f"Design: {report.design_name} on {report.config_name}",
        f"Graph:  {report.node_count} ops ({counts_str})",
        "Bounds:",
    ]
    for b in report.bounds.all_bounds():
        lines.append(f"  - {b.name:<14s}: {b.lower_bound:>4d}  ({b.detail})")
    lines.extend(
        [
            f"Overall lower bound: {report.bounds.overall_bound} cycles (binding: {binding_str})",
            (
                f"Packed: {report.pack.total_cycles} cycles "
                f"(policy={report.pack.policy_name}, gap=+{report.gap_to_bound}, "
                f"eff={report.efficiency * 100:.1f}%, scalarized={report.pack.scalarized_nodes})"
            ),
            (
                f"Audit:  {'OK' if report.static_audit.ok else 'FAIL'} "
                f"(VE util={report.static_audit.ve_utilization * 100:.1f}%, "
                f"unwritten={len(report.static_audit.unwritten_reads)})"
            ),
            (
                f"Verify: {verdict} score={score} "
                f"({report.verification.summary.passed_cases}/"
                f"{report.verification.summary.total_cases} cases, "
                f"isolated={report.verification.isolated}, seed={report.base_seed})"
            ),
            (
                f"Digest: prog={report.verification.program_sha256[:12]} "
                f"cfg={report.verification.config_sha256[:12]}"
            ),
        ]
    )
    if report.verification.summary.accepted and not report.bound_consistent:
        lines.append(
            f"Check:  INCONSISTENT bound ({report.bounds.overall_bound}) > verified score ({score})"
        )
    if report.verification.summary.accepted and not report.score_matches_pack:
        lines.append(
            f"Check:  INCONSISTENT packed ({report.pack.total_cycles}) != verified score ({score})"
        )
    if report.verification.summary.failure_reason:
        lines.append(f"Reason: {report.verification.summary.failure_reason}")
    return "\n".join(lines)


def report_to_dict(report: PipelineReport) -> dict[str, Any]:
    """Convert a PipelineReport to a plain JSON-serializable dictionary."""
    return {
        "design_name": report.design_name,
        "config_name": report.config_name,
        "accepted": report.accepted,
        "bound_consistent": report.bound_consistent,
        "score_matches_pack": report.score_matches_pack,
        "node_count": report.node_count,
        "engine_counts": {eng.value: report.engine_counts[eng] for eng in Engine},
        "overall_bound": report.bounds.overall_bound,
        "binding": list(report.bounds.binding),
        "bounds": {b.name: b.lower_bound for b in report.bounds.all_bounds()},
        "packed_cycles": report.pack.total_cycles,
        "policy": report.pack.policy_name,
        "gap_to_bound": report.gap_to_bound,
        "efficiency": report.efficiency,
        "scalarized_nodes": report.pack.scalarized_nodes,
        "static_audit_ok": report.static_audit.ok,
        "ve_utilization": round(report.static_audit.ve_utilization, 4),
        "verification_verdict": report.verification.summary.verdict,
        "verification_score": report.verification.summary.score,
        "passed_cases": report.verification.summary.passed_cases,
        "total_cases": report.verification.summary.total_cases,
        "program_sha256": report.verification.program_sha256,
        "config_sha256": report.verification.config_sha256,
        "base_seed": report.base_seed,
    }
