"""Cycle distribution summaries and jump-aware worst-case scoring."""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from kernel_lab.isa import ProgramFacts
from kernel_lab.verify.cases import CaseKind


@dataclass(frozen=True)
class CaseResult:
    """Outcome of executing a single verification TestCase."""

    name: str
    kind: CaseKind
    passed: bool
    cycles: int | None
    error: str | None = None
    mismatches: int = 0


@dataclass(frozen=True)
class CycleDistribution:
    """Summary statistics over a non-empty sequence of cycle counts."""

    count: int
    minimum: int
    median: float
    mean: float
    p95: int
    p99: int
    maximum: int
    histogram: dict[int, int]


@dataclass(frozen=True)
class ScoreSummary:
    """Aggregated verification verdict and jump-aware cycle score."""

    verdict: str
    jump_free: bool
    score: int | None
    score_mode: str
    total_cases: int
    passed_cases: int
    failed_cases: int
    random_distribution: CycleDistribution | None
    edge_cycles: dict[str, int]
    forced_cycles: dict[str, int]
    facts: ProgramFacts
    failure_reason: str | None = None

    @property
    def accepted(self) -> bool:
        return self.verdict == "accepted"


def compute_distribution(cycles: Sequence[int]) -> CycleDistribution:
    """Compute quantiles, summary statistics, and histogram over cycle counts."""
    if not cycles:
        raise ValueError("cycles must be non-empty")
    ordered = sorted(cycles)
    n = len(ordered)

    def quantile(q: float) -> int:
        idx = min(n - 1, int(q * n))
        return ordered[idx]

    hist: dict[int, int] = {}
    for c in ordered:
        hist[c] = hist.get(c, 0) + 1

    return CycleDistribution(
        count=n,
        minimum=ordered[0],
        median=float(statistics.median(ordered)),
        mean=round(statistics.fmean(ordered), 2),
        p95=quantile(0.95),
        p99=quantile(0.99),
        maximum=ordered[-1],
        histogram=hist,
    )


def score_results(
    results: Sequence[CaseResult],
    facts: ProgramFacts,
    *,
    strict_static_match: bool = True,
    score_all_cases_for_jumps: bool = False,
) -> ScoreSummary:
    """Compute a jump-aware score summary from per-case results and static ProgramFacts.

    Scoring rules:
    - Every case (random, edge, forced) must complete without error and match expected outputs.
    - For jump-free programs: all cases must finish in identical cycles (and match
      ``facts.static_cycles`` when ``strict_static_match`` is enabled). Score = fixed cycle count.
    - For jump programs (jump-aware mode): score = worst-case (maximum) cycles over scored cases.
      By default, scored cases are random draws when present (so edge/forced cases verify
      correctness and are reported separately), or all cases when ``score_all_cases_for_jumps``
      is True or no random cases were run.
    """
    total = len(results)
    if total == 0:
        raise ValueError("cannot score an empty result sequence")

    passed_count = sum(1 for r in results if r.passed and r.error is None)
    failed_count = total - passed_count

    errors = [r for r in results if r.error is not None]
    wrong = [r for r in results if r.error is None and not r.passed]

    random_cycles = [
        r.cycles for r in results if r.kind is CaseKind.RANDOM and r.cycles is not None
    ]
    edge_cycles = {
        r.name: r.cycles for r in results if r.kind is CaseKind.EDGE and r.cycles is not None
    }
    forced_cycles = {
        r.name: r.cycles for r in results if r.kind is CaseKind.FORCED and r.cycles is not None
    }
    random_dist = compute_distribution(random_cycles) if random_cycles else None

    mode = "fixed" if facts.jump_free else "worst-case-observed"

    if errors:
        first = errors[0]
        return ScoreSummary(
            verdict="failed",
            jump_free=facts.jump_free,
            score=None,
            score_mode=mode,
            total_cases=total,
            passed_cases=passed_count,
            failed_cases=failed_count,
            random_distribution=random_dist,
            edge_cycles=edge_cycles,
            forced_cycles=forced_cycles,
            facts=facts,
            failure_reason=f"{len(errors)} case(s) errored, e.g. {first.name}: {first.error}",
        )

    if wrong:
        first = wrong[0]
        return ScoreSummary(
            verdict="failed",
            jump_free=facts.jump_free,
            score=None,
            score_mode=mode,
            total_cases=total,
            passed_cases=passed_count,
            failed_cases=failed_count,
            random_distribution=random_dist,
            edge_cycles=edge_cycles,
            forced_cycles=forced_cycles,
            facts=facts,
            failure_reason=(
                f"wrong answer on {len(wrong)}/{total} case(s), "
                f"e.g. {first.name} ({first.mismatches} mismatched word(s))"
            ),
        )

    all_cycles = [r.cycles for r in results if r.cycles is not None]
    if len(all_cycles) != total:
        return ScoreSummary(
            verdict="failed",
            jump_free=facts.jump_free,
            score=None,
            score_mode=mode,
            total_cases=total,
            passed_cases=passed_count,
            failed_cases=failed_count,
            random_distribution=random_dist,
            edge_cycles=edge_cycles,
            forced_cycles=forced_cycles,
            facts=facts,
            failure_reason="missing cycle count on passing case",
        )

    if facts.jump_free:
        unique_cycles = sorted(set(all_cycles))
        if len(unique_cycles) != 1:
            return ScoreSummary(
                verdict="failed",
                jump_free=True,
                score=None,
                score_mode=mode,
                total_cases=total,
                passed_cases=passed_count,
                failed_cases=failed_count,
                random_distribution=random_dist,
                edge_cycles=edge_cycles,
                forced_cycles=forced_cycles,
                facts=facts,
                failure_reason=f"jump-free program produced varying cycle counts: {unique_cycles}",
            )
        if (
            strict_static_match
            and facts.static_cycles is not None
            and unique_cycles[0] != facts.static_cycles
        ):
            return ScoreSummary(
                verdict="failed",
                jump_free=True,
                score=None,
                score_mode=mode,
                total_cases=total,
                passed_cases=passed_count,
                failed_cases=failed_count,
                random_distribution=random_dist,
                edge_cycles=edge_cycles,
                forced_cycles=forced_cycles,
                facts=facts,
                failure_reason=(
                    f"static cycles {facts.static_cycles} != simulated cycles {unique_cycles[0]}"
                ),
            )
        score = unique_cycles[0]
    else:
        if score_all_cases_for_jumps or not random_cycles:
            score = max(all_cycles)
        else:
            score = max(random_cycles)

    return ScoreSummary(
        verdict="accepted",
        jump_free=facts.jump_free,
        score=score,
        score_mode=mode,
        total_cases=total,
        passed_cases=passed_count,
        failed_cases=failed_count,
        random_distribution=random_dist,
        edge_cycles=edge_cycles,
        forced_cycles=forced_cycles,
        facts=facts,
        failure_reason=None,
    )
