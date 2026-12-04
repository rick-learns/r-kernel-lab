"""Sealed verification runner, test case generation, and jump-aware scoring."""

from kernel_lab.verify.cases import (
    CaseKind,
    TestCase,
    WorkloadSpec,
    fresh_seed,
    generate_suite,
    parse_forced_cases,
)
from kernel_lab.verify.runner import (
    SealedRunner,
    VerificationError,
    VerificationReport,
    program_digest,
    verify_program,
)
from kernel_lab.verify.scoring import (
    CaseResult,
    CycleDistribution,
    ScoreSummary,
    compute_distribution,
    score_results,
)

__all__ = [
    "CaseKind",
    "CaseResult",
    "CycleDistribution",
    "ScoreSummary",
    "SealedRunner",
    "TestCase",
    "VerificationError",
    "VerificationReport",
    "WorkloadSpec",
    "compute_distribution",
    "fresh_seed",
    "generate_suite",
    "parse_forced_cases",
    "program_digest",
    "score_results",
    "verify_program",
]
