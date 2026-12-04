"""Sealed verification runner, test case generation, and jump-aware scoring."""

from kernel_lab.verify.cases import (
    CaseKind,
    TestCase,
    WorkloadSpec,
    fresh_seed,
    generate_suite,
    parse_forced_cases,
)
from kernel_lab.verify.codec import config_digest, program_digest
from kernel_lab.verify.runner import (
    SealedRunner,
    VerificationError,
    VerificationReport,
    verify_program,
)
from kernel_lab.verify.scoring import (
    CaseResult,
    CycleDistribution,
    ScoreSummary,
    compute_distribution,
    failed_summary,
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
    "config_digest",
    "failed_summary",
    "fresh_seed",
    "generate_suite",
    "parse_forced_cases",
    "program_digest",
    "score_results",
    "verify_program",
]
