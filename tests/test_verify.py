"""Unit tests for verification case generation, jump-aware scoring, and sealed execution."""

from __future__ import annotations

import random

import pytest

from kernel_lab.audit import AuditPolicy
from kernel_lab.isa import (
    Bundle,
    Engine,
    Program,
    Slot,
    compact_config,
    default_config,
    validate_program,
)
from kernel_lab.verify import (
    CaseKind,
    CaseResult,
    TestCase,
    compute_distribution,
    config_digest,
    failed_summary,
    generate_suite,
    parse_forced_cases,
    program_digest,
    score_results,
    verify_program,
)


def _bundle(*slots: Slot) -> Bundle:
    return Bundle.from_slots(slots)


class VectorAddWorkload:
    """Tiny generic workload: mem[0..4) + mem[4..8) -> mem[8..12)."""

    name = "toy-vec-add-4"

    def _build(
        self, name: str, kind: CaseKind, a: list[int], b: list[int], seed: int | None
    ) -> TestCase:
        mask = (1 << 32) - 1
        expected = tuple((x + y) & mask for x, y in zip(a, b, strict=True))
        mem = tuple([*a, *b, 0, 0, 0, 0])
        return TestCase(
            name=name, kind=kind, memory=mem, output_offset=8, expected=expected, seed=seed
        )

    def make_random_case(self, seed: int, name: str) -> TestCase:
        rng = random.Random(seed)
        a = [rng.randrange(0, 10_000) for _ in range(4)]
        b = [rng.randrange(0, 10_000) for _ in range(4)]
        return self._build(name, CaseKind.RANDOM, a, b, seed)

    def make_edge_cases(self) -> list[TestCase]:
        max_u32 = (1 << 32) - 1
        return [
            self._build("all_zero", CaseKind.EDGE, [0, 0, 0, 0], [0, 0, 0, 0], None),
            self._build(
                "wrap_u32", CaseKind.EDGE, [max_u32, 1, max_u32, 0], [1, max_u32, 5, 0], None
            ),
        ]


def _make_vec_add_program() -> Program:
    return Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (0, 0))),
            _bundle(Slot(Engine.LOAD, "const", (1, 4))),
            _bundle(Slot(Engine.LOAD, "const", (2, 8))),
            _bundle(Slot(Engine.LOAD, "vload", (8, 0))),
            _bundle(Slot(Engine.LOAD, "vload", (12, 1))),
            _bundle(Slot(Engine.VALU, "add", (16, 8, 12))),
            _bundle(Slot(Engine.STORE, "vstore", (2, 16)), Slot(Engine.FLOW, "halt")),
        )
    )


def _make_sum_n_jump_program() -> Program:
    """Variable-iteration loop: mem[0] = n (1..8), sums mem[1..1+n) into mem[10]."""
    return Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "load", (1, 0))),
            _bundle(
                Slot(Engine.LOAD, "const", (0, 1)),
                Slot(Engine.FLOW, "add_imm", (1, 1, 1)),
            ),
            _bundle(Slot(Engine.LOAD, "const", (5, 10))),
            _bundle(
                Slot(Engine.LOAD, "load", (3, 0)),
                Slot(Engine.FLOW, "add_imm", (0, 0, 1)),
            ),
            _bundle(
                Slot(Engine.ALU, "add", (2, 2, 3)),
                Slot(Engine.ALU, "lt", (4, 0, 1)),
            ),
            _bundle(Slot(Engine.FLOW, "cond_jump_rel", (4, -3))),
            _bundle(Slot(Engine.STORE, "store", (5, 2)), Slot(Engine.FLOW, "halt")),
        )
    )


def _make_sum_case(name: str, kind: CaseKind, n: int) -> TestCase:
    vals = list(range(1, n + 1))
    mem = [n, *vals, *([0] * (10 - n))]
    return TestCase(
        name=name, kind=kind, memory=tuple(mem), output_offset=10, expected=(sum(vals),)
    )


def test_suite_generation_is_deterministic_and_leaves_global_rng_untouched() -> None:
    workload = VectorAddWorkload()
    random.seed(12345)
    before = random.random()
    random.seed(12345)

    suite_a = generate_suite(workload, num_random=4, base_seed=99, include_edges=True)
    after = random.random()
    assert before == after

    suite_b = generate_suite(workload, num_random=4, base_seed=99, include_edges=True)
    assert suite_a == suite_b
    assert len(suite_a) == 6
    assert TestCase.from_json_obj(suite_a[0].to_json_obj()) == suite_a[0]


def test_parse_forced_cases_valid_and_rejects_negative_word() -> None:
    forced = parse_forced_cases(
        [
            {
                "name": "manual_1",
                "memory": [1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0],
                "output_offset": 8,
                "expected": [6, 8, 10, 12],
            }
        ]
    )
    assert len(forced) == 1
    assert forced[0].kind is CaseKind.FORCED

    with pytest.raises(ValueError, match="out of"):
        parse_forced_cases([{"name": "bad", "memory": [-1], "output_offset": 0, "expected": [0]}])


def test_sealed_runner_jump_free_fixed_score_digests_and_multiworker() -> None:
    cfg = compact_config()
    prog = _make_vec_add_program()
    cases = generate_suite(VectorAddWorkload(), num_random=6, base_seed=7, include_edges=True)

    report_1 = verify_program(prog, cfg, cases, isolated=True, workers=1)
    report_2 = verify_program(prog, cfg, cases, isolated=True, workers=2)

    assert report_1.summary.accepted is True
    assert report_1.summary.jump_free is True
    assert report_1.summary.score_mode == "fixed"
    assert report_1.summary.score == 7
    assert report_1.program_sha256 == program_digest(prog)
    assert report_1.config_sha256 == config_digest(cfg)
    assert report_1.config_sha256 != config_digest(default_config())
    assert report_1.case_results == report_2.case_results


def test_sealed_runner_jump_aware_scores_worst_case_across_all_cases() -> None:
    cfg = compact_config()
    prog = _make_sum_n_jump_program()

    cases = [
        _make_sum_case("r_small", CaseKind.RANDOM, 2),
        _make_sum_case("r_mid", CaseKind.RANDOM, 4),
        _make_sum_case("r_large", CaseKind.RANDOM, 6),
        _make_sum_case("edge_max", CaseKind.EDGE, 7),
        _make_sum_case("forced_adversarial", CaseKind.FORCED, 8),
    ]

    report = verify_program(prog, cfg, cases, isolated=True)
    assert report.summary.accepted is True
    assert report.summary.jump_free is False
    assert report.summary.score_mode == "worst-case-observed"
    assert report.summary.random_distribution is not None

    expected_random_max = 3 + 6 * 3 + 1
    expected_edge = 3 + 7 * 3 + 1
    expected_forced = 3 + 8 * 3 + 1
    # Score is worst case across ALL cases (random + edge + forced), never random-only.
    assert report.summary.score == expected_forced
    assert report.summary.random_distribution.minimum == 3 + 2 * 3 + 1
    assert report.summary.random_distribution.maximum == expected_random_max
    assert report.summary.edge_cycles == {"edge_max": expected_edge}
    assert report.summary.forced_cycles == {"forced_adversarial": expected_forced}


def test_verify_detects_wrong_output() -> None:
    cfg = default_config()
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (0, 1)), Slot(Engine.LOAD, "const", (1, 5))),
            _bundle(Slot(Engine.STORE, "store", (0, 1)), Slot(Engine.FLOW, "halt")),
        )
    )
    wrong_case = TestCase(
        name="wrong_out",
        kind=CaseKind.RANDOM,
        memory=(0, 0),
        output_offset=1,
        expected=(99,),
    )
    report = verify_program(prog, cfg, [wrong_case], isolated=True)
    assert report.summary.accepted is False
    assert report.summary.score is None
    assert report.summary.failure_reason is not None
    assert "wrong answer" in report.summary.failure_reason


def test_verify_enforces_allow_read_old_in_sealed_path() -> None:
    cfg = default_config()
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (0, 1)), Slot(Engine.LOAD, "const", (1, 5))),
            _bundle(Slot(Engine.ALU, "add", (1, 1, 1))),  # scratch read-old on s[1]
            _bundle(Slot(Engine.STORE, "store", (0, 1)), Slot(Engine.FLOW, "halt")),
        )
    )
    case = TestCase(
        name="right_out", kind=CaseKind.RANDOM, memory=(0, 0), output_offset=1, expected=(10,)
    )
    report = verify_program(
        prog,
        cfg,
        [case],
        isolated=True,
        audit_policy=AuditPolicy(allow_read_old=False),
    )
    assert report.summary.accepted is False
    assert report.summary.failure_reason is not None
    assert "read-old" in report.summary.failure_reason


def test_verify_enforces_allow_unwritten_scratch_in_sealed_path() -> None:
    cfg = default_config()
    # Reads unwritten s[2] (zero-initialized by machine, but disallowed by strict policy).
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (0, 1))),
            _bundle(Slot(Engine.ALU, "add", (1, 2, 0))),  # s[2] never written
            _bundle(Slot(Engine.STORE, "store", (0, 1)), Slot(Engine.FLOW, "halt")),
        )
    )
    case = TestCase(
        name="unwritten_ok_value",
        kind=CaseKind.RANDOM,
        memory=(0, 0),
        output_offset=1,
        expected=(1,),
    )
    permissive = verify_program(prog, cfg, [case], isolated=True)
    assert permissive.summary.accepted is True

    strict = verify_program(
        prog,
        cfg,
        [case],
        isolated=True,
        audit_policy=AuditPolicy(allow_unwritten_scratch=False),
    )
    assert strict.summary.accepted is False
    assert strict.summary.failure_reason is not None
    assert "unwritten" in strict.summary.failure_reason


def test_verify_rejects_unwritten_scratch_read_in_jump_program() -> None:
    cfg = default_config()
    # The jump makes static audit treat s[1] as written (pc=1 writes it), but pc=0 reads it
    # first. The sealed runtime audit must still reject it.
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.ALU, "add", (2, 1, 1))),
            _bundle(Slot(Engine.LOAD, "const", (1, 5)), Slot(Engine.FLOW, "jump", (2,))),
            _bundle(Slot(Engine.FLOW, "halt")),
        )
    )
    case = TestCase(
        name="jump_unwritten",
        kind=CaseKind.RANDOM,
        memory=(0,),
        output_offset=0,
        expected=(0,),
    )
    strict = AuditPolicy(allow_unwritten_scratch=False)
    for isolated in (True, False):
        report = verify_program(prog, cfg, [case], isolated=isolated, audit_policy=strict)
        assert report.static_audit is not None and report.static_audit.ok is True
        assert report.summary.accepted is False
        assert report.summary.failure_reason is not None
        assert "unwritten-scratch-read" in report.summary.failure_reason


def test_verify_enforces_require_jump_free_in_sealed_path() -> None:
    cfg = compact_config()
    prog = _make_sum_n_jump_program()
    case = _make_sum_case("r_2", CaseKind.RANDOM, 2)

    report = verify_program(
        prog,
        cfg,
        [case],
        isolated=True,
        audit_policy=AuditPolicy(require_jump_free=True),
    )
    assert report.summary.accepted is False
    assert report.summary.failure_reason is not None
    assert "jumps" in report.summary.failure_reason


def test_compute_distribution_stats() -> None:
    dist = compute_distribution([10, 20, 20, 30])
    assert dist.minimum == 10
    assert dist.median == 20.0
    assert dist.mean == 20.0
    assert dist.maximum == 30
    assert dist.histogram == {10: 1, 20: 2, 30: 1}


def test_score_results_rejects_static_cycle_mismatch() -> None:
    cfg = compact_config()
    validated = validate_program(_make_vec_add_program(), cfg)
    mismatched = [CaseResult("a", CaseKind.RANDOM, True, cycles=99)]
    summary = score_results(mismatched, validated.facts, strict_static_match=True)
    assert summary.accepted is False
    assert summary.failure_reason is not None
    assert "static cycles" in summary.failure_reason


def test_failed_summary_and_report_static_audit_field() -> None:
    cfg = compact_config()
    prog = _make_vec_add_program()
    validated = validate_program(prog, cfg)
    summary = failed_summary(validated.facts, total_cases=3, reason="synthetic failure")
    assert summary.accepted is False
    assert summary.score is None
    assert summary.total_cases == 3
    assert summary.failed_cases == 3
    assert summary.failure_reason == "synthetic failure"

    case = generate_suite(VectorAddWorkload(), num_random=1, include_edges=False)[0]
    report = verify_program(
        prog,
        cfg,
        [case],
        isolated=False,
        audit_policy=AuditPolicy(allow_unwritten_scratch=False),
    )
    assert report.static_audit is not None
    assert report.static_audit.ok is True
