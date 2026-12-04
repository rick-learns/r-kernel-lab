"""Unit tests for verification case generation, jump-aware scoring, and sealed execution."""

from __future__ import annotations

import random

import pytest

from kernel_lab.audit import AuditPolicy
from kernel_lab.isa import Bundle, Engine, Program, Slot, compact_config, default_config
from kernel_lab.verify import (
    CaseKind,
    CaseResult,
    TestCase,
    compute_distribution,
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
    # s[0]=ptr (1), s[1]=end (1+n), s[2]=acc (0), s[3]=val, s[4]=cond, s[5]=out_addr (10)
    return Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "load", (1, 0))),  # pc=0: s[1] = mem[0] (n)
            _bundle(
                Slot(Engine.LOAD, "const", (0, 1)),  # pc=1: ptr = 1
                Slot(Engine.FLOW, "add_imm", (1, 1, 1)),  # end = 1 + n
            ),
            _bundle(Slot(Engine.LOAD, "const", (5, 10))),  # pc=2: out_addr = 10
            _bundle(
                Slot(Engine.LOAD, "load", (3, 0)),  # pc=3: val = mem[ptr]
                Slot(Engine.FLOW, "add_imm", (0, 0, 1)),  # ptr += 1
            ),
            _bundle(
                Slot(Engine.ALU, "add", (2, 2, 3)),  # pc=4: acc += val
                Slot(Engine.ALU, "lt", (4, 0, 1)),  # cond = ptr < end
            ),
            _bundle(Slot(Engine.FLOW, "cond_jump_rel", (4, -3))),  # pc=5: loop to pc=3
            _bundle(Slot(Engine.STORE, "store", (5, 2)), Slot(Engine.FLOW, "halt")),  # pc=6
        )
    )


def test_case_serialization_suite_generation_and_forced_parsing() -> None:
    workload = VectorAddWorkload()
    random.seed(12345)
    before = random.random()
    random.seed(12345)

    suite_a = generate_suite(workload, num_random=4, base_seed=99, include_edges=True)
    after = random.random()
    assert before == after  # global RNG untouched

    suite_b = generate_suite(workload, num_random=4, base_seed=99, include_edges=True)
    assert suite_a == suite_b
    assert len(suite_a) == 6
    assert TestCase.from_json_obj(suite_a[0].to_json_obj()) == suite_a[0]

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


def test_sealed_runner_jump_free_fixed_score_and_multiworker() -> None:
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
    assert report_1.case_results == report_2.case_results


def test_sealed_runner_jump_aware_worst_case_scoring() -> None:
    cfg = compact_config()
    prog = _make_sum_n_jump_program()

    def make_case(name: str, kind: CaseKind, n: int) -> TestCase:
        vals = list(range(1, n + 1))
        mem = [n, *vals, *([0] * (10 - n))]
        return TestCase(
            name=name, kind=kind, memory=tuple(mem), output_offset=10, expected=(sum(vals),)
        )

    cases = [
        make_case("r_small", CaseKind.RANDOM, 2),
        make_case("r_mid", CaseKind.RANDOM, 4),
        make_case("r_large", CaseKind.RANDOM, 6),
        make_case("edge_max", CaseKind.EDGE, 8),
    ]

    report = verify_program(prog, cfg, cases, isolated=True)
    assert report.summary.accepted is True
    assert report.summary.jump_free is False
    assert report.summary.score_mode == "worst-case-observed"
    assert report.summary.random_distribution is not None
    # Worst case over random cases is n=6 (edge n=8 verified and reported separately)
    expected_random_max = 3 + 6 * 3 + 1
    expected_edge = 3 + 8 * 3 + 1
    assert report.summary.score == expected_random_max
    assert report.summary.random_distribution.minimum == 3 + 2 * 3 + 1
    assert report.summary.random_distribution.maximum == expected_random_max
    assert report.summary.edge_cycles == {"edge_max": expected_edge}

    # With score_all_cases_for_jumps=True, edge case counts in worst-case score too
    report_all = verify_program(
        prog,
        cfg,
        cases,
        isolated=False,
        score_all_cases_for_jumps=True,
    )
    assert report_all.summary.score == expected_edge


def test_verify_detects_wrong_output_and_enforces_audit_policy() -> None:
    cfg = default_config()
    # Program intentionally writes wrong value into mem[1] and uses scratch read-old
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (0, 1)), Slot(Engine.LOAD, "const", (1, 5))),
            _bundle(Slot(Engine.ALU, "add", (1, 1, 1))),  # s[1] = 10, uses scratch read-old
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
    bad_report = verify_program(prog, cfg, [wrong_case], isolated=True)
    assert bad_report.summary.accepted is False
    assert bad_report.summary.score is None
    assert bad_report.summary.failure_reason is not None
    assert "wrong answer" in bad_report.summary.failure_reason

    right_case = TestCase(
        name="right_out",
        kind=CaseKind.RANDOM,
        memory=(0, 0),
        output_offset=1,
        expected=(10,),
    )
    strict_report = verify_program(
        prog,
        cfg,
        [right_case],
        isolated=True,
        audit_policy=AuditPolicy(allow_read_old=False),
    )
    assert strict_report.summary.accepted is False
    assert strict_report.summary.failure_reason is not None
    assert "scratch-read-old" in strict_report.summary.failure_reason


def test_distribution_and_score_results_edge_cases() -> None:
    dist = compute_distribution([10, 20, 20, 30])
    assert dist.minimum == 10
    assert dist.median == 20.0
    assert dist.mean == 20.0
    assert dist.maximum == 30
    assert dist.histogram == {10: 1, 20: 2, 30: 1}

    cfg = compact_config()
    from kernel_lab.isa import validate_program

    facts = validate_program(_make_vec_add_program(), cfg)
    mismatched = [
        CaseResult("a", CaseKind.RANDOM, True, cycles=99),
    ]
    summary = score_results(mismatched, facts, strict_static_match=True)
    assert summary.accepted is False
    assert summary.failure_reason is not None
    assert "static cycles" in summary.failure_reason
