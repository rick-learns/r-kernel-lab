"""End-to-end sandbox pipeline tests across all generic toy kernel designs."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from kernel_lab.audit import AuditPolicy
from kernel_lab.designs import (
    BstDescentDesign,
    DotProductDesign,
    PrefixSumDesign,
    VectorAddDesign,
)
from kernel_lab.graph import OpGraph
from kernel_lab.isa import Engine, MachineConfig, Slot, compact_config, default_config
from kernel_lab.isa import pipelined_config as make_pipelined_config
from kernel_lab.sandbox import KernelDesign, format_report, report_to_dict, run_pipeline
from kernel_lab.verify import CaseKind, TestCase


@pytest.mark.parametrize(
    ("design", "config"),
    [
        (VectorAddDesign(num_vectors=4), default_config()),
        (VectorAddDesign(num_vectors=3), compact_config()),
        (DotProductDesign(num_vectors=4), default_config()),
        (DotProductDesign(num_vectors=2), make_pipelined_config()),
        (PrefixSumDesign(length=10), default_config()),
        (BstDescentDesign(depth=3), default_config()),
        (BstDescentDesign(depth=3), compact_config()),
    ],
)
def test_toy_designs_pass_full_sealed_pipeline(
    design: KernelDesign,
    config: MachineConfig,
) -> None:
    report = run_pipeline(
        design,
        config,
        num_random=5,
        base_seed=42,
        include_edges=True,
        isolated=True,
        audit_policy=AuditPolicy(allow_unwritten_scratch=False, require_jump_free=True),
    )

    assert report.accepted is True
    assert report.bound_consistent is True
    assert report.score_matches_pack is True
    assert report.verification.summary.accepted is True
    score = report.verification.summary.score
    assert score is not None
    assert score == report.pack.total_cycles
    assert report.bounds.overall_bound <= score
    assert report.gap_to_bound >= 0
    assert 0.0 < report.efficiency <= 1.0


def test_prefix_sum_is_critical_path_dominated() -> None:
    wide_mem_cfg = MachineConfig(
        name="wide-mem",
        vlen=8,
        scratch_size=512,
        slot_limits={
            Engine.ALU: 8,
            Engine.VALU: 4,
            Engine.LOAD: 8,
            Engine.STORE: 4,
            Engine.FLOW: 2,
        },
    )
    report = run_pipeline(
        PrefixSumDesign(length=12),
        wide_mem_cfg,
        num_random=3,
        isolated=False,
    )
    assert report.accepted is True
    assert "critical_path" in report.bounds.binding
    assert report.bounds.critical_path.lower_bound == report.bounds.overall_bound
    assert report.pack.total_cycles == report.bounds.critical_path.lower_bound


def test_pipeline_report_fails_loudly_on_inflated_bound() -> None:
    report = run_pipeline(
        VectorAddDesign(num_vectors=2),
        compact_config(),
        num_random=2,
        isolated=False,
    )
    assert report.accepted is True
    assert report.verification.summary.score is not None

    inflated_bounds = replace(
        report.bounds,
        overall_bound=report.verification.summary.score + 1,
    )
    broken = replace(report, bounds=inflated_bounds)
    assert broken.bound_consistent is False
    assert broken.accepted is False
    assert "INCONSISTENT bound" in format_report(broken)
    assert report_to_dict(broken)["accepted"] is False
    assert report_to_dict(broken)["bound_consistent"] is False


class _UnwrittenScratchWorkload:
    name = "unwritten-toy"

    def make_random_case(self, seed: int, name: str) -> TestCase:
        return TestCase(
            name=name,
            kind=CaseKind.RANDOM,
            memory=(0, 0),
            output_offset=1,
            expected=(1,),
            seed=seed,
        )

    def make_edge_cases(self) -> list[TestCase]:
        return []


class _UnwrittenScratchDesign:
    name = "unwritten-scratch-design"

    def workload(self, _config: MachineConfig) -> _UnwrittenScratchWorkload:
        return _UnwrittenScratchWorkload()

    def build_graph(self, config: MachineConfig) -> OpGraph:
        # Reads unwritten s[5] (zero-initialized by simulator) and stores s[5]+1 to mem[1].
        slots = [
            Slot(Engine.LOAD, "const", (0, 1)),
            Slot(Engine.FLOW, "add_imm", (1, 5, 1)),
            Slot(Engine.STORE, "store", (0, 1)),
        ]
        return OpGraph.from_slots(slots, config)


def test_pipeline_default_audit_policy_rejects_unwritten_scratch() -> None:
    report = run_pipeline(
        _UnwrittenScratchDesign(),
        compact_config(),
        num_random=1,
        include_edges=False,
        isolated=False,
    )
    assert report.static_audit.ok is False
    assert report.verification.summary.accepted is False
    assert report.accepted is False


def test_report_formatting_and_json_serialization() -> None:
    report = run_pipeline(
        VectorAddDesign(num_vectors=2),
        compact_config(),
        num_random=3,
        isolated=False,
        allow_scalarize=True,
    )
    text = format_report(report)
    assert "Design: vector-add-2v" in text
    assert "Overall lower bound:" in text
    assert "Verify: ACCEPTED" in text

    payload = report_to_dict(report)
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["accepted"] is True
    assert decoded["bound_consistent"] is True
    assert decoded["score_matches_pack"] is True
    assert decoded["packed_cycles"] == report.pack.total_cycles
    assert decoded["overall_bound"] == report.bounds.overall_bound


def test_pipeline_draws_fresh_seed_by_default_and_records_it() -> None:
    design = VectorAddDesign(num_vectors=2)
    first = run_pipeline(design, compact_config(), num_random=2, isolated=False)
    second = run_pipeline(design, compact_config(), num_random=2, isolated=False)
    assert first.base_seed is not None and second.base_seed is not None
    assert first.base_seed != second.base_seed
    assert report_to_dict(first)["base_seed"] == first.base_seed
    assert f"seed={first.base_seed}" in format_report(first)

    replay = run_pipeline(
        design, compact_config(), num_random=2, isolated=False, base_seed=first.base_seed
    )
    assert replay.base_seed == first.base_seed
