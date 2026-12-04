"""End-to-end sandbox pipeline tests across all generic toy kernel designs."""

from __future__ import annotations

import json

import pytest

from kernel_lab.audit import AuditPolicy
from kernel_lab.designs import (
    BstDescentDesign,
    DotProductDesign,
    PrefixSumDesign,
    VectorAddDesign,
)
from kernel_lab.isa import Engine, MachineConfig, compact_config, default_config, pipelined_config
from kernel_lab.sandbox import KernelDesign, format_report, report_to_dict, run_pipeline


@pytest.mark.parametrize(
    ("design", "config"),
    [
        (VectorAddDesign(num_vectors=4), default_config()),
        (VectorAddDesign(num_vectors=3), compact_config()),
        (DotProductDesign(num_vectors=4), default_config()),
        (DotProductDesign(num_vectors=2), pipelined_config()),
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
    assert report.verification.summary.accepted is True
    assert report.verification.summary.score == report.pack.total_cycles
    assert report.bounds.overall_bound <= report.pack.total_cycles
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
    assert decoded["packed_cycles"] == report.pack.total_cycles
    assert decoded["overall_bound"] == report.bounds.overall_bound
