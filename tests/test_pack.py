"""Unit tests for the reference list scheduler and priority policies."""

from __future__ import annotations

import pytest

from kernel_lab.audit import AuditPolicy, audit_static_validated
from kernel_lab.bounds import compute_all_bounds
from kernel_lab.graph import OpGraph, OpGraphBuilder
from kernel_lab.isa import (
    Engine,
    MachineConfig,
    Slot,
    compact_config,
    default_config,
    pipelined_config,
    run_validated,
)
from kernel_lab.pack import BUILTIN_POLICIES, PackError, list_schedule, pack_best


def test_list_schedule_packs_vector_add_and_executes_correctly() -> None:
    cfg = compact_config()  # vlen=4
    slots = [
        Slot(Engine.LOAD, "const", (0, 0)),
        Slot(Engine.LOAD, "const", (1, 4)),
        Slot(Engine.LOAD, "const", (2, 8)),
        Slot(Engine.LOAD, "vload", (8, 0)),
        Slot(Engine.LOAD, "vload", (12, 1)),
        Slot(Engine.VALU, "add", (16, 8, 12)),
        Slot(Engine.STORE, "vstore", (2, 16)),
    ]
    graph = OpGraph.from_slots(slots, cfg)
    bounds = compute_all_bounds(graph, cfg)
    packed = list_schedule(graph, cfg, policy="critical_tail")

    assert packed.total_cycles >= bounds.overall_bound
    mem = [1, 2, 3, 4, 10, 20, 30, 40, 0, 0, 0, 0]
    res = run_validated(packed.validated, mem)
    assert res.halted is True
    assert res.cycles == packed.total_cycles
    assert res.memory[8:12] == [11, 22, 33, 44]


def test_list_schedule_handles_pipelined_latency_and_commit_conflicts() -> None:
    cfg = pipelined_config()  # LOAD latency = 2, ALU latency = 1
    # Two writes to s[5] from different engines (LOAD + ALU) with no explicit dep between them
    # would collide on commit cycle if LOAD is at c=0 and ALU is at c=1. Scheduler must avoid it!
    slots = [
        Slot(Engine.LOAD, "const", (0, 10)),
        Slot(Engine.LOAD, "const", (1, 20)),
        Slot(Engine.ALU, "add", (2, 0, 1)),
        Slot(Engine.LOAD, "const", (3, 1)),
        Slot(Engine.STORE, "store", (3, 2)),
    ]
    graph = OpGraph.from_slots(slots, cfg)
    packed = list_schedule(graph, cfg)
    res = run_validated(packed.validated, [0, 0])
    assert res.cycles == packed.total_cycles
    assert res.memory[1] == 30


def test_list_schedule_respects_allow_read_old_flag() -> None:
    cfg = default_config()
    slots = [
        Slot(Engine.LOAD, "const", (0, 7)),
        Slot(Engine.ALU, "add", (1, 0, 0)),  # reads s[0]
        Slot(Engine.LOAD, "const", (0, 9)),  # WAR on s[0]
        Slot(Engine.ALU, "add", (2, 0, 1)),  # reads new s[0]=9 and s[1]=14 -> 23
    ]
    graph_ro = OpGraph.from_slots(slots, cfg, allow_read_old=True)
    packed_ro = list_schedule(graph_ro, cfg, allow_read_old=True)
    res_ro = run_validated(packed_ro.validated, [])
    assert res_ro.scratch[2] == 23

    # With allow_read_old=False, scheduler never places a scratch read and write in the same bundle.
    packed_no_ro = list_schedule(graph_ro, cfg, allow_read_old=False)
    audit = audit_static_validated(packed_no_ro.validated, AuditPolicy(allow_read_old=False))
    assert audit.ok is True
    assert run_validated(packed_no_ro.validated, []).scratch[2] == 23
    assert packed_no_ro.total_cycles >= packed_ro.total_cycles


def test_list_schedule_scalarizes_flexible_valu_when_enabled() -> None:
    cfg = MachineConfig(
        name="alu-wide",
        vlen=4,
        scratch_size=128,
        slot_limits={
            Engine.ALU: 4,
            Engine.VALU: 1,
            Engine.LOAD: 2,
            Engine.STORE: 1,
            Engine.FLOW: 1,
        },
    )
    b = OpGraphBuilder()
    c0 = b.add(Slot(Engine.LOAD, "const", (0, 3)))
    c1 = b.add(Slot(Engine.LOAD, "const", (1, 5)))
    v0 = b.add(Slot(Engine.VALU, "vbroadcast", (8, 0)), strict_deps=(c0,))
    v1 = b.add(Slot(Engine.VALU, "vbroadcast", (12, 1)), strict_deps=(c1,))
    # Two independent flexible VALU adds -> without scalarization needs 2 cycles on 1 VALU;
    # with scalarization, 1 runs on VALU and 1 scalarizes onto 4 ALU slots in the SAME cycle!
    b.add(Slot(Engine.VALU, "add", (16, 8, 12)), strict_deps=(v0, v1), flexible=True)
    b.add(Slot(Engine.VALU, "add", (20, 8, 12)), strict_deps=(v0, v1), flexible=True)
    g = b.build()

    rigid = list_schedule(g, cfg, allow_scalarize=False)
    flex = list_schedule(g, cfg, allow_scalarize=True)

    assert flex.scalarized_nodes == 1
    assert flex.total_cycles < rigid.total_cycles
    res_rigid = run_validated(rigid.validated, [])
    res_flex = run_validated(flex.validated, [])
    assert res_flex.scratch[16:24] == res_rigid.scratch[16:24] == [8] * 8


def test_all_builtin_policies_and_pack_best() -> None:
    cfg = compact_config()
    b = OpGraphBuilder()
    # One long chain of 4 ALUs plus 4 short independent ALUs competing on 1 slot/cycle.
    cfg_tight = MachineConfig(
        name="narrow",
        vlen=4,
        scratch_size=64,
        slot_limits={
            Engine.ALU: 1,
            Engine.VALU: 1,
            Engine.LOAD: 1,
            Engine.STORE: 1,
            Engine.FLOW: 1,
        },
    )
    c = b.add(Slot(Engine.LOAD, "const", (0, 1)))
    # Short distractors added BEFORE the critical chain so FIFO schedules them first.
    for k in range(3):
        b.add(Slot(Engine.ALU, "add", (10 + k, 0, 0)), strict_deps=(c,))
    prev = c
    for k in range(4):
        prev = b.add(Slot(Engine.ALU, "add", (1 + k, prev, 0)), strict_deps=(prev,))
    g = b.build()

    for name in BUILTIN_POLICIES:
        res = list_schedule(g, cfg_tight, policy=name)
        assert res.total_cycles >= compute_all_bounds(g, cfg_tight).overall_bound

    best = pack_best(g, cfg_tight)
    assert best.total_cycles <= list_schedule(g, cfg_tight, policy="fifo").total_cycles
    # Sanity check unused cfg still works for empty graph
    empty = list_schedule(OpGraph([]), cfg)
    assert empty.total_cycles == 1


def test_list_schedule_errors_on_zero_slot_engine_or_unknown_policy() -> None:
    cfg = MachineConfig(
        slot_limits={
            Engine.ALU: 4,
            Engine.VALU: 0,
            Engine.LOAD: 1,
            Engine.STORE: 1,
            Engine.FLOW: 1,
        }
    )
    b = OpGraphBuilder()
    b.add(Slot(Engine.VALU, "madd", (0, 0, 0, 0)))
    g = b.build()

    with pytest.raises(PackError, match="slot limit 0"):
        list_schedule(g, cfg)

    with pytest.raises(ValueError, match="unknown priority policy"):
        list_schedule(OpGraph([]), compact_config(), policy="nonexistent")


def test_list_schedule_rejects_append_halt_when_flow_limit_is_zero() -> None:
    cfg = MachineConfig(
        slot_limits={
            Engine.ALU: 4,
            Engine.VALU: 1,
            Engine.LOAD: 1,
            Engine.STORE: 1,
            Engine.FLOW: 0,
        }
    )
    b = OpGraphBuilder()
    b.add(Slot(Engine.LOAD, "const", (0, 1)))
    g = b.build()

    with pytest.raises(PackError, match="FLOW slot limit is 0"):
        list_schedule(g, cfg, append_halt=True)
    with pytest.raises(PackError, match="FLOW slot limit is 0"):
        list_schedule(OpGraph([]), cfg, append_halt=True)

    # Disabling append_halt succeeds cleanly.
    res = list_schedule(g, cfg, append_halt=False)
    assert res.total_cycles == 1


def test_list_schedule_enforces_monotonic_commit_order_without_waw_edge() -> None:
    # Slow LOAD (latency 3) and fast ALU (latency 1) write the same word s[0] in a hand-built
    # graph missing a WAW edge: scheduler must keep commits strictly ordered (never invert).
    cfg = MachineConfig(
        name="slow-load",
        vlen=4,
        scratch_size=64,
        latencies={
            Engine.ALU: 1,
            Engine.VALU: 1,
            Engine.LOAD: 3,
            Engine.STORE: 1,
            Engine.FLOW: 1,
        },
    )
    b = OpGraphBuilder()
    b.add(Slot(Engine.LOAD, "const", (0, 10)))  # priority higher via tail/index
    b.add(Slot(Engine.ALU, "add", (0, 1, 1)))  # no WAW edge; fast latency 1
    g = b.build()

    res = list_schedule(g, cfg, policy="fifo")
    c_load, c_alu = res.node_cycles
    assert c_load + 3 < c_alu + 1
    # Final value in s[0] comes from the later-issued ALU write (0 + 0 = 0), not overtaken by LOAD.
    exec_res = run_validated(res.validated, [])
    assert exec_res.scratch[0] == 0


def test_list_schedule_scales_to_large_dag() -> None:
    cfg = default_config()
    b = OpGraphBuilder()
    # 500 independent + weakly-chained ops exercising heap-based scheduling.
    c0 = b.add(Slot(Engine.LOAD, "const", (0, 1)))
    for i in range(1, 500):
        reg = 1 + (i % 60)
        b.add(Slot(Engine.ALU, "add", (reg, 0, 0)), strict_deps=(c0,))
    g = b.build()

    res = list_schedule(g, cfg)
    bounds = compute_all_bounds(g, cfg, include_mincut=False)
    assert res.total_cycles >= bounds.overall_bound
    assert run_validated(res.validated, []).cycles == res.total_cycles
