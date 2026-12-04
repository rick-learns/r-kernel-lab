"""Unit tests for OpGraph construction, validation, ancestry, and schedule windows."""

from __future__ import annotations

import pytest

from kernel_lab.graph import (
    GraphError,
    OpGraph,
    OpGraphBuilder,
    OpNode,
    ancestors,
    compute_windows,
    descendants,
    strict_descendants,
)
from kernel_lab.isa import Engine, MachineConfig, Slot, compact_config, pipelined_config


def _sample_mixed_edge_graph() -> OpGraph:
    b = OpGraphBuilder()
    n0 = b.add(Slot(Engine.LOAD, "const", (0, 1)), tag="c0")
    n1 = b.add(Slot(Engine.LOAD, "const", (1, 2)), weak_deps=(n0,), tag="c1")
    n2 = b.add(Slot(Engine.ALU, "add", (2, 0, 1)), strict_deps=(n1,), tag="add")
    b.add(Slot(Engine.STORE, "store", (0, 2)), weak_deps=(n2,), tag="st")
    return b.build()


def test_ancestors_all_and_strict_only() -> None:
    g = _sample_mixed_edge_graph()
    assert g.topo_order == (0, 1, 2, 3)
    assert ancestors(g, 3) == frozenset({0, 1, 2})
    assert ancestors(g, 3, strict_only=True) == frozenset()
    assert ancestors(g, 2, strict_only=True) == frozenset({1})


def test_descendants_all_and_strict_only() -> None:
    g = _sample_mixed_edge_graph()
    assert descendants(g, 0) == frozenset({1, 2, 3})
    assert descendants(g, 0, strict_only=True) == frozenset()
    assert descendants(g, 1, strict_only=True) == frozenset({2})


def test_strict_descendants_tracks_paths_with_at_least_one_strict_edge() -> None:
    # 0 ->(weak) 1 ->(strict) 2 ->(weak) 3: both 2 and 3 are strict descendants of 0,
    # whereas 1 is reachable only via a weak edge.
    g = _sample_mixed_edge_graph()
    assert strict_descendants(g, 0) == frozenset({2, 3})
    assert strict_descendants(g, 2) == frozenset()


def test_graph_rejects_cycles() -> None:
    n0 = OpNode(0, Slot(Engine.ALU, "add", (0, 0, 0)), strict_deps=(1,))
    n1 = OpNode(1, Slot(Engine.ALU, "add", (1, 0, 0)), strict_deps=(0,))
    with pytest.raises(GraphError, match="cycle"):
        OpGraph([n0, n1])


def test_graph_rejects_mismatched_node_id() -> None:
    bad_id = OpNode(2, Slot(Engine.FLOW, "nop"))
    with pytest.raises(GraphError, match="mismatched node_id"):
        OpGraph([bad_id])


def test_from_slots_raw_war_waw_with_read_old() -> None:
    cfg = compact_config()
    slots = [
        Slot(Engine.LOAD, "const", (0, 10)),  # 0: writes s[0]
        Slot(Engine.ALU, "add", (1, 0, 0)),  # 1: reads s[0], writes s[1] -> strict(0)
        Slot(Engine.LOAD, "const", (0, 20)),  # 2: writes s[0] -> WAW strict(0), WAR weak(1)
        Slot(Engine.ALU, "add", (2, 0, 1)),  # 3: reads s[0], s[1] -> strict(1, 2)
    ]
    g = OpGraph.from_slots(slots, cfg, allow_read_old=True)
    assert g[1].strict_deps == (0,)
    assert g[2].strict_deps == (0,)
    assert g[2].weak_deps == (1,)
    assert set(g[3].strict_deps) == {1, 2}


def test_from_slots_war_strict_without_read_old() -> None:
    cfg = compact_config()
    slots = [
        Slot(Engine.LOAD, "const", (0, 10)),
        Slot(Engine.ALU, "add", (1, 0, 0)),
        Slot(Engine.LOAD, "const", (0, 20)),
    ]
    g = OpGraph.from_slots(slots, cfg, allow_read_old=False)
    assert set(g[2].strict_deps) == {0, 1}
    assert g[2].weak_deps == ()


def test_from_slots_order_memory_flag() -> None:
    cfg = compact_config()
    slots = [
        Slot(Engine.LOAD, "const", (0, 0)),  # 0: addr
        Slot(Engine.LOAD, "load", (1, 0)),  # 1: mem read
        Slot(Engine.STORE, "store", (0, 1)),  # 2: mem write (RAW on s[1], WAR on mem)
        Slot(Engine.LOAD, "load", (2, 0)),  # 3: mem read after store
    ]
    g_ordered = OpGraph.from_slots(slots, cfg, order_memory=True)
    assert 2 in g_ordered[3].strict_deps

    g_unordered = OpGraph.from_slots(slots, cfg, order_memory=False)
    assert 2 not in g_unordered[3].strict_deps
    assert g_unordered[3].strict_deps == (0,)


def test_from_slots_mixed_latency_windows() -> None:
    cfg = MachineConfig(
        name="mixed-lat",
        vlen=4,
        scratch_size=64,
        latencies={
            Engine.ALU: 1,
            Engine.VALU: 3,
            Engine.LOAD: 2,
            Engine.STORE: 1,
            Engine.FLOW: 1,
        },
    )
    slots = [
        Slot(Engine.LOAD, "const", (0, 1)),  # 0: lat=2 -> rel=0
        Slot(Engine.VALU, "vbroadcast", (4, 0)),  # 1: lat=3 -> rel=2
        Slot(Engine.ALU, "add", (10, 4, 4)),  # 2: lat=1 -> rel=5
        Slot(Engine.LOAD, "const", (0, 2)),  # 3: WAW on s[0] (strict 0), WAR on 1 (weak 1)
    ]
    g = OpGraph.from_slots(slots, cfg, allow_read_old=True)
    w = compute_windows(g, cfg)
    assert w.release == (0, 2, 5, 2)
    assert w.critical_path_length == 6


def test_from_slots_rejects_jump_ops() -> None:
    cfg = compact_config()
    with pytest.raises(GraphError, match="jump"):
        OpGraph.from_slots([Slot(Engine.FLOW, "jump", (0,))], cfg)


def test_compute_windows_unit_latency() -> None:
    b = OpGraphBuilder()
    n0 = b.add(Slot(Engine.LOAD, "const", (0, 5)))
    n1 = b.add(Slot(Engine.ALU, "add", (1, 0, 0)), strict_deps=(n0,))
    b.add(Slot(Engine.LOAD, "const", (2, 9)), strict_deps=(n1,))
    g = b.build()

    w_unit = compute_windows(g, compact_config())
    assert w_unit.release == (0, 1, 2)
    assert w_unit.tail == (2, 1, 0)
    assert w_unit.critical_path == (0, 1, 2)
    assert w_unit.critical_path_length == 3


def test_compute_windows_pipelined_latency() -> None:
    b = OpGraphBuilder()
    n0 = b.add(Slot(Engine.LOAD, "const", (0, 5)))
    n1 = b.add(Slot(Engine.ALU, "add", (1, 0, 0)), strict_deps=(n0,))
    b.add(Slot(Engine.LOAD, "const", (2, 9)), strict_deps=(n1,))
    g = b.build()

    # pipelined_config: LOAD latency=2, ALU latency=1
    w_pipe = compute_windows(g, pipelined_config())
    assert w_pipe.release == (0, 2, 3)
    assert w_pipe.tail == (4, 2, 1)
    assert w_pipe.critical_path == (0, 1, 2)
    assert w_pipe.critical_path_length == 5
