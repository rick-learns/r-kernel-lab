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
from kernel_lab.isa import Engine, Slot, compact_config, pipelined_config


def test_graph_builder_ancestors_descendants_and_strict_descendants() -> None:
    b = OpGraphBuilder()
    n0 = b.add(Slot(Engine.LOAD, "const", (0, 1)), tag="c0")
    n1 = b.add(Slot(Engine.LOAD, "const", (1, 2)), weak_deps=(n0,), tag="c1")
    n2 = b.add(Slot(Engine.ALU, "add", (2, 0, 1)), strict_deps=(n1,), tag="add")
    n3 = b.add(Slot(Engine.STORE, "store", (0, 2)), weak_deps=(n2,), tag="st")
    g = b.build()

    assert len(g) == 4
    assert g.topo_order == (0, 1, 2, 3)
    assert ancestors(g, n3) == frozenset({n0, n1, n2})
    assert ancestors(g, n3, strict_only=True) == frozenset()
    assert descendants(g, n0) == frozenset({n1, n2, n3})
    assert descendants(g, n0, strict_only=True) == frozenset()
    # n0 ->(weak) n1 ->(strict) n2 ->(weak) n3: both n2 and n3 are strict descendants of n0,
    # whereas n1 is reachable only via a weak edge.
    assert strict_descendants(g, n0) == frozenset({n2, n3})
    assert strict_descendants(g, n2) == frozenset()


def test_graph_rejects_cycles_and_invalid_ids() -> None:
    n0 = OpNode(0, Slot(Engine.ALU, "add", (0, 0, 0)), strict_deps=(1,))
    n1 = OpNode(1, Slot(Engine.ALU, "add", (1, 0, 0)), strict_deps=(0,))
    with pytest.raises(GraphError, match="cycle"):
        OpGraph([n0, n1])

    bad_id = OpNode(2, Slot(Engine.FLOW, "nop"))
    with pytest.raises(GraphError, match="mismatched node_id"):
        OpGraph([bad_id])


def test_from_slots_derives_raw_war_and_waw_dependencies() -> None:
    cfg = compact_config()
    slots = [
        Slot(Engine.LOAD, "const", (0, 10)),  # 0: writes s[0]
        Slot(Engine.ALU, "add", (1, 0, 0)),  # 1: reads s[0], writes s[1] -> strict(0)
        Slot(Engine.LOAD, "const", (0, 20)),  # 2: writes s[0] -> WAW strict(0), WAR weak(1)
        Slot(Engine.ALU, "add", (2, 0, 1)),  # 3: reads s[0], s[1] -> strict(1, 2)
    ]
    g_ro = OpGraph.from_slots(slots, cfg, allow_read_old=True)
    assert g_ro[1].strict_deps == (0,)
    assert g_ro[2].strict_deps == (0,)
    assert g_ro[2].weak_deps == (1,)
    assert set(g_ro[3].strict_deps) == {1, 2}

    g_strict = OpGraph.from_slots(slots, cfg, allow_read_old=False)
    assert set(g_strict[2].strict_deps) == {0, 1}
    assert g_strict[2].weak_deps == ()


def test_from_slots_rejects_jump_ops() -> None:
    cfg = compact_config()
    with pytest.raises(GraphError, match="jump"):
        OpGraph.from_slots([Slot(Engine.FLOW, "jump", (0,))], cfg)


def test_compute_windows_unit_and_pipelined_latency() -> None:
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

    # pipelined_config: LOAD latency=2, ALU latency=1
    # n0 issues at 0 (commits at 2), n1 issues at 2 (commits at 3), n2 issues at 3 (commits at 5)
    w_pipe = compute_windows(g, pipelined_config())
    assert w_pipe.release == (0, 2, 3)
    assert w_pipe.tail == (4, 2, 1)
    assert w_pipe.critical_path == (0, 1, 2)
    assert w_pipe.critical_path_length == 5
