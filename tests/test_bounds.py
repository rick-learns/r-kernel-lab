"""Unit and brute-force soundness tests for all analytical and combinatorial bounds."""

from __future__ import annotations

import random

import pytest

from kernel_lab.bounds import (
    compute_all_bounds,
    flow_bound,
    load_bound,
    scratch_bound,
    store_bound,
    two_sided_cut_bound,
    ve_bound,
)
from kernel_lab.graph import OpGraph, OpGraphBuilder, compute_windows, op_completion_duration
from kernel_lab.isa import Engine, MachineConfig, Slot, compact_config, pipelined_config


def optimal_makespan_bruteforce(graph: OpGraph, config: MachineConfig) -> int:
    """Exact branch-and-bound optimal schedule length for tiny DAGs (soundness oracle)."""
    n = len(graph)
    if n == 0:
        return 0

    order = list(graph.topo_order)
    durations = [op_completion_duration(graph[i].slot, config) for i in range(n)]
    latencies = [config.latency(graph[i].engine) for i in range(n)]
    limits = {eng: config.limit(eng) for eng in Engine}
    windows = compute_windows(graph, config)

    # Greedy topological list schedule gives a valid initial upper bound.
    usage: dict[tuple[int, Engine], int] = {}
    sched: list[int] = [0] * n
    best_t = 0
    for u in order:
        node = graph[u]
        earliest = 0
        for p in node.strict_deps:
            earliest = max(earliest, sched[p] + latencies[p])
        for p in node.weak_deps:
            earliest = max(earliest, sched[p])
        c = earliest
        while usage.get((c, node.engine), 0) >= limits[node.engine]:
            c += 1
        sched[u] = c
        usage[(c, node.engine)] = usage.get((c, node.engine), 0) + 1
        best_t = max(best_t, c + durations[u])

    # Exact DFS with release/tail pruning to find the true optimal makespan.
    assigned = [-1] * n
    cycle_usage: dict[tuple[int, Engine], int] = {}

    def dfs(pos: int, cur_makespan: int) -> None:
        nonlocal best_t
        if cur_makespan >= best_t:
            return
        if pos == n:
            best_t = cur_makespan
            return
        u = order[pos]
        node = graph[u]
        earliest = 0
        for p in node.strict_deps:
            earliest = max(earliest, assigned[p] + latencies[p])
        for p in node.weak_deps:
            earliest = max(earliest, assigned[p])

        latest = best_t - 1 - windows.tail[u]
        eng = node.engine
        cap = limits[eng]
        dur = durations[u]
        for c in range(earliest, latest + 1):
            used = cycle_usage.get((c, eng), 0)
            if used >= cap:
                continue
            assigned[u] = c
            cycle_usage[(c, eng)] = used + 1
            dfs(pos + 1, max(cur_makespan, c + dur))
            cycle_usage[(c, eng)] = used
            assigned[u] = -1

    dfs(0, 0)
    return best_t


def _random_tiny_dag(seed: int, n_nodes: int, config: MachineConfig) -> OpGraph:
    """Generate a random acyclic OpGraph with mixed engines and strict/weak dependencies."""
    rng = random.Random(seed)
    vlen = config.vlen
    builder = OpGraphBuilder()
    engines = [Engine.ALU, Engine.VALU, Engine.LOAD, Engine.STORE, Engine.FLOW]

    for i in range(n_nodes):
        eng = rng.choice(engines)
        base = (i * vlen) % max(vlen, config.scratch_size - vlen)
        if eng is Engine.ALU:
            slot = Slot(Engine.ALU, "add", (base, 0, 1))
            flex = False
        elif eng is Engine.VALU:
            op = rng.choice(["add", "madd"])
            if op == "add":
                slot = Slot(Engine.VALU, "add", (base, 0, vlen))
                flex = rng.choice([True, False])
            else:
                slot = Slot(Engine.VALU, "madd", (base, 0, vlen, 0))
                flex = False
        elif eng is Engine.LOAD:
            slot = Slot(Engine.LOAD, "const", (base, i))
            flex = False
        elif eng is Engine.STORE:
            slot = Slot(Engine.STORE, "store", (0, base))
            flex = False
        else:
            slot = Slot(Engine.FLOW, "add_imm", (base, 0, 1))
            flex = False

        strict: list[int] = []
        weak: list[int] = []
        for p in range(i):
            r = rng.random()
            if r < 0.22:
                strict.append(p)
            elif r < 0.34:
                weak.append(p)
        builder.add(slot, strict_deps=strict, weak_deps=weak, flexible=flex)
    return builder.build()


@pytest.mark.parametrize("seed", range(20))
def test_all_bounds_sound_by_bruteforce_unit_latency(seed: int) -> None:
    cfg = MachineConfig(
        name="tiny-unit",
        vlen=4,
        scratch_size=128,
        slot_limits={
            Engine.ALU: 2,
            Engine.VALU: 1,
            Engine.LOAD: 1,
            Engine.STORE: 1,
            Engine.FLOW: 1,
        },
    )
    graph = _random_tiny_dag(seed, n_nodes=8, config=cfg)
    t_opt = optimal_makespan_bruteforce(graph, cfg)
    report = compute_all_bounds(graph, cfg, include_mincut=True)

    assert report.overall_bound <= t_opt
    for b in report.all_bounds():
        assert b.lower_bound <= t_opt, f"{b.name} ({b.lower_bound}) > optimal ({t_opt})"


@pytest.mark.parametrize("seed", range(15))
def test_all_bounds_sound_by_bruteforce_pipelined_latency(seed: int) -> None:
    cfg = MachineConfig(
        name="tiny-pipe",
        vlen=4,
        scratch_size=128,
        slot_limits={
            Engine.ALU: 2,
            Engine.VALU: 1,
            Engine.LOAD: 1,
            Engine.STORE: 1,
            Engine.FLOW: 1,
        },
        latencies={
            Engine.ALU: 1,
            Engine.VALU: 2,
            Engine.LOAD: 2,
            Engine.STORE: 1,
            Engine.FLOW: 1,
        },
    )
    graph = _random_tiny_dag(1000 + seed, n_nodes=7, config=cfg)
    t_opt = optimal_makespan_bruteforce(graph, cfg)
    report = compute_all_bounds(graph, cfg, include_mincut=True)

    assert report.overall_bound <= t_opt
    for b in report.all_bounds():
        assert b.lower_bound <= t_opt, f"{b.name} ({b.lower_bound}) > optimal ({t_opt})"


def test_load_window_bound_beats_naive_count_and_critical_path() -> None:
    cfg = compact_config()  # load limit = 1
    # Chain of 2 ALU ops -> 4 parallel LOADs -> chain of 2 ALU ops:
    # release of all 4 LOADs = 2, tail of all 4 LOADs = 2.
    # Critical path = 2 + 1 + 2 = 5, naive load floor = 4, but window = 2 + 4/1 + 2 = 8!
    b = OpGraphBuilder()
    a0 = b.add(Slot(Engine.ALU, "add", (0, 0, 0)))
    a1 = b.add(Slot(Engine.ALU, "add", (1, 0, 0)), strict_deps=(a0,))
    loads = [b.add(Slot(Engine.LOAD, "const", (2 + i, i)), strict_deps=(a1,)) for i in range(4)]
    c0 = b.add(Slot(Engine.ALU, "add", (10, 2, 3)), strict_deps=loads)
    b.add(Slot(Engine.ALU, "add", (11, 10, 4)), strict_deps=(c0,))
    g = b.build()

    lb = load_bound(g, cfg)
    assert lb.lower_bound == 8
    assert lb.lower_bound == optimal_makespan_bruteforce(g, cfg)


def test_ve_bound_respects_flexibility_and_combines_alu_valu() -> None:
    # vlen=4, valu=1, alu=4 => VE capacity = 8 lanes/cycle (= 2.0 VE/cycle)
    cfg = MachineConfig(
        name="flex-test",
        vlen=4,
        scratch_size=128,
        slot_limits={
            Engine.ALU: 4,
            Engine.VALU: 1,
            Engine.LOAD: 1,
            Engine.STORE: 1,
            Engine.FLOW: 1,
        },
    )
    b = OpGraphBuilder()
    for i in range(4):
        b.add(Slot(Engine.VALU, "add", (i * 4, 0, 4)), flexible=True)
    g = b.build()

    # With flexibility respected, 4 flexible VALU ops = 16 lanes / 8 lanes per cycle = 2 cycles
    flex_res = ve_bound(g, cfg, respect_flexibility=True)
    assert flex_res.lower_bound == 2

    # Without flexibility, 4 VALU ops on 1 VALU slot/cycle = 4 cycles
    rigid_res = ve_bound(g, cfg, respect_flexibility=False)
    assert rigid_res.lower_bound == 4


def test_two_sided_mincut_beats_cp_and_single_engine_bounds() -> None:
    # Two-phase bottleneck:
    # Phase 1: 4 independent LOADs (limit=1 -> 4 cycles) feeding a single pivot ALU op.
    # Phase 2: 4 independent rigid VALU ops (limit=1 -> 4 cycles, alu=0 so VE cap = 4 lanes).
    # Single-engine bounds: loads = 4 + tail(2) = 6, ve = release(2) + 4 = 6, CP = 3.
    # Wait: make Phase 1 feed directly into Phase 2 via pivot, with zero extra ops:
    # 4 LOADs -> pivot FLOW -> 4 VALU ops:
    # load window: r=0, tail=2 -> 0 + 4 + 2 = 6; ve window: r=2, tail=0 -> 2 + 4 + 0 = 6.
    # Now add 1 independent LOAD and 1 independent VALU? No: give 4 LOADs + 4 VALU where
    # each LOAD feeds a chain? Even simpler:
    # 4 LOADs (no deps) -> pivot -> 4 VALUs (dep on pivot).
    # Wait: for 4 LOADs -> pivot (FLOW) -> 4 VALUs:
    # Optimal schedule: cycles 0..3 = 4 LOADs, cycle 4 = pivot, cycles 5..8 = 4 VALUs -> T_opt = 9!
    # Look at single-engine windows:
    # - loads: release=0, tail=2 -> 0 + 4 + 2 = 6
    # - ve: release=2, tail=0 -> 2 + 4 + 0 = 6
    # - flow: release=1, tail=1 -> 1 + 1 + 1 = 3
    # - CP: 3
    # Look at two-sided min-cut at pivot (a=1 LOAD before, b=0 VE after):
    # All 4 LOADs are ancestors of pivot => MUST be in B (cost = 4/1 = 4).
    # All 4 VALUs are strict descendants of pivot => MUST be in A (cost = 4/1 = 4).
    # Min-cut = 4 + 4 = 8, strictly beating EVERY single-engine bound (6) and CP (3)!
    cfg = MachineConfig(
        name="two-phase",
        vlen=4,
        scratch_size=128,
        slot_limits={
            Engine.ALU: 0,
            Engine.VALU: 1,
            Engine.LOAD: 1,
            Engine.STORE: 1,
            Engine.FLOW: 1,
        },
    )
    b = OpGraphBuilder()
    lds = [b.add(Slot(Engine.LOAD, "const", (i, i))) for i in range(4)]
    piv = b.add(Slot(Engine.FLOW, "add_imm", (10, 0, 1)), strict_deps=lds)
    for i in range(4):
        b.add(Slot(Engine.VALU, "vbroadcast", (16 + i * 4, 10)), strict_deps=(piv,))
    g = b.build()

    report = compute_all_bounds(g, cfg, include_mincut=True)
    assert report.critical_path.lower_bound == 3
    assert report.loads.lower_bound == 6
    assert report.ve.lower_bound == 6
    assert report.mincut is not None
    assert report.mincut.lower_bound == 8
    assert two_sided_cut_bound(g, cfg, pivots=[piv]).lower_bound == 8
    assert report.overall_bound == 8
    assert "mincut" in report.binding
    assert report.overall_bound <= optimal_makespan_bruteforce(g, cfg)


def test_flow_and_store_bounds() -> None:
    cfg = compact_config()  # flow=1, store=1
    b = OpGraphBuilder()
    c = b.add(Slot(Engine.LOAD, "const", (0, 1)))
    f0 = b.add(Slot(Engine.FLOW, "add_imm", (1, 0, 1)), strict_deps=(c,))
    f1 = b.add(Slot(Engine.FLOW, "add_imm", (2, 0, 2)), strict_deps=(c,))
    b.add(Slot(Engine.STORE, "store", (0, 1)), strict_deps=(f0, f1))
    b.add(Slot(Engine.STORE, "store", (0, 2)), strict_deps=(f0, f1))
    g = b.build()

    assert flow_bound(g, cfg).lower_bound == 4  # r=1, 2 flows, tail=1
    assert store_bound(g, cfg).lower_bound == 4  # r=2, 2 stores, tail=0


def test_scratch_bound_detects_mandatory_liveness_pressure() -> None:
    # Tight scratch machine: scratch_size = 3 words, vlen = 1.
    # 4 parallel loads write s[0..3], all consumed by a 2-op reduction tree.
    # At horizon = CP = 3, all 4 loads must commit by cycle 1 and are read at cycle 1,
    # so 4 words are simultaneously live > scratch_size=3 -> bound raises T >= 4!
    cfg = MachineConfig(
        name="tiny-scratch",
        vlen=1,
        scratch_size=3,
        slot_limits={
            Engine.ALU: 4,
            Engine.VALU: 1,
            Engine.LOAD: 4,
            Engine.STORE: 1,
            Engine.FLOW: 1,
        },
    )
    b = OpGraphBuilder()
    lds = [b.add(Slot(Engine.LOAD, "const", (i, i))) for i in range(4)]
    s0 = b.add(Slot(Engine.ALU, "add", (0, 0, 1)), strict_deps=(lds[0], lds[1]))
    s1 = b.add(Slot(Engine.ALU, "add", (2, 2, 3)), strict_deps=(lds[2], lds[3]))
    b.add(Slot(Engine.ALU, "add", (0, 0, 2)), strict_deps=(s0, s1))
    g = b.build()

    res = scratch_bound(g, cfg)
    assert res.allocated_words == 4
    assert res.fits_allocated is False
    assert res.mandatory_live_at_horizon == 4
    assert res.bound.lower_bound > compute_windows(g, cfg).critical_path_length


def test_empty_graph_bounds_and_pipelined_config_smoke() -> None:
    g = OpGraph([])
    report = compute_all_bounds(g, pipelined_config())
    assert report.overall_bound == 0
    assert report.scratch.allocated_words == 0
