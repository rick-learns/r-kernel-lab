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
from kernel_lab.isa import (
    Engine,
    MachineConfig,
    Slot,
    compact_config,
    pipelined_config,
    slot_footprint,
)
from kernel_lab.pack import list_schedule


def optimal_makespan_bruteforce(
    graph: OpGraph,
    config: MachineConfig,
    *,
    allow_scalarize: bool = False,
) -> int:
    """Exact branch-and-bound optimal schedule length for tiny DAGs (independent oracle).

    Prunes solely with ``best_t - dur`` (never uses ``compute_windows`` / ``tail`` under test).
    """
    n = len(graph)
    if n == 0:
        return 0

    order = list(graph.topo_order)
    durations = [op_completion_duration(graph[i].slot, config) for i in range(n)]
    latencies = [config.latency(graph[i].engine) for i in range(n)]
    limits = {eng: config.limit(eng) for eng in Engine}
    vlen = config.vlen
    alu_lat = config.latency(Engine.ALU)
    can_scal_cfg = allow_scalarize and limits[Engine.ALU] >= vlen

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

    assigned = [-1] * n
    chosen_lat = [0] * n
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
            earliest = max(earliest, assigned[p] + chosen_lat[p])
        for p in node.weak_deps:
            earliest = max(earliest, assigned[p])

        eng = node.engine
        cap = limits[eng]
        dur = durations[u]
        lat = latencies[u]
        latest = best_t - dur
        for c in range(earliest, latest + 1):
            # Option 1: issue on native engine
            used = cycle_usage.get((c, eng), 0)
            if used < cap:
                assigned[u] = c
                chosen_lat[u] = lat
                cycle_usage[(c, eng)] = used + 1
                dfs(pos + 1, max(cur_makespan, c + dur))
                cycle_usage[(c, eng)] = used
                assigned[u] = -1

            # Option 2: scalarize flexible VALU op onto vlen ALU slots
            if can_scal_cfg and eng is Engine.VALU and node.flexible:
                alu_used = cycle_usage.get((c, Engine.ALU), 0)
                if alu_used + vlen <= limits[Engine.ALU] and c + alu_lat < best_t:
                    assigned[u] = c
                    chosen_lat[u] = alu_lat
                    cycle_usage[(c, Engine.ALU)] = alu_used + vlen
                    dfs(pos + 1, max(cur_makespan, c + alu_lat))
                    cycle_usage[(c, Engine.ALU)] = alu_used
                    assigned[u] = -1

    dfs(0, 0)
    return best_t


def _optimal_makespan_with_scratch_limit(graph: OpGraph, config: MachineConfig) -> int:
    """Exact branch-and-bound optimal makespan subject to peak live value words <= scratch_size."""
    n = len(graph)
    order = list(graph.topo_order)
    durations = [op_completion_duration(graph[i].slot, config) for i in range(n)]
    latencies = [config.latency(graph[i].engine) for i in range(n)]
    limits = {eng: config.limit(eng) for eng in Engine}
    footprints = [slot_footprint(graph[i].slot, config) for i in range(n)]

    # For each node u, map each written word w to its strict consumer node IDs reading w.
    consumers_by_node: list[list[tuple[int, ...]]] = []
    for u in range(n):
        word_consumers: list[tuple[int, ...]] = []
        for w in footprints[u].writes:
            cs = tuple(v for v in graph.strict_children(u) if w in footprints[v].reads)
            if cs:
                word_consumers.append(cs)
        consumers_by_node.append(word_consumers)

    def peak_live_values(sched: list[int], horizon: int) -> int:
        live = [0] * (horizon + 2)
        for u in range(n):
            commit = sched[u] + latencies[u]
            for cs in consumers_by_node[u]:
                last_use = max(sched[v] for v in cs)
                for c in range(commit, last_use + 1):
                    if c < len(live):
                        live[c] += 1
        return max(live, default=0)

    # Upper bound: sequential execution (at most max live across serial order, or generous bound).
    best_t = sum(durations) + 1
    assigned = [-1] * n
    cycle_usage: dict[tuple[int, Engine], int] = {}

    def dfs(pos: int, cur_makespan: int) -> None:
        nonlocal best_t
        if cur_makespan >= best_t:
            return
        if pos == n:
            if peak_live_values(assigned, cur_makespan) <= config.scratch_size:
                best_t = cur_makespan
            return
        u = order[pos]
        node = graph[u]
        earliest = 0
        for p in node.strict_deps:
            earliest = max(earliest, assigned[p] + latencies[p])
        for p in node.weak_deps:
            earliest = max(earliest, assigned[p])
        eng = node.engine
        cap = limits[eng]
        dur = durations[u]
        for c in range(earliest, best_t - dur + 1):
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
    report = compute_all_bounds(graph, cfg, include_mincut=True, respect_flexibility=False)

    assert report.overall_bound <= t_opt
    for b in report.all_bounds():
        assert b.lower_bound <= t_opt, f"{b.name} ({b.lower_bound}) > optimal ({t_opt})"


@pytest.mark.parametrize("alu_lat", [1, 2])
@pytest.mark.parametrize("seed", range(8))
def test_bounds_sound_under_scalarization_by_bruteforce(alu_lat: int, seed: int) -> None:
    # latency(ALU) >= latency(VALU) == 1, ALU limit >= vlen so scalarization is active.
    cfg = MachineConfig(
        name=f"tiny-scal-alu{alu_lat}",
        vlen=2,
        scratch_size=128,
        slot_limits={
            Engine.ALU: 2,
            Engine.VALU: 1,
            Engine.LOAD: 1,
            Engine.STORE: 1,
            Engine.FLOW: 1,
        },
        latencies={
            Engine.ALU: alu_lat,
            Engine.VALU: 1,
            Engine.LOAD: 1,
            Engine.STORE: 1,
            Engine.FLOW: 1,
        },
    )
    graph = _random_tiny_dag(2000 + seed, n_nodes=7, config=cfg)
    t_opt = optimal_makespan_bruteforce(graph, cfg, allow_scalarize=True)
    report = compute_all_bounds(graph, cfg, include_mincut=True, respect_flexibility=True)

    assert report.overall_bound <= t_opt
    for b in report.all_bounds():
        assert b.lower_bound <= t_opt, f"{b.name} ({b.lower_bound}) > optimal ({t_opt})"


def test_ve_bound_respect_flexibility_rejects_faster_alu() -> None:
    cfg = MachineConfig(
        name="faster-alu",
        vlen=4,
        scratch_size=128,
        latencies={
            Engine.ALU: 1,
            Engine.VALU: 2,
            Engine.LOAD: 1,
            Engine.STORE: 1,
            Engine.FLOW: 1,
        },
    )
    b = OpGraphBuilder()
    b.add(Slot(Engine.VALU, "add", (0, 4, 8)), flexible=True)
    g = b.build()

    with pytest.raises(ValueError, match="latency\\(ALU\\) >= latency\\(VALU\\)"):
        ve_bound(g, cfg, respect_flexibility=True)
    with pytest.raises(ValueError, match="latency\\(ALU\\) >= latency\\(VALU\\)"):
        compute_all_bounds(g, cfg, respect_flexibility=True)
    # Non-flexible mode remains valid for arbitrary latencies.
    assert ve_bound(g, cfg, respect_flexibility=False).lower_bound == 2


def test_load_window_bound_beats_naive_count_and_critical_path() -> None:
    cfg = compact_config()  # load limit = 1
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

    flex_res = ve_bound(g, cfg, respect_flexibility=True)
    assert flex_res.lower_bound == 2
    assert flex_res.lower_bound == optimal_makespan_bruteforce(g, cfg, allow_scalarize=True)

    rigid_res = ve_bound(g, cfg, respect_flexibility=False)
    assert rigid_res.lower_bound == 4
    assert rigid_res.lower_bound == optimal_makespan_bruteforce(g, cfg, allow_scalarize=False)


def test_two_sided_mincut_beats_cp_and_single_engine_bounds() -> None:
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

    report = compute_all_bounds(g, cfg, include_mincut=True, cut_grid_den=4)
    assert report.critical_path.lower_bound == 3
    assert report.loads.lower_bound == 6
    assert report.ve.lower_bound == 6
    assert report.mincut is not None
    assert report.mincut.lower_bound == 8
    assert two_sided_cut_bound(g, cfg, pivots=[piv]).lower_bound == 8
    assert report.overall_bound == 8
    assert "mincut" in report.binding
    assert report.overall_bound <= optimal_makespan_bruteforce(g, cfg)


def test_mincut_iterative_handles_2000_node_chain() -> None:
    # A 2000-node chain would overflow Python's recursion limit under recursive Dinic DFS.
    cfg = compact_config()
    b = OpGraphBuilder()
    prev = b.add(Slot(Engine.LOAD, "const", (0, 1)))
    for i in range(1, 2000):
        if i % 2 == 0:
            prev = b.add(Slot(Engine.LOAD, "const", (0, i)), strict_deps=(prev,))
        else:
            prev = b.add(Slot(Engine.ALU, "add", (1, 0, 0)), strict_deps=(prev,))
    g = b.build()

    res = two_sided_cut_bound(g, cfg, max_pivots=2, grid_den=1)
    assert 0 < res.lower_bound <= 2000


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


def test_scratch_bound_sound_against_scratch_constrained_oracle() -> None:
    # Pre-allocation SSA DAG with 4 distinct virtual outputs reduced in 2 steps.
    # Target machine has scratch_size=3 words (vlen=1): at horizon=CP=3, all 4 values are
    # simultaneously live > 3, so scratch pressure forces T >= 4, matching the exact
    # scratch-constrained optimum!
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
    s0 = b.add(Slot(Engine.ALU, "add", (4, 0, 1)), strict_deps=(lds[0], lds[1]))
    s1 = b.add(Slot(Engine.ALU, "add", (5, 2, 3)), strict_deps=(lds[2], lds[3]))
    b.add(Slot(Engine.ALU, "add", (6, 4, 5)), strict_deps=(s0, s1))
    g = b.build()

    cp = compute_windows(g, cfg).critical_path_length
    res = scratch_bound(g, cfg)
    t_opt = _optimal_makespan_with_scratch_limit(g, cfg)

    assert cp == 3
    assert res.mandatory_live_at_horizon == 4
    assert res.bound.lower_bound == 4
    assert res.bound.lower_bound <= t_opt
    assert t_opt == 4


def test_scratch_bound_counts_distinct_values_even_with_shared_placeholder_addr() -> None:
    # Two independent SSA nodes both using placeholder scratch address 0 still define 2
    # distinct live values when both feed a common consumer without WAR edges.
    cfg = MachineConfig(
        name="one-word",
        vlen=1,
        scratch_size=1,
        slot_limits={
            Engine.ALU: 2,
            Engine.VALU: 1,
            Engine.LOAD: 2,
            Engine.STORE: 1,
            Engine.FLOW: 1,
        },
    )
    b = OpGraphBuilder()
    n0 = b.add(Slot(Engine.LOAD, "const", (0, 1)))
    n1 = b.add(Slot(Engine.LOAD, "const", (0, 2)))
    b.add(Slot(Engine.ALU, "add", (0, 0, 0)), strict_deps=(n0, n1))
    g = b.build()

    res = scratch_bound(g, cfg)
    assert res.mandatory_live_at_horizon == 2
    assert res.bound.lower_bound > compute_windows(g, cfg).critical_path_length


def test_scratch_bound_post_allocation_reports_footprint_without_false_bound() -> None:
    # Concrete-address graph with WAR/WAW reuse fitting inside scratch_size=3:
    # every valid schedule fits in 3 words, so lower_bound == 0 and fits_allocated is True.
    cfg = MachineConfig(name="post-alloc", vlen=1, scratch_size=3)
    slots = [
        Slot(Engine.LOAD, "const", (0, 1)),
        Slot(Engine.LOAD, "const", (1, 2)),
        Slot(Engine.ALU, "add", (2, 0, 1)),
        Slot(Engine.LOAD, "const", (0, 3)),
        Slot(Engine.ALU, "add", (1, 2, 0)),
    ]
    g = OpGraph.from_slots(slots, cfg, allow_read_old=True)
    res = scratch_bound(g, cfg)

    assert res.fits_allocated is True
    assert res.allocated_words == 3
    assert res.mandatory_live_at_horizon <= cfg.scratch_size
    assert res.bound.lower_bound == 0


def test_scratch_bound_overwritten_word_regression() -> None:
    # Regression for NAV's 7-op counterexample (vlen=2, scratch=4, read-old on):
    # vbroadcast writes words {0, 1}, alu add overwrites word 1, then valu add reads {0, 1, 2, 3}.
    # Word 1 from vbroadcast must NOT remain live past its overwrite by alu add; otherwise the
    # scratch bound falsely reports 5 against a valid 4-cycle pack.
    cfg = MachineConfig(
        name="overwrite-repro",
        vlen=2,
        scratch_size=4,
        slot_limits={
            Engine.ALU: 4,
            Engine.VALU: 2,
            Engine.LOAD: 4,
            Engine.STORE: 1,
            Engine.FLOW: 1,
        },
    )
    slots = [
        Slot(Engine.LOAD, "const", (0, 10)),
        Slot(Engine.LOAD, "const", (1, 20)),
        Slot(Engine.LOAD, "const", (2, 30)),
        Slot(Engine.LOAD, "const", (3, 40)),
        Slot(Engine.VALU, "vbroadcast", (0, 1)),
        Slot(Engine.ALU, "add", (1, 1, 1)),
        Slot(Engine.VALU, "add", (2, 0, 2)),
    ]
    for allow_read_old in (True, False):
        g = OpGraph.from_slots(slots, cfg, allow_read_old=allow_read_old)
        sb = scratch_bound(g, cfg)
        report = compute_all_bounds(g, cfg, include_mincut=True)
        packed = list_schedule(g, cfg, allow_read_old=allow_read_old, append_halt=False)

        assert sb.mandatory_live_at_horizon <= cfg.scratch_size
        assert sb.bound.lower_bound == 0
        assert report.overall_bound <= packed.total_cycles
        if allow_read_old:
            assert packed.total_cycles == 4


def _random_tight_slots(rng: random.Random, n_ops: int, vlen: int, scratch_cap: int) -> list[Slot]:
    """Generate a valid straight-line slot sequence exercising partial vector overwrites & reuse."""
    vec_bases = list(range(0, scratch_cap - vlen + 1))
    slots: list[Slot] = [Slot(Engine.LOAD, "const", (w, w + 1)) for w in range(scratch_cap)]
    for _ in range(n_ops):
        kind = rng.randrange(6)
        if kind == 0:
            d = rng.randrange(scratch_cap)
            slots.append(Slot(Engine.LOAD, "const", (d, rng.randrange(16))))
        elif kind == 1:
            d = rng.randrange(scratch_cap)
            a = rng.randrange(scratch_cap)
            b = rng.randrange(scratch_cap)
            slots.append(Slot(Engine.ALU, rng.choice(["add", "xor"]), (d, a, b)))
        elif kind == 2:
            d = rng.choice(vec_bases)
            s = rng.randrange(scratch_cap)
            slots.append(Slot(Engine.VALU, "vbroadcast", (d, s)))
        elif kind == 3:
            d = rng.choice(vec_bases)
            a = rng.choice(vec_bases)
            b = rng.choice(vec_bases)
            slots.append(Slot(Engine.VALU, "add", (d, a, b)))
        elif kind == 4:
            d = rng.choice(vec_bases)
            a = rng.choice(vec_bases)
            b = rng.choice(vec_bases)
            c = rng.choice(vec_bases)
            slots.append(Slot(Engine.VALU, "madd", (d, a, b, c)))
        else:
            d = rng.randrange(scratch_cap)
            a = rng.randrange(scratch_cap)
            slots.append(Slot(Engine.FLOW, "add_imm", (d, a, 1)))
    return slots


@pytest.mark.parametrize("allow_read_old", [True, False])
def test_scratch_bound_fuzz_against_packer_with_tight_scratch(allow_read_old: bool) -> None:
    """Fuzz concrete-address programs sized to exact scratch footprint against the packer."""
    rng = random.Random(42 if allow_read_old else 99)
    for trial in range(120):
        vlen = rng.choice([2, 4])
        scratch_cap = vlen * rng.choice([2, 3])
        n_ops = rng.randint(4, 14)
        slots = _random_tight_slots(rng, n_ops, vlen, scratch_cap)
        pipelined = trial % 3 == 0
        cfg = MachineConfig(
            name=f"fuzz-{trial}",
            vlen=vlen,
            scratch_size=scratch_cap,
            slot_limits={
                Engine.ALU: rng.randint(1, 4),
                Engine.VALU: rng.randint(1, 2),
                Engine.LOAD: rng.randint(1, 4),
                Engine.STORE: 1,
                Engine.FLOW: 1,
            },
            latencies={
                Engine.ALU: 1,
                Engine.VALU: 2 if pipelined else 1,
                Engine.LOAD: 2 if pipelined else 1,
                Engine.STORE: 1,
                Engine.FLOW: 1,
            },
        )
        g = OpGraph.from_slots(slots, cfg, allow_read_old=allow_read_old)
        sb = scratch_bound(g, cfg)
        bounds = compute_all_bounds(
            g,
            cfg,
            include_mincut=False,
            respect_flexibility=False,
        )
        packed = list_schedule(g, cfg, allow_read_old=allow_read_old, append_halt=False)

        assert sb.mandatory_live_at_horizon <= cfg.scratch_size
        assert sb.bound.lower_bound == 0
        assert bounds.overall_bound <= packed.total_cycles


def test_empty_graph_bounds_and_pipelined_config_smoke() -> None:
    g = OpGraph([])
    report = compute_all_bounds(g, pipelined_config())
    assert report.overall_bound == 0
    assert report.scratch.allocated_words == 0
