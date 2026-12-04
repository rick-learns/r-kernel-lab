"""Two-sided s-t min-cut lower bound using exact integer Dinic max-flow."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from kernel_lab.bounds.common import BoundResult
from kernel_lab.graph import OpGraph, OpNode, strict_descendants
from kernel_lab.isa import Engine, MachineConfig


class _Dinic:
    """Compact, deterministic pure-Python Dinic max-flow solver for integer capacities."""

    def __init__(self, num_nodes: int) -> None:
        self.n = num_nodes
        self.adj: list[list[list[int]]] = [[] for _ in range(num_nodes)]

    def add_edge(self, u: int, v: int, cap: int) -> None:
        if cap <= 0:
            return
        fwd = [v, cap, len(self.adj[v])]
        rev = [u, 0, len(self.adj[u])]
        self.adj[u].append(fwd)
        self.adj[v].append(rev)

    def max_flow(self, source: int, sink: int) -> int:
        flow = 0
        level = [-1] * self.n

        while True:
            for i in range(self.n):
                level[i] = -1
            level[source] = 0
            q: deque[int] = deque([source])
            while q:
                u = q.popleft()
                next_level = level[u] + 1
                for v, cap, _ in self.adj[u]:
                    if cap > 0 and level[v] < 0:
                        level[v] = next_level
                        q.append(v)
            if level[sink] < 0:
                break

            it = [0] * self.n
            while True:
                pushed = self._dfs(source, sink, 1 << 62, level, it)
                if pushed == 0:
                    break
                flow += pushed
        return flow

    def _dfs(
        self,
        u: int,
        sink: int,
        pushed: int,
        level: list[int],
        it: list[int],
    ) -> int:
        if u == sink:
            return pushed
        edges = self.adj[u]
        while it[u] < len(edges):
            edge = edges[it[u]]
            v, cap, rev_idx = edge
            if cap > 0 and level[v] == level[u] + 1:
                tr = self._dfs(v, sink, min(pushed, cap), level, it)
                if tr > 0:
                    edge[1] -= tr
                    self.adj[v][rev_idx][1] += tr
                    return tr
            it[u] += 1
        return 0


@dataclass(frozen=True)
class _ResourceMetric:
    name: str
    capacity: int
    weight: Callable[[OpNode, MachineConfig], int]


def _default_resources(graph: OpGraph, config: MachineConfig) -> list[_ResourceMetric]:
    counts = graph.engine_counts()
    resources: list[_ResourceMetric] = []

    ve_cap = config.limit(Engine.VALU) * config.vlen + config.limit(Engine.ALU)
    if (counts[Engine.VALU] > 0 or counts[Engine.ALU] > 0) and ve_cap > 0:
        resources.append(
            _ResourceMetric(
                name="ve",
                capacity=ve_cap,
                weight=lambda node, cfg: (
                    cfg.vlen
                    if node.engine is Engine.VALU
                    else (1 if node.engine is Engine.ALU else 0)
                ),
            )
        )
    if counts[Engine.LOAD] > 0 and config.limit(Engine.LOAD) > 0:
        resources.append(
            _ResourceMetric(
                name="load",
                capacity=config.limit(Engine.LOAD),
                weight=lambda node, _cfg: 1 if node.engine is Engine.LOAD else 0,
            )
        )
    if counts[Engine.STORE] > 0 and config.limit(Engine.STORE) > 0:
        resources.append(
            _ResourceMetric(
                name="store",
                capacity=config.limit(Engine.STORE),
                weight=lambda node, _cfg: 1 if node.engine is Engine.STORE else 0,
            )
        )
    if counts[Engine.FLOW] > 0 and config.limit(Engine.FLOW) > 0:
        resources.append(
            _ResourceMetric(
                name="flow",
                capacity=config.limit(Engine.FLOW),
                weight=lambda node, _cfg: 1 if node.engine is Engine.FLOW else 0,
            )
        )
    return resources


def _solve_cut_for_pivot(
    graph: OpGraph,
    config: MachineConfig,
    pivot: int,
    strict_desc: frozenset[int],
    r1: _ResourceMetric,
    r2: _ResourceMetric,
    a_num: int,
    b_num: int,
    grid_den: int,
) -> tuple[int, int]:
    """Return ``(cut_numerator, denominator)`` so ``T >= cut_numerator / denominator``."""
    n = len(graph)
    lcm_cap = math.lcm(r1.capacity, r2.capacity)
    scale1 = lcm_cap // r1.capacity
    scale2 = lcm_cap // r2.capacity
    denom = grid_den * lcm_cap

    w1 = [r1.weight(node, config) for node in graph.nodes]
    w2 = [r2.weight(node, config) for node in graph.nodes]

    cost_b = [a_num * w1[i] * scale1 + (grid_den - a_num) * w2[i] * scale2 for i in range(n)]
    cost_a = [b_num * w1[i] * scale1 + (grid_den - b_num) * w2[i] * scale2 for i in range(n)]

    inf_cap = sum(cost_b) + sum(cost_a) + 1
    source, sink = n, n + 1
    dinic = _Dinic(n + 2)

    forced_after_cost = 0
    for i in range(n):
        if i == pivot:
            dinic.add_edge(source, i, inf_cap)
        elif i in strict_desc:
            dinic.add_edge(i, sink, inf_cap)
            forced_after_cost += cost_a[i]
        if i not in strict_desc and cost_a[i] > 0:
            dinic.add_edge(source, i, cost_a[i])
        if cost_b[i] > 0:
            dinic.add_edge(i, sink, cost_b[i])
        for p in graph.all_parents(i):
            dinic.add_edge(i, p, inf_cap)

    total_num = dinic.max_flow(source, sink) + forced_after_cost
    return total_num, denom


def _select_pivots(graph: OpGraph, max_pivots: int) -> list[int]:
    n = len(graph)
    if n <= max_pivots:
        return list(range(n))
    step = max(1, n // max_pivots)
    return list(range(0, n, step))[:max_pivots]


def two_sided_cut_bound(
    graph: OpGraph,
    config: MachineConfig,
    *,
    pivots: Sequence[int] | None = None,
    max_pivots: int = 48,
    grid_den: int = 4,
) -> BoundResult:
    """Compute the sound two-sided s-t min-cut lower bound across resource pairs and pivots.

    Theorem (sound for arbitrary positive engine latencies and weak read-before edges):
        Fix any pivot op ``x`` and any valid schedule ``t`` of makespan ``T``. Partition the
        DAG into ``B = {i : t[i] <= t[x]}`` (issued in ``t[x] + 1`` cycles) and
        ``A = {i : t[i] >= t[x] + 1}`` (issued in ``T - (t[x] + 1)`` cycles). Then:
        1. ``x in B``;
        2. ``B`` is ancestor-closed under both strict and weak dependencies;
        3. Every strict descendant of ``x`` (reachable via >= 1 strict edge) lies in ``A``.

        For any two machine resources ``(R1, R2)`` with per-cycle capacities ``(C1, C2)`` and
        convex weights ``a, b in [0, 1]``:
            ``sum_{i in B} (a * w1(i)/C1 + (1-a) * w2(i)/C2) <= t[x] + 1``
            ``sum_{i in A} (b * w1(i)/C1 + (1-b) * w2(i)/C2) <= T - (t[x] + 1)``
        Summing eliminates ``t[x] + 1``:
            ``T >= min_{valid (B, A)} [ cost_B(B) + cost_A(A) ]``.
        This minimum over ancestor-closed cuts is solved exactly by integer max-flow / min-cut
        with no additive constants or workload-specific offsets, and rounded up with ``ceil``.
    """
    if grid_den < 1:
        raise ValueError(f"grid_den must be >= 1, got {grid_den}")
    if len(graph) == 0:
        return BoundResult(name="mincut", lower_bound=0, detail="empty graph")

    resources = _default_resources(graph, config)
    if len(resources) < 2:
        return BoundResult(
            name="mincut",
            lower_bound=0,
            detail="fewer than 2 active resources; single-engine bounds suffice",
            witness={"active_resources": len(resources)},
        )

    chosen_pivots = (
        list(pivots) if pivots is not None else _select_pivots(graph, max_pivots=max_pivots)
    )
    weight_pairs: list[tuple[int, int]] = []
    for a_num in range(grid_den + 1):
        for b_num in range(grid_den + 1):
            if a_num != b_num:
                weight_pairs.append((a_num, b_num))

    best_cycles = 0
    best_rational = 0.0
    best_witness: dict[str, int | float | str] = {}

    for pivot in chosen_pivots:
        s_desc = strict_descendants(graph, pivot)
        for idx1 in range(len(resources)):
            for idx2 in range(idx1 + 1, len(resources)):
                r1, r2 = resources[idx1], resources[idx2]
                for a_num, b_num in weight_pairs:
                    num, den = _solve_cut_for_pivot(
                        graph,
                        config,
                        pivot,
                        s_desc,
                        r1,
                        r2,
                        a_num,
                        b_num,
                        grid_den,
                    )
                    cycles = (num + den - 1) // den
                    frac = num / den
                    if cycles > best_cycles or (cycles == best_cycles and frac > best_rational):
                        best_cycles = cycles
                        best_rational = frac
                        best_witness = {
                            "pivot": pivot,
                            "pivot_op": f"{graph[pivot].engine.value}.{graph[pivot].op}",
                            "resources": f"{r1.name}/{r2.name}",
                            "a": round(a_num / grid_den, 3),
                            "b": round(b_num / grid_den, 3),
                            "exact_rational": round(frac, 4),
                        }

    detail = (
        f"min-cut T >= {best_cycles} (exact {best_rational:.3f}) at pivot "
        f"#{best_witness.get('pivot', 0)} ({best_witness.get('resources', 'n/a')}, "
        f"a={best_witness.get('a', 0)}, b={best_witness.get('b', 0)})"
        if best_witness
        else "min-cut produced bound 0"
    )
    return BoundResult(
        name="mincut",
        lower_bound=best_cycles,
        detail=detail,
        witness=best_witness,
    )
