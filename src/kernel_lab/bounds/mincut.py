"""Two-sided s-t min-cut lower bound using iterative exact integer Dinic max-flow."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from kernel_lab.bounds.common import BoundResult
from kernel_lab.graph import OpGraph, OpNode, ScheduleWindows, compute_windows, strict_descendants
from kernel_lab.isa import Engine, MachineConfig


class _Dinic:
    """Iterative, deterministic pure-Python Dinic max-flow solver for integer capacities."""

    def __init__(self, num_nodes: int) -> None:
        self.n = num_nodes
        self.adj: list[list[list[int]]] = [[] for _ in range(num_nodes)]

    def add_edge(self, u: int, v: int, cap: int) -> tuple[list[int], list[int]]:
        """Add a directed edge ``u -> v`` with capacity ``cap`` and return ``(fwd, rev)``."""
        fwd = [v, cap, len(self.adj[v])]
        rev = [u, 0, len(self.adj[u])]
        self.adj[u].append(fwd)
        self.adj[v].append(rev)
        return fwd, rev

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
                pushed = self._dfs_iter(source, sink, level, it)
                if pushed == 0:
                    break
                flow += pushed
        return flow

    def _dfs_iter(
        self,
        source: int,
        sink: int,
        level: list[int],
        it: list[int],
    ) -> int:
        """Iterative blocking-flow augmenting-path search (safe for arbitrarily deep DAGs)."""
        path_nodes: list[int] = [source]
        path_edges: list[list[int]] = []
        path_caps: list[int] = [1 << 62]

        while path_nodes:
            u = path_nodes[-1]
            if u == sink:
                pushed = path_caps[-1]
                for edge in path_edges:
                    edge[1] -= pushed
                    v = edge[0]
                    rev_idx = edge[2]
                    self.adj[v][rev_idx][1] += pushed
                return pushed

            edges = self.adj[u]
            advanced = False
            while it[u] < len(edges):
                edge = edges[it[u]]
                v, cap, _ = edge
                if cap > 0 and level[v] == level[u] + 1:
                    path_nodes.append(v)
                    path_edges.append(edge)
                    path_caps.append(min(path_caps[-1], cap))
                    advanced = True
                    break
                it[u] += 1

            if not advanced:
                level[u] = -1
                path_nodes.pop()
                if path_edges:
                    path_edges.pop()
                    path_caps.pop()
                    it[path_nodes[-1]] += 1
        return 0


class _PivotCutNetwork:
    """Reusable Dinic cut network for one pivot, resetting capacities without rebuilding edges."""

    def __init__(self, graph: OpGraph, pivot: int, strict_desc: frozenset[int]) -> None:
        n = len(graph)
        self.n = n
        self.source = n
        self.sink = n + 1
        self.strict_desc = strict_desc
        self.dinic = _Dinic(n + 2)
        self._inf_edges: list[tuple[list[int], list[int]]] = []
        self._src_cost_edges: list[tuple[int, list[int], list[int]]] = []
        self._snk_cost_edges: list[tuple[int, list[int], list[int]]] = []

        for i in range(n):
            if i == pivot:
                self._inf_edges.append(self.dinic.add_edge(self.source, i, 0))
            elif i in strict_desc:
                self._inf_edges.append(self.dinic.add_edge(i, self.sink, 0))
            if i not in strict_desc:
                fwd, rev = self.dinic.add_edge(self.source, i, 0)
                self._src_cost_edges.append((i, fwd, rev))
            fwd, rev = self.dinic.add_edge(i, self.sink, 0)
            self._snk_cost_edges.append((i, fwd, rev))
            for p in graph.all_parents(i):
                self._inf_edges.append(self.dinic.add_edge(i, p, 0))

    def solve(self, cost_b: list[int], cost_a: list[int]) -> int:
        """Reset capacities for ``(cost_b, cost_a)`` and return the exact cut numerator."""
        inf_cap = sum(cost_b) + sum(cost_a) + 1
        for fwd, rev in self._inf_edges:
            fwd[1] = inf_cap
            rev[1] = 0
        for i, fwd, rev in self._src_cost_edges:
            fwd[1] = cost_a[i]
            rev[1] = 0
        for i, fwd, rev in self._snk_cost_edges:
            fwd[1] = cost_b[i]
            rev[1] = 0

        forced_after = sum(cost_a[i] for i in self.strict_desc)
        return self.dinic.max_flow(self.source, self.sink) + forced_after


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


def _select_pivots(
    graph: OpGraph,
    windows: ScheduleWindows,
    max_pivots: int,
) -> list[int]:
    """Select up to ``max_pivots`` nodes spread evenly across distinct release levels."""
    n = len(graph)
    if max_pivots < 1:
        raise ValueError(f"max_pivots must be >= 1, got {max_pivots}")
    if n <= max_pivots:
        return list(range(n))

    by_release: dict[int, list[int]] = {}
    for node_id in range(n):
        by_release.setdefault(windows.release[node_id], []).append(node_id)

    levels = sorted(by_release)
    selected: list[int] = []
    if len(levels) >= max_pivots:
        # Spread one pivot per evenly spaced release level from earliest to latest.
        if max_pivots == 1:
            return [by_release[levels[0]][0]]
        last_idx = len(levels) - 1
        for k in range(max_pivots):
            lvl_idx = (k * last_idx) // (max_pivots - 1)
            selected.append(by_release[levels[lvl_idx]][0])
        return selected

    # Fewer distinct release levels than max_pivots: round-robin across all levels.
    offsets = {lvl: 0 for lvl in levels}
    while len(selected) < max_pivots:
        added = False
        for lvl in levels:
            bucket = by_release[lvl]
            pos = offsets[lvl]
            if pos < len(bucket):
                selected.append(bucket[pos])
                offsets[lvl] = pos + 1
                added = True
                if len(selected) >= max_pivots:
                    break
        if not added:
            break
    return selected


def two_sided_cut_bound(
    graph: OpGraph,
    config: MachineConfig,
    *,
    windows: ScheduleWindows | None = None,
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
        This minimum over ancestor-closed cuts is solved exactly by iterative integer Dinic
        max-flow with no additive constants or workload-specific offsets, and rounded up with
        ``ceil``.

    Cost note:
        Reuses the dependency-closure network once per pivot and runs up to
        ``len(pivots) * C(active_resources, 2) * grid_den * (grid_den + 1)`` max-flow solves
        in pure Python (on large graphs, lower ``max_pivots`` or ``grid_den`` to bound runtime).
    """
    if grid_den < 1:
        raise ValueError(f"grid_den must be >= 1, got {grid_den}")
    n = len(graph)
    if n == 0:
        return BoundResult(name="mincut", lower_bound=0, detail="empty graph")

    resources = _default_resources(graph, config)
    if len(resources) < 2:
        return BoundResult(
            name="mincut",
            lower_bound=0,
            detail="fewer than 2 active resources; single-engine bounds suffice",
            witness={"active_resources": len(resources)},
        )

    win = windows if windows is not None else compute_windows(graph, config)
    chosen_pivots = (
        list(pivots) if pivots is not None else _select_pivots(graph, win, max_pivots=max_pivots)
    )
    weight_pairs: list[tuple[int, int]] = [
        (a_num, b_num)
        for a_num in range(grid_den + 1)
        for b_num in range(grid_den + 1)
        if a_num != b_num
    ]
    resource_weights = [[r.weight(node, config) for node in graph.nodes] for r in resources]

    best_cycles = 0
    best_rational = 0.0
    best_witness: dict[str, int | float | str] = {}

    for pivot in chosen_pivots:
        s_desc = strict_descendants(graph, pivot)
        network = _PivotCutNetwork(graph, pivot, s_desc)

        for idx1 in range(len(resources)):
            r1 = resources[idx1]
            w1 = resource_weights[idx1]
            for idx2 in range(idx1 + 1, len(resources)):
                r2 = resources[idx2]
                w2 = resource_weights[idx2]
                lcm_cap = math.lcm(r1.capacity, r2.capacity)
                scale1 = lcm_cap // r1.capacity
                scale2 = lcm_cap // r2.capacity
                denom = grid_den * lcm_cap
                scaled1 = [w * scale1 for w in w1]
                scaled2 = [w * scale2 for w in w2]

                for a_num, b_num in weight_pairs:
                    a_comp = grid_den - a_num
                    b_comp = grid_den - b_num
                    cost_b = [a_num * scaled1[i] + a_comp * scaled2[i] for i in range(n)]
                    cost_a = [b_num * scaled1[i] + b_comp * scaled2[i] for i in range(n)]
                    num = network.solve(cost_b, cost_a)
                    cycles = (num + denom - 1) // denom
                    frac = num / denom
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
