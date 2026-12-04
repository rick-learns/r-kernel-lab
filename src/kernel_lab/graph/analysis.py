"""Ancestry queries, release/tail timing windows, and critical-path analysis on OpGraph."""

from __future__ import annotations

from dataclasses import dataclass

from kernel_lab.graph.dag import OpGraph, op_completion_duration
from kernel_lab.isa import MachineConfig


@dataclass(frozen=True)
class ScheduleWindows:
    """Exact earliest-issue (release) and minimum post-issue (tail) windows for an OpGraph.

    Theorem (soundness for arbitrary positive engine latencies):
        For every valid schedule ``t`` of makespan ``T`` respecting strict edges
        (``t[v] >= t[u] + latency(u.engine)``), weak edges (``t[v] >= t[u]``), and
        completion duration ``d(i)`` (``T >= t[i] + d(i)``):
        - ``t[i] >= release[i]`` for all ``i``;
        - ``T >= t[i] + 1 + tail[i]`` for all ``i`` (equivalently ``t[i] <= T - 1 - tail[i]``);
        - ``T >= critical_path_length``.
    """

    release: tuple[int, ...]
    tail: tuple[int, ...]
    critical_path: tuple[int, ...]
    critical_path_length: int

    def latest_issue(self, node_id: int, horizon: int) -> int:
        """Latest feasible issue cycle for ``node_id`` in any schedule of makespan <= horizon."""
        return horizon - 1 - self.tail[node_id]

    def slack(self, node_id: int, horizon: int) -> int:
        """Issue-cycle slack ``latest_issue - release`` under a target makespan horizon."""
        return self.latest_issue(node_id, horizon) - self.release[node_id]


def ancestors(graph: OpGraph, node_id: int, *, strict_only: bool = False) -> frozenset[int]:
    """Return all proper ancestors of ``node_id`` in ``graph``."""
    visited: set[int] = set()
    stack = list(graph[node_id].strict_deps if strict_only else graph.all_parents(node_id))
    while stack:
        u = stack.pop()
        if u in visited:
            continue
        visited.add(u)
        parents = graph[u].strict_deps if strict_only else graph.all_parents(u)
        stack.extend(parents)
    return frozenset(visited)


def descendants(graph: OpGraph, node_id: int, *, strict_only: bool = False) -> frozenset[int]:
    """Return all proper descendants of ``node_id`` in ``graph``."""
    visited: set[int] = set()
    stack = list(graph.strict_children(node_id) if strict_only else graph.all_children(node_id))
    while stack:
        u = stack.pop()
        if u in visited:
            continue
        visited.add(u)
        children = graph.strict_children(u) if strict_only else graph.all_children(u)
        stack.extend(children)
    return frozenset(visited)


def strict_descendants(graph: OpGraph, node_id: int) -> frozenset[int]:
    """Return all descendants reachable from ``node_id`` via a path containing >= 1 strict edge.

    For any valid schedule ``t`` with positive strict-edge latencies, every ``y`` in
    ``strict_descendants(graph, x)`` satisfies ``t[y] >= t[x] + 1``.
    """
    # seen[u] = False if reached only via weak edges so far, True if reached via >= 1 strict edge.
    seen: dict[int, bool] = {}
    stack: list[tuple[int, bool]] = [(node_id, False)]
    while stack:
        u, has_strict = stack.pop()
        for v in graph.strict_children(u):
            if not seen.get(v, False):
                seen[v] = True
                stack.append((v, True))
        for v in graph.weak_children(u):
            prev = seen.get(v)
            if prev is None or (has_strict and not prev):
                seen[v] = has_strict
                stack.append((v, has_strict))
    return frozenset(u for u, is_strict in seen.items() if is_strict)


def compute_windows(graph: OpGraph, config: MachineConfig) -> ScheduleWindows:
    """Compute release cycles, tail durations, and a witness critical path for ``graph``."""
    n = len(graph)
    if n == 0:
        return ScheduleWindows(release=(), tail=(), critical_path=(), critical_path_length=0)

    release = [0] * n
    prev_pred: list[int | None] = [None] * n

    for u in graph.topo_order:
        node = graph[u]
        best_r = 0
        best_p: int | None = None
        for p in node.strict_deps:
            cand = release[p] + config.latency(graph[p].engine)
            if cand > best_r:
                best_r = cand
                best_p = p
        for p in node.weak_deps:
            cand = release[p]
            if cand > best_r:
                best_r = cand
                best_p = p
        release[u] = best_r
        prev_pred[u] = best_p

    tail = [op_completion_duration(graph[i].slot, config) - 1 for i in range(n)]
    for u in reversed(graph.topo_order):
        lat_u = config.latency(graph[u].engine)
        t_u = tail[u]
        for v in graph.strict_children(u):
            cand = lat_u + tail[v]
            if cand > t_u:
                t_u = cand
        for v in graph.weak_children(u):
            cand = tail[v]
            if cand > t_u:
                t_u = cand
        tail[u] = t_u

    # Critical path length = max_i (release[i] + 1 + tail[i]); reconstruct from maximizing node.
    # For any node achieving the max, walking backward via prev_pred reaches a release=0 root,
    # and we only need the endpoint achieving max(release[i] + op_completion_duration(i)) since
    # tail propagation ensures max_i (release[i] + 1 + tail[i]) == max_i (release[i] + d(i)).
    end_node = max(
        range(n), key=lambda i: release[i] + op_completion_duration(graph[i].slot, config)
    )
    cp_len = release[end_node] + op_completion_duration(graph[end_node].slot, config)

    path: list[int] = []
    cur: int | None = end_node
    while cur is not None:
        path.append(cur)
        cur = prev_pred[cur]
    path.reverse()

    return ScheduleWindows(
        release=tuple(release),
        tail=tuple(tail),
        critical_path=tuple(path),
        critical_path_length=cp_len,
    )
