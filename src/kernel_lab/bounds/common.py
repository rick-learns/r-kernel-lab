"""Shared bound dataclasses and exact release/tail window lower bound."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from kernel_lab.graph import OpGraph, ScheduleWindows, compute_windows
from kernel_lab.isa import Engine, MachineConfig


@dataclass(frozen=True)
class BoundResult:
    """Single proven lower bound on schedule makespan (in cycles) with its witness."""

    name: str
    lower_bound: int
    detail: str
    witness: Mapping[str, int | float | str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.lower_bound < 0:
            raise ValueError(f"lower_bound must be non-negative, got {self.lower_bound}")
        object.__setattr__(self, "witness", MappingProxyType(dict(self.witness)))


@dataclass(frozen=True)
class WindowWitness:
    """Witness realizing the exact maximum of the release/tail window bound."""

    cycles: int
    release: int
    tail: int
    demand: int
    capacity: int


def exact_window_bound(
    points: Mapping[tuple[int, int], int],
    capacity: int,
) -> WindowWitness:
    """Compute the exact release/tail window lower bound over all ``(release, tail)`` pairs.

    Theorem (arbitrary positive engine latencies):
        Let ``S`` be a set of operations where each ``i in S`` has integer weight ``w_i >= 0``,
        earliest issue cycle ``release[i]``, and minimum post-issue tail ``tail[i]`` (so every
        valid schedule of makespan ``T`` satisfies ``release[i] <= t[i] <= T - 1 - tail[i]``).
        If at most ``capacity >= 1`` weight may issue per cycle, then for every ``(r0, q0)``:

            W(r0, q0) = sum_{i in S : release[i] >= r0 and tail[i] >= q0} w_i
            W(r0, q0) > 0  ==>  T >= r0 + ceil(W(r0, q0) / capacity) + q0.

    Sweeps every distinct tail threshold ``q0`` present in ``points`` (plus ``0``) and every
    distinct release threshold ``r0`` in descending order, finding the exact global maximum
    across all ``(r0, q0) in N^2``.
    """
    if capacity < 1:
        raise ValueError(f"capacity must be >= 1, got {capacity}")
    if not points:
        return WindowWitness(cycles=0, release=0, tail=0, demand=0, capacity=capacity)

    distinct_tails = sorted({0} | {q for _, q in points})
    best = WindowWitness(cycles=0, release=0, tail=0, demand=0, capacity=capacity)

    for q0 in distinct_tails:
        by_release: Counter[int] = Counter()
        for (r, q), weight in points.items():
            if q >= q0 and weight > 0:
                by_release[r] += weight
        if not by_release:
            continue
        running_demand = 0
        for r0 in sorted(by_release, reverse=True):
            running_demand += by_release[r0]
            cycles = r0 + (running_demand + capacity - 1) // capacity + q0
            if cycles > best.cycles:
                best = WindowWitness(
                    cycles=cycles,
                    release=r0,
                    tail=q0,
                    demand=running_demand,
                    capacity=capacity,
                )

    return best


def engine_window_bound(
    graph: OpGraph,
    config: MachineConfig,
    engine: Engine,
    *,
    name: str,
    windows: ScheduleWindows | None = None,
) -> BoundResult:
    """Compute the exact release/tail window lower bound for a single execution engine."""
    win = windows if windows is not None else compute_windows(graph, config)
    points: Counter[tuple[int, int]] = Counter()
    total_ops = 0
    for node in graph.nodes:
        if node.engine is engine:
            points[(win.release[node.node_id], win.tail[node.node_id])] += 1
            total_ops += 1

    cap = config.limit(engine)
    if total_ops == 0:
        return BoundResult(
            name=name,
            lower_bound=0,
            detail=f"no {engine.value} ops",
            witness={"ops": 0, "capacity": cap},
        )
    if cap == 0:
        raise ValueError(f"graph has {total_ops} {engine.value} ops but slot limit is 0")

    w = exact_window_bound(points, cap)
    return BoundResult(
        name=name,
        lower_bound=w.cycles,
        detail=(
            f"{engine.value} window [r>={w.release}, tail>={w.tail}]: "
            f"{w.demand} ops / {cap} per cycle -> {w.cycles} cycles"
        ),
        witness={
            "ops": total_ops,
            "window_demand": w.demand,
            "capacity": cap,
            "release": w.release,
            "tail": w.tail,
        },
    )
