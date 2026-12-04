"""Priority policies for VLIW list scheduling."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType

from kernel_lab.graph import OpGraph, ScheduleWindows, descendants
from kernel_lab.isa import Engine, MachineConfig

PriorityKey = tuple[int | float, ...]
PriorityPolicy = Callable[[OpGraph, MachineConfig, ScheduleWindows], list[PriorityKey]]


def critical_tail_policy(
    graph: OpGraph,
    _config: MachineConfig,
    windows: ScheduleWindows,
) -> list[PriorityKey]:
    """Schedule longest remaining tail first, breaking ties by child fanout and node order."""
    return [
        (
            windows.tail[i],
            len(graph.strict_children(i)),
            -windows.release[i],
            -i,
        )
        for i in range(len(graph))
    ]


def min_slack_policy(
    graph: OpGraph,
    _config: MachineConfig,
    windows: ScheduleWindows,
) -> list[PriorityKey]:
    """Schedule tightest critical-path slack first (equivalent to maximizing release + tail)."""
    cp = windows.critical_path_length
    return [
        (
            -(cp - 1 - windows.tail[i] - windows.release[i]),
            windows.tail[i],
            len(graph.strict_children(i)),
            -i,
        )
        for i in range(len(graph))
    ]


def load_first_policy(
    graph: OpGraph,
    _config: MachineConfig,
    windows: ScheduleWindows,
) -> list[PriorityKey]:
    """Prioritize loads and load-feeding address ops ahead of equal-tail compute."""
    keys: list[PriorityKey] = []
    for i, node in enumerate(graph.nodes):
        feeds_load = any(graph[c].engine is Engine.LOAD for c in graph.strict_children(i))
        eng_boost = 2 if node.engine is Engine.LOAD else (1 if feeds_load else 0)
        keys.append((windows.tail[i] + eng_boost, eng_boost, windows.tail[i], -i))
    return keys


def descendant_fanout_policy(
    graph: OpGraph,
    _config: MachineConfig,
    windows: ScheduleWindows,
) -> list[PriorityKey]:
    """Prioritize nodes that unlock the largest total number of downstream operations."""
    return [
        (
            len(descendants(graph, i)),
            windows.tail[i],
            -windows.release[i],
            -i,
        )
        for i in range(len(graph))
    ]


def release_fifo_policy(
    graph: OpGraph,
    _config: MachineConfig,
    windows: ScheduleWindows,
) -> list[PriorityKey]:
    """Baseline FIFO order: earliest release cycle first, then graph node index."""
    return [(-windows.release[i], -i) for i in range(len(graph))]


BUILTIN_POLICIES: Mapping[str, PriorityPolicy] = MappingProxyType(
    {
        "critical_tail": critical_tail_policy,
        "min_slack": min_slack_policy,
        "load_first": load_first_policy,
        "fanout": descendant_fanout_policy,
        "fifo": release_fifo_policy,
    }
)


def resolve_policy(policy: str | PriorityPolicy) -> tuple[str, PriorityPolicy]:
    """Resolve a built-in policy name or custom callable to ``(name, callable)``."""
    if isinstance(policy, str):
        if policy not in BUILTIN_POLICIES:
            known = ", ".join(sorted(BUILTIN_POLICIES))
            raise ValueError(f"unknown priority policy {policy!r}; expected one of: {known}")
        return policy, BUILTIN_POLICIES[policy]
    name = getattr(policy, "__name__", "custom")
    return str(name), policy
