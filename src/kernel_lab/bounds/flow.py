"""Flow-engine release/tail window lower bound."""

from __future__ import annotations

from kernel_lab.bounds.common import BoundResult, engine_window_bound
from kernel_lab.graph import OpGraph, ScheduleWindows
from kernel_lab.isa import Engine, MachineConfig


def flow_bound(
    graph: OpGraph,
    config: MachineConfig,
    *,
    windows: ScheduleWindows | None = None,
) -> BoundResult:
    """Compute the exact release/tail window lower bound on ``Engine.FLOW`` slots.

    Theorem (sound for arbitrary positive engine latencies):
        Every ``FLOW`` op ``i`` issues in ``[release[i], T - 1 - tail[i]]`` and at most
        ``config.limit(Engine.FLOW)`` flow slots may issue per cycle. Maximizing
        ``r0 + ceil(|{i in FLOW : release[i] >= r0, tail[i] >= q0}| / limit(FLOW)) + q0``
        over all ``(r0, q0)`` yields a sound lower bound on schedule makespan ``T``.
    """
    return engine_window_bound(graph, config, Engine.FLOW, name="flow", windows=windows)
