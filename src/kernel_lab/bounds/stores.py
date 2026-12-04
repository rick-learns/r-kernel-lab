"""Store-engine release/tail window lower bound."""

from __future__ import annotations

from kernel_lab.bounds.common import BoundResult, engine_window_bound
from kernel_lab.graph import OpGraph, ScheduleWindows
from kernel_lab.isa import Engine, MachineConfig


def store_bound(
    graph: OpGraph,
    config: MachineConfig,
    *,
    windows: ScheduleWindows | None = None,
) -> BoundResult:
    """Compute the exact ``Engine.STORE`` release/tail window bound.

    See :func:`kernel_lab.bounds.common.exact_window_bound` for the theorem and assumptions.
    """
    return engine_window_bound(graph, config, Engine.STORE, name="stores", windows=windows)
