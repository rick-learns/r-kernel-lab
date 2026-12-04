"""Sound analytical and combinatorial lower bounds on schedule makespan and scratch."""

from __future__ import annotations

from dataclasses import dataclass

from kernel_lab.bounds.common import BoundResult, WindowWitness, exact_window_bound
from kernel_lab.bounds.flow import flow_bound
from kernel_lab.bounds.loads import load_bound
from kernel_lab.bounds.mincut import two_sided_cut_bound
from kernel_lab.bounds.scratch import ScratchBoundResult, scratch_bound
from kernel_lab.bounds.stores import store_bound
from kernel_lab.bounds.ve import ve_bound
from kernel_lab.graph import OpGraph, compute_windows
from kernel_lab.isa import MachineConfig


@dataclass(frozen=True)
class BoundsReport:
    """Aggregated suite of proven lower bounds for an OpGraph on a MachineConfig."""

    critical_path: BoundResult
    ve: BoundResult
    loads: BoundResult
    stores: BoundResult
    flow: BoundResult
    scratch: ScratchBoundResult
    mincut: BoundResult | None
    overall_bound: int
    binding: tuple[str, ...]

    def all_bounds(self) -> tuple[BoundResult, ...]:
        items = [
            self.critical_path,
            self.ve,
            self.loads,
            self.stores,
            self.flow,
            self.scratch.bound,
        ]
        if self.mincut is not None:
            items.append(self.mincut)
        return tuple(items)


def compute_all_bounds(
    graph: OpGraph,
    config: MachineConfig,
    *,
    include_mincut: bool = True,
    respect_flexibility: bool = False,
    max_cut_pivots: int = 48,
    cut_grid_den: int = 4,
) -> BoundsReport:
    """Compute the full lower-bound suite (CP, VE, loads, stores, flow, scratch, min-cut).

    When ``respect_flexibility=True``, ``ve_bound`` requires
    ``config.latency(Engine.ALU) >= config.latency(Engine.VALU)`` so scalarization cannot
    shorten release/tail windows.
    """
    windows = compute_windows(graph, config)
    cp_result = BoundResult(
        name="critical_path",
        lower_bound=windows.critical_path_length,
        detail=(
            f"critical path length {windows.critical_path_length} "
            f"across {len(windows.critical_path)} op(s)"
        ),
        witness={"path_nodes": len(windows.critical_path)},
    )
    ve_res = ve_bound(graph, config, windows=windows, respect_flexibility=respect_flexibility)
    ld_res = load_bound(graph, config, windows=windows)
    st_res = store_bound(graph, config, windows=windows)
    fl_res = flow_bound(graph, config, windows=windows)
    mc_res = (
        two_sided_cut_bound(
            graph,
            config,
            windows=windows,
            max_pivots=max_cut_pivots,
            grid_den=cut_grid_den,
        )
        if include_mincut
        else None
    )

    pre_scratch_max = max(
        cp_result.lower_bound,
        ve_res.lower_bound,
        ld_res.lower_bound,
        st_res.lower_bound,
        fl_res.lower_bound,
        mc_res.lower_bound if mc_res is not None else 0,
    )
    sc_res = scratch_bound(graph, config, windows=windows, base_horizon=pre_scratch_max)

    all_items = [cp_result, ve_res, ld_res, st_res, fl_res, sc_res.bound]
    if mc_res is not None:
        all_items.append(mc_res)
    overall = max(item.lower_bound for item in all_items)
    binding = tuple(item.name for item in all_items if item.lower_bound == overall)

    return BoundsReport(
        critical_path=cp_result,
        ve=ve_res,
        loads=ld_res,
        stores=st_res,
        flow=fl_res,
        scratch=sc_res,
        mincut=mc_res,
        overall_bound=overall,
        binding=binding,
    )


__all__ = [
    "BoundResult",
    "BoundsReport",
    "ScratchBoundResult",
    "WindowWitness",
    "compute_all_bounds",
    "exact_window_bound",
    "flow_bound",
    "load_bound",
    "scratch_bound",
    "store_bound",
    "two_sided_cut_bound",
    "ve_bound",
]
