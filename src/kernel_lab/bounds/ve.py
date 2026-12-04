"""Vector-equivalent (VE) and ALU/VALU release/tail window lower bounds."""

from __future__ import annotations

from collections import Counter

from kernel_lab.bounds.common import BoundResult, WindowWitness, exact_window_bound
from kernel_lab.graph import OpGraph, ScheduleWindows, compute_windows
from kernel_lab.isa import Engine, MachineConfig


def ve_bound(
    graph: OpGraph,
    config: MachineConfig,
    *,
    windows: ScheduleWindows | None = None,
    respect_flexibility: bool = True,
) -> BoundResult:
    """Compute the combined Vector-Equivalent (VE), ALU, and VALU window lower bound.

    Theorem:
        Measure compute demand in scalar-lane units: each ``VALU`` op weighs ``vlen``
        lanes and each ``ALU`` op weighs ``1`` lane. In any cycle, total issued lane
        demand is at most ``C_ve = limit(VALU) * vlen + limit(ALU)``.
        Applying ``exact_window_bound`` to:
        1. Combined ``ALU + VALU`` lane demand with capacity ``C_ve``;
        2. Scalar ``ALU`` demand with capacity ``limit(ALU)``;
        3. ``VALU`` demand with capacity ``limit(VALU)`` (counting only non-flexible
           ``VALU`` ops when ``respect_flexibility=True``, or all ``VALU`` ops when
           ``respect_flexibility=False``)
        produces three valid lower bounds on makespan ``T``. Their maximum is a sound
        lower bound on ``T``.

    Assumptions:
        - ``respect_flexibility=False``: sound for arbitrary positive engine latencies
          when ``VALU`` ops are not scalarized onto ``ALU``.
        - ``respect_flexibility=True``: remains sound even if a compiler scalarizes
          ``flexible=True`` ``VALU`` ops onto ``vlen`` ``ALU`` slots, **provided**
          ``config.latency(Engine.ALU) >= config.latency(Engine.VALU)`` (otherwise
          scalarizing onto a faster ``ALU`` could shorten release/tail windows). This
          precondition is enforced and raises ``ValueError`` if violated.
    """
    if respect_flexibility and config.latency(Engine.ALU) < config.latency(Engine.VALU):
        raise ValueError(
            "respect_flexibility=True requires latency(ALU) >= latency(VALU) "
            f"(got ALU={config.latency(Engine.ALU)}, VALU={config.latency(Engine.VALU)}); "
            "use respect_flexibility=False when scalarization is disabled"
        )

    win = windows if windows is not None else compute_windows(graph, config)
    vlen = config.vlen
    alu_cap = config.limit(Engine.ALU)
    valu_cap = config.limit(Engine.VALU)
    ve_cap = valu_cap * vlen + alu_cap

    ve_points: Counter[tuple[int, int]] = Counter()
    alu_points: Counter[tuple[int, int]] = Counter()
    valu_points: Counter[tuple[int, int]] = Counter()
    alu_count = 0
    valu_count = 0
    rigid_valu_count = 0

    for node in graph.nodes:
        key = (win.release[node.node_id], win.tail[node.node_id])
        if node.engine is Engine.ALU:
            alu_count += 1
            alu_points[key] += 1
            ve_points[key] += 1
        elif node.engine is Engine.VALU:
            valu_count += 1
            ve_points[key] += vlen
            if not (respect_flexibility and node.flexible):
                rigid_valu_count += 1
                valu_points[key] += 1

    if alu_count == 0 and valu_count == 0:
        return BoundResult(
            name="ve",
            lower_bound=0,
            detail="no ALU/VALU ops",
            witness={"alu_ops": 0, "valu_ops": 0, "ve_capacity_lanes": ve_cap},
        )

    candidates: list[tuple[str, WindowWitness]] = []
    if ve_points:
        if ve_cap == 0:
            raise ValueError("graph has ALU/VALU ops but combined VE capacity is 0")
        candidates.append(("ve_lanes", exact_window_bound(ve_points, ve_cap)))
    if alu_points:
        if alu_cap == 0:
            raise ValueError(f"graph has {alu_count} ALU ops but ALU limit is 0")
        candidates.append(("alu", exact_window_bound(alu_points, alu_cap)))
    if valu_points:
        if valu_cap == 0:
            raise ValueError(f"graph has {rigid_valu_count} rigid VALU ops but VALU limit is 0")
        candidates.append(("valu", exact_window_bound(valu_points, valu_cap)))

    sub_name, best = max(candidates, key=lambda item: item[1].cycles)
    total_ve = round(valu_count + alu_count / vlen, 3)
    return BoundResult(
        name="ve",
        lower_bound=best.cycles,
        detail=(
            f"{sub_name} window [r>={best.release}, tail>={best.tail}]: "
            f"{best.demand} / {best.capacity} per cycle -> {best.cycles} cycles "
            f"(total VE={total_ve})"
        ),
        witness={
            "binding_sub": sub_name,
            "alu_ops": alu_count,
            "valu_ops": valu_count,
            "rigid_valu_ops": rigid_valu_count,
            "total_ve": total_ve,
            "window_demand": best.demand,
            "capacity": best.capacity,
            "release": best.release,
            "tail": best.tail,
        },
    )
