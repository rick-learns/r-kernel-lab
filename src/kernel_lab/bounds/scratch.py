"""Scratch-footprint and value-level mandatory-liveness pressure bounds."""

from __future__ import annotations

from dataclasses import dataclass

from kernel_lab.bounds.common import BoundResult
from kernel_lab.graph import OpGraph, ScheduleWindows, compute_windows
from kernel_lab.isa import MachineConfig, SlotFootprint, slot_footprint


@dataclass(frozen=True)
class ScratchBoundResult:
    """Scratch-footprint statistics and value-level mandatory-liveness makespan bound.

    Theorem (value-level mandatory liveness, sound for arbitrary positive latencies):
        Treat each output word ``(u, w)`` written by node ``u`` and consumed by at least one
        strict child ``v`` reading ``w`` for which ``u`` is a reaching writer (i.e. no
        intervening writer ``z`` of ``w`` lies on strict paths ``u ->+ z ->+ v``) as a
        distinct live value (1 word for a scalar output, up to ``vlen`` words for a vector
        output). In any valid schedule of makespan ``T <= H`` that admits a register
        allocation into ``C = config.scratch_size`` physical scratch words (without spilling
        or recomputation):
        - ``u`` commits at ``t[u] + L(u) <= (H - 1 - tail[u]) + L(u) = latest_commit(u, H)``;
        - the last consumer reads ``(u, w)`` at ``>= max_{v} release[v] = earliest_last_use(u, w)``.
        Whenever ``latest_commit(u, H) <= earliest_last_use(u, w)``, the value ``(u, w)`` is
        guaranteed live throughout the closed interval
        ``[latest_commit(u, H), earliest_last_use(u, w)]`` and must occupy a dedicated word.
        The peak simultaneously live value count ``live_values(H)`` is monotonically
        non-increasing in ``H``. If ``live_values(H) > C``, no schedule of makespan ``<= H``
        can fit in ``C`` scratch words, so ``T >= H + 1``.

    Scope note:
        - **Pre-allocation (virtual / SSA registers, or graphs with virtual addresses >= C):**
          ``live_values(H) > C`` yields a non-trivial makespan lower bound ``T >= H + 1``.
        - **Post-allocation (concrete addresses already in ``[0, C)`` with RAW/WAR/WAW edges):**
          reaching-writer filtering guarantees consecutive definitions of the same physical
          word have disjoint mandatory-liveness intervals at every ``H >= CP``, so
          ``mandatory_live_at_horizon <= allocated_words <= C``, ``lower_bound == 0``, and
          this result serves as a footprint and live-value pressure report.
    """

    bound: BoundResult
    allocated_words: int
    max_single_op_words: int
    mandatory_live_at_horizon: int
    horizon_checked: int
    scratch_capacity: int
    fits_allocated: bool


def _mandatory_live_peak(
    intervals: list[tuple[int, int, int]],
    horizon: int,
) -> tuple[int, int]:
    """Return ``(peak_live_value_words, witness_cycle)`` for a candidate makespan horizon."""
    # Each descriptor is (tail_minus_lat, earliest_last_use, width_words) where
    # latest_commit = (horizon - 1) - tail_minus_lat. Because each (producer, word) pair
    # appears in at most one descriptor, active value counts simply sum widths.
    events: list[tuple[int, int, int]] = []
    for tail_minus_lat, last_use, width in intervals:
        start = (horizon - 1) - tail_minus_lat
        if start <= last_use:
            events.append((start, 0, width))
            events.append((last_use + 1, 1, width))

    if not events:
        return 0, 0

    # Closed interval [start, last_use] removes at last_use + 1; process removals (kind=1)
    # before additions (kind=0) at the same cycle boundary.
    events.sort(key=lambda e: (e[0], -e[1]))
    active = 0
    peak = 0
    peak_cycle = 0
    idx = 0
    n_ev = len(events)
    while idx < n_ev:
        cycle = events[idx][0]
        while idx < n_ev and events[idx][0] == cycle:
            _, kind, width = events[idx]
            if kind == 1:
                active -= width
            else:
                active += width
            idx += 1
        if active > peak:
            peak = active
            peak_cycle = cycle
    return peak, peak_cycle


def _reaching_writer_masks(
    graph: OpGraph,
    footprints: list[SlotFootprint],
) -> tuple[list[int], list[int], dict[int, int]]:
    """Precompute bitmasks to filter overwritten definitions along strict DAG paths.

    Returns ``(strict_anc_mask, reach_mask, writers_mask)`` where:
    - ``strict_anc_mask[x]`` has bit ``a`` set iff some path ``a ->+ x`` starts with a strict
      edge from ``a`` (guaranteeing ``t[x] >= t[a] + L(a)`` in every valid schedule);
    - ``reach_mask[y]`` has bit ``z`` set iff ``z`` is reachable from ``y`` via >= 0 strict or
      weak edges (including ``y`` itself);
    - ``writers_mask[w]`` has bit ``u`` set iff node ``u`` writes scratch word ``w``.

    For writer ``u`` of ``w`` and strict child ``v`` reading ``w``, let
    ``strict_after_u = OR_{y in strict_children(u)} reach_mask[y]``. Any node ``z`` in
    ``strict_after_u & strict_anc_mask[v] & writers_mask[w]`` writes ``w`` with
    ``t[u] + L(u) <= t[z] < t[z] + L(z) <= t[v]``, proving ``z`` overwrites ``w`` between
    ``u`` and ``v`` so ``u`` is not a reaching writer of ``w`` for ``v``.
    """
    n = len(graph)
    strict_anc_mask = [0] * n
    for x in graph.topo_order:
        node = graph[x]
        mask = 0
        for p in node.strict_deps:
            mask |= (1 << p) | strict_anc_mask[p]
        for p in node.weak_deps:
            mask |= strict_anc_mask[p]
        strict_anc_mask[x] = mask

    reach_mask = [0] * n
    for y in reversed(graph.topo_order):
        mask = 1 << y
        for c in graph.all_children(y):
            mask |= reach_mask[c]
        reach_mask[y] = mask

    writers_mask: dict[int, int] = {}
    for node in graph.nodes:
        bit = 1 << node.node_id
        for w in footprints[node.node_id].writes:
            writers_mask[w] = writers_mask.get(w, 0) | bit

    return strict_anc_mask, reach_mask, writers_mask


def scratch_bound(
    graph: OpGraph,
    config: MachineConfig,
    *,
    windows: ScheduleWindows | None = None,
    base_horizon: int | None = None,
) -> ScratchBoundResult:
    """Compute scratch footprint metrics and value-level mandatory-liveness makespan bound."""
    win = windows if windows is not None else compute_windows(graph, config)
    all_words: set[int] = set()
    max_op_words = 0
    footprints = [slot_footprint(node.slot, config) for node in graph.nodes]

    for fp in footprints:
        op_words = set(fp.reads) | set(fp.writes)
        all_words.update(op_words)
        if len(op_words) > max_op_words:
            max_op_words = len(op_words)

    strict_anc_mask, reach_mask, writers_mask = _reaching_writer_masks(graph, footprints)

    # Build per-value mandatory-liveness descriptors: (tail[u] - lat[u], last_use, word_count).
    # Each (producer u, written word w) is counted once as a distinct value, and a strict
    # child v reading w extends (u, w)'s liveness only when u is a reaching writer of w for v
    # (not overwritten by an intervening writer z of w along strict paths u ->+ z ->+ v).
    intervals: list[tuple[int, int, int]] = []
    for node in graph.nodes:
        u = node.node_id
        writes = footprints[u].writes
        if not writes:
            continue
        strict_children = graph.strict_children(u)
        if not strict_children:
            continue
        strict_after_u = 0
        for y in strict_children:
            strict_after_u |= reach_mask[y]
        u_bit = 1 << u

        word_last_use: dict[int, int] = {}
        for v in strict_children:
            v_reads = set(footprints[v].reads)
            rel_v = win.release[v]
            between_u_v = strict_after_u & strict_anc_mask[v]
            for w in writes:
                if w not in v_reads:
                    continue
                w_writers = writers_mask[w]
                if w_writers != u_bit and (between_u_v & w_writers):
                    continue
                prev = word_last_use.get(w)
                if prev is None or rel_v > prev:
                    word_last_use[w] = rel_v
        if not word_last_use:
            continue
        by_last_use: dict[int, int] = {}
        for last_use in word_last_use.values():
            by_last_use[last_use] = by_last_use.get(last_use, 0) + 1
        tail_minus_lat = win.tail[u] - config.latency(node.engine)
        for last_use, word_count in by_last_use.items():
            intervals.append((tail_minus_lat, last_use, word_count))

    horizon = max(win.critical_path_length, base_horizon or 0)
    peak_at_horizon, witness_cycle = _mandatory_live_peak(intervals, horizon)
    cap = config.scratch_size

    lower_bound = 0
    if peak_at_horizon > cap:
        # Exact closed-form upper bound: every interval (tml, last_use, width) becomes empty
        # once (H - 1) - tml > last_use, i.e. H >= last_use + tml + 2, where peak == 0 <= cap.
        lo = horizon + 1
        hi = max(last_use + tml + 2 for tml, last_use, _ in intervals)
        hi = max(hi, lo)
        while lo < hi:
            mid = (lo + hi) // 2
            if _mandatory_live_peak(intervals, mid)[0] > cap:
                lo = mid + 1
            else:
                hi = mid
        lower_bound = lo

    detail = (
        f"allocated={len(all_words)}/{cap}, max_op={max_op_words}, "
        f"mandatory_live_values@{horizon}={peak_at_horizon}"
    )
    if lower_bound > 0:
        detail += f" -> scratch pressure requires T>={lower_bound}"

    bound = BoundResult(
        name="scratch",
        lower_bound=lower_bound,
        detail=detail,
        witness={
            "allocated_words": len(all_words),
            "max_single_op_words": max_op_words,
            "mandatory_live_at_horizon": peak_at_horizon,
            "witness_cycle": witness_cycle,
            "horizon_checked": horizon,
            "scratch_capacity": cap,
        },
    )
    return ScratchBoundResult(
        bound=bound,
        allocated_words=len(all_words),
        max_single_op_words=max_op_words,
        mandatory_live_at_horizon=peak_at_horizon,
        horizon_checked=horizon,
        scratch_capacity=cap,
        fits_allocated=len(all_words) <= cap,
    )
