"""Scratch-footprint and mandatory-liveness pressure bounds."""

from __future__ import annotations

from dataclasses import dataclass

from kernel_lab.bounds.common import BoundResult
from kernel_lab.graph import OpGraph, ScheduleWindows, compute_windows
from kernel_lab.isa import MachineConfig, slot_footprint


@dataclass(frozen=True)
class ScratchBoundResult:
    """Scratch-footprint statistics and sound scratch-pressure makespan bound.

    Theorem (sound for arbitrary positive engine latencies):
        For any node ``u`` writing scratch word ``w`` with strict consumer(s) ``v`` reading ``w``,
        in every valid schedule of makespan ``T <= H``:
        - ``u`` commits at ``t[u] + L(u) <= (H - 1 - tail[u]) + L(u) = latest_commit(u, H)``;
        - the last consumer issues at ``t[v] >= max_{v} release[v] = earliest_last_use(u, w)``.
        Whenever ``latest_commit(u, H) <= earliest_last_use(u, w)``, word ``w`` is guaranteed
        live throughout the closed interval ``[latest_commit(u, H), earliest_last_use(u, w)]``.
        The peak count of distinct guaranteed-live words at any cycle ``c``, ``live(H)``, is
        monotonically non-increasing in ``H``. If ``live(H) > config.scratch_size``, no valid
        schedule of makespan ``<= H`` fits in scratch, so ``T >= H + 1``.
    """

    bound: BoundResult
    allocated_words: int
    max_single_op_words: int
    mandatory_live_at_horizon: int
    horizon_checked: int
    scratch_capacity: int
    fits_allocated: bool


def _mandatory_live_peak(
    intervals: list[tuple[int, int, tuple[int, ...]]],
    horizon: int,
) -> tuple[int, int]:
    """Return ``(peak_live_words, witness_cycle)`` for a candidate makespan horizon."""
    # Each entry is (tail_minus_lat, earliest_last_use, words) where
    # latest_commit = (horizon - 1) - tail_minus_lat.
    events: list[tuple[int, int, tuple[int, ...]]] = []
    for tail_minus_lat, last_use, words in intervals:
        start = (horizon - 1) - tail_minus_lat
        if start <= last_use:
            events.append((start, 0, words))
            events.append((last_use + 1, 1, words))

    if not events:
        return 0, 0

    # Sweep-line across event cycles; end events (kind=1) at cycle c remove before
    # start events (kind=0) at cycle c add? Wait: closed interval [start, last_use]
    # removes at last_use + 1, so at any cycle c all removals for intervals ending
    # at c-1 occur before additions starting at c.
    events.sort(key=lambda e: (e[0], -e[1]))
    active_counts: dict[int, int] = {}
    peak = 0
    peak_cycle = 0
    idx = 0
    n_ev = len(events)
    while idx < n_ev:
        cycle = events[idx][0]
        while idx < n_ev and events[idx][0] == cycle:
            _, kind, words = events[idx]
            if kind == 1:
                for w in words:
                    cnt = active_counts.get(w, 0) - 1
                    if cnt <= 0:
                        active_counts.pop(w, None)
                    else:
                        active_counts[w] = cnt
            else:
                for w in words:
                    active_counts[w] = active_counts.get(w, 0) + 1
            idx += 1
        if len(active_counts) > peak:
            peak = len(active_counts)
            peak_cycle = cycle
    return peak, peak_cycle


def scratch_bound(
    graph: OpGraph,
    config: MachineConfig,
    *,
    windows: ScheduleWindows | None = None,
    base_horizon: int | None = None,
) -> ScratchBoundResult:
    """Compute scratch footprint metrics and mandatory-liveness makespan lower bound."""
    win = windows if windows is not None else compute_windows(graph, config)
    all_words: set[int] = set()
    max_op_words = 0
    footprints = [slot_footprint(node.slot, config) for node in graph.nodes]

    for fp in footprints:
        op_words = set(fp.reads) | set(fp.writes)
        all_words.update(op_words)
        if len(op_words) > max_op_words:
            max_op_words = len(op_words)

    # Build per-node mandatory-liveness descriptors: (tail[u] - lat[u], max_consumer_release, words)
    intervals: list[tuple[int, int, tuple[int, ...]]] = []
    for node in graph.nodes:
        u = node.node_id
        writes = footprints[u].writes
        if not writes:
            continue
        word_last_use: dict[int, int] = {}
        for v in graph.strict_children(u):
            v_reads = set(footprints[v].reads)
            rel_v = win.release[v]
            for w in writes:
                if w in v_reads:
                    prev = word_last_use.get(w)
                    if prev is None or rel_v > prev:
                        word_last_use[w] = rel_v
        if not word_last_use:
            continue
        by_last_use: dict[int, list[int]] = {}
        for w, last_use in word_last_use.items():
            by_last_use.setdefault(last_use, []).append(w)
        tail_minus_lat = win.tail[u] - config.latency(node.engine)
        for last_use, words in by_last_use.items():
            intervals.append((tail_minus_lat, last_use, tuple(words)))

    horizon = max(win.critical_path_length, base_horizon or 0)
    peak_at_horizon, witness_cycle = _mandatory_live_peak(intervals, horizon)
    cap = config.scratch_size

    lower_bound = 0
    if peak_at_horizon > cap:
        # Since _mandatory_live_peak is monotonically non-increasing in H, binary search
        # for the smallest H with peak <= cap.
        lo = horizon + 1
        hi = horizon + max(1, win.critical_path_length)
        while _mandatory_live_peak(intervals, hi)[0] > cap and hi < horizon + 10_000:
            hi = horizon + (hi - horizon) * 2
        while lo < hi:
            mid = (lo + hi) // 2
            if _mandatory_live_peak(intervals, mid)[0] > cap:
                lo = mid + 1
            else:
                hi = mid
        lower_bound = lo

    detail = (
        f"allocated={len(all_words)}/{cap}, max_op={max_op_words}, "
        f"mandatory_live@{horizon}={peak_at_horizon}"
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
