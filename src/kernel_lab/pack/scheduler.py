"""Cycle-by-cycle reference VLIW list scheduler with multi-cycle latency and hazard checks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from kernel_lab.graph import OpGraph, compute_windows, is_elementwise_valu
from kernel_lab.isa import (
    Bundle,
    Engine,
    MachineConfig,
    Program,
    Slot,
    ValidatedProgram,
    slot_footprint,
    validate_program,
)
from kernel_lab.pack.policies import BUILTIN_POLICIES, PriorityPolicy, resolve_policy


class PackError(RuntimeError):
    """Raised when an OpGraph cannot be packed onto the target MachineConfig."""


@dataclass(frozen=True)
class PackResult:
    """Validated VLIW Program produced by list scheduling an OpGraph."""

    program: Program
    validated: ValidatedProgram
    policy_name: str
    node_cycles: tuple[int, ...]
    issue_cycles: int
    total_cycles: int
    scalarized_nodes: int


def _scalarize_valu_slot(slot: Slot, vlen: int) -> tuple[Slot, ...]:
    """Expand an elementwise binary VALU slot into ``vlen`` equivalent scalar ALU slots."""
    vdst, va, vb = slot.args
    return tuple(Slot(Engine.ALU, slot.op, (vdst + k, va + k, vb + k)) for k in range(vlen))


def list_schedule(
    graph: OpGraph,
    config: MachineConfig,
    *,
    policy: str | PriorityPolicy = "critical_tail",
    allow_read_old: bool = True,
    append_halt: bool = True,
    allow_scalarize: bool = False,
) -> PackResult:
    """Pack an OpGraph into a validated VLIW Program using cycle-by-cycle list scheduling.

    Guarantees:
    - Respects all strict dependencies (``t[v] >= t[u] + latency(u.engine)``) and weak
      read-before dependencies (``t[v] >= t[u]``).
    - Respects per-engine slot limits, same-bundle scratch double-write bans, cross-bundle
      commit-cycle write collisions under multi-cycle latency, and ``allow_read_old``.
    - Optionally scalarizes ``flexible=True`` elementwise VALU ops onto ``vlen`` ALU slots
      when VALU is saturated and ``latency(ALU) == latency(VALU)``.
    - Always validates the emitted ``Program`` with ``validate_program``.
    """
    policy_name, policy_fn = resolve_policy(policy)
    n = len(graph)
    if n == 0:
        bundles: tuple[Bundle, ...] = (
            (Bundle.from_slots((Slot(Engine.FLOW, "halt"),)),) if append_halt else ()
        )
        prog = Program(bundles=bundles, metadata={"policy": policy_name})
        validated = validate_program(prog, config)
        total = validated.facts.static_cycles or 0
        return PackResult(
            program=prog,
            validated=validated,
            policy_name=policy_name,
            node_cycles=(),
            issue_cycles=len(bundles),
            total_cycles=total,
            scalarized_nodes=0,
        )

    # Check engine capacities up front so unschedulable graphs fail fast with PackError.
    can_scalarize_globally = (
        allow_scalarize
        and config.limit(Engine.ALU) >= config.vlen
        and config.latency(Engine.ALU) == config.latency(Engine.VALU)
    )
    for node in graph.nodes:
        if config.limit(node.engine) == 0:
            if (
                node.engine is Engine.VALU
                and node.flexible
                and is_elementwise_valu(node.slot)
                and can_scalarize_globally
            ):
                continue
            raise PackError(
                f"node {node.node_id} requires engine {node.engine.value!r} with slot limit 0"
            )

    windows = compute_windows(graph, config)
    priorities = policy_fn(graph, config, windows)
    if len(priorities) != n:
        raise ValueError(f"policy {policy_name!r} returned {len(priorities)} keys for {n} nodes")

    footprints = [slot_footprint(node.slot, config) for node in graph.nodes]
    unsched_strict = [len(node.strict_deps) for node in graph.nodes]
    unsched_weak = [len(node.weak_deps) for node in graph.nodes]
    earliest = [0] * n
    node_cycles = [-1] * n

    # Track scratch words committed at each future cycle to prevent multi-cycle commit conflicts.
    committed_scratch_at: dict[int, set[int]] = {}
    bundles_slots: list[list[Slot]] = []
    scheduled_count = 0
    scalarized_nodes = 0
    cycle = 0
    max_cycle_budget = config.max_cycles

    # Nodes whose strict + weak deps are all scheduled (waiting on earliest[u] <= cycle).
    ready_pool: set[int] = {i for i in range(n) if unsched_strict[i] == 0 and unsched_weak[i] == 0}

    while scheduled_count < n:
        if cycle >= max_cycle_budget:
            raise PackError(f"scheduler exceeded max_cycles={max_cycle_budget}")

        used_engine: dict[Engine, int] = {eng: 0 for eng in Engine}
        bundle_reads: set[int] = set()
        bundle_writes: set[int] = set()
        bundle_slots: list[Slot] = []

        # Within cycle `cycle`, keep placing the highest-priority feasible ready op.
        # Placing a node may immediately unlock weak-dependent children in the SAME cycle.
        while True:
            candidates = [u for u in ready_pool if earliest[u] <= cycle]
            if not candidates:
                break
            candidates.sort(key=lambda u: priorities[u], reverse=True)

            placed_any = False
            for u in candidates:
                node = graph[u]
                fp = footprints[u]
                eng = node.engine
                lat = config.latency(eng)
                commit_c = cycle + lat

                # Footprint conflict checks: same-bundle double-write, commit-cycle collision,
                # and optional read-old ban.
                if any(w in bundle_writes for w in fp.writes):
                    continue
                if fp.writes:
                    existing_commits = committed_scratch_at.get(commit_c)
                    if existing_commits and any(w in existing_commits for w in fp.writes):
                        continue
                if not allow_read_old:
                    if any(w in bundle_reads for w in fp.writes):
                        continue
                    if any(r in bundle_writes for r in fp.reads):
                        continue

                # Engine slot check (with optional scalarization fallback for flexible VALU).
                emit_slots: tuple[Slot, ...] | None = None
                emit_eng = eng
                emit_count = 1
                if used_engine[eng] + 1 <= config.limit(eng):
                    emit_slots = (node.slot,)
                elif (
                    can_scalarize_globally
                    and eng is Engine.VALU
                    and node.flexible
                    and is_elementwise_valu(node.slot)
                    and used_engine[Engine.ALU] + config.vlen <= config.limit(Engine.ALU)
                ):
                    emit_slots = _scalarize_valu_slot(node.slot, config.vlen)
                    emit_eng = Engine.ALU
                    emit_count = config.vlen
                    scalarized_nodes += 1

                if emit_slots is None:
                    continue

                # Commit placement of node u at `cycle`.
                ready_pool.remove(u)
                node_cycles[u] = cycle
                scheduled_count += 1
                used_engine[emit_eng] += emit_count
                bundle_slots.extend(emit_slots)
                bundle_reads.update(fp.reads)
                bundle_writes.update(fp.writes)
                if fp.writes:
                    committed_scratch_at.setdefault(commit_c, set()).update(fp.writes)

                for v in graph.strict_children(u):
                    unsched_strict[v] -= 1
                    dep_ready = cycle + lat
                    if dep_ready > earliest[v]:
                        earliest[v] = dep_ready
                    if unsched_strict[v] == 0 and unsched_weak[v] == 0:
                        ready_pool.add(v)

                for v in graph.weak_children(u):
                    unsched_weak[v] -= 1
                    if cycle > earliest[v]:
                        earliest[v] = cycle
                    if unsched_strict[v] == 0 and unsched_weak[v] == 0:
                        ready_pool.add(v)

                placed_any = True
                break

            if not placed_any:
                break

        bundles_slots.append(bundle_slots)
        cycle += 1

    # Optionally emit a FLOW.halt slot (reusing the final bundle if FLOW has room).
    if append_halt:
        if bundles_slots:
            last_flow = sum(1 for s in bundles_slots[-1] if s.engine is Engine.FLOW)
            if last_flow < config.limit(Engine.FLOW):
                bundles_slots[-1].append(Slot(Engine.FLOW, "halt"))
            else:
                bundles_slots.append([Slot(Engine.FLOW, "halt")])
        else:
            bundles_slots.append([Slot(Engine.FLOW, "halt")])

    bundles = tuple(Bundle.from_slots(slots) for slots in bundles_slots)
    prog = Program(
        bundles=bundles,
        metadata={"policy": policy_name, "nodes": n, "scalarized_nodes": scalarized_nodes},
    )
    validated = validate_program(prog, config)
    static_total = validated.facts.static_cycles
    assert static_total is not None
    return PackResult(
        program=prog,
        validated=validated,
        policy_name=policy_name,
        node_cycles=tuple(node_cycles),
        issue_cycles=len(bundles),
        total_cycles=static_total,
        scalarized_nodes=scalarized_nodes,
    )


def pack_best(
    graph: OpGraph,
    config: MachineConfig,
    *,
    policies: Sequence[str | PriorityPolicy] | None = None,
    allow_read_old: bool = True,
    append_halt: bool = True,
    allow_scalarize: bool = False,
) -> PackResult:
    """Run multiple priority policies and return the schedule with minimum total cycles."""
    chosen: Sequence[str | PriorityPolicy] = (
        tuple(BUILTIN_POLICIES.keys()) if policies is None else policies
    )
    if not chosen:
        raise ValueError("policies must be non-empty")

    best: PackResult | None = None
    for pol in chosen:
        res = list_schedule(
            graph,
            config,
            policy=pol,
            allow_read_old=allow_read_old,
            append_halt=append_halt,
            allow_scalarize=allow_scalarize,
        )
        if best is None or (res.total_cycles, res.issue_cycles) < (
            best.total_cycles,
            best.issue_cycles,
        ):
            best = res
    assert best is not None
    return best
