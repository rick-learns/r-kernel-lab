"""Static hazard, scratch-initialization, and utilization audits for VLIW programs."""

from __future__ import annotations

from dataclasses import dataclass

from kernel_lab.isa import (
    Engine,
    MachineConfig,
    Program,
    ProgramFacts,
    ValidatedProgram,
    lookup_op,
    slot_footprint,
    validate_program,
)


@dataclass(frozen=True)
class AuditPolicy:
    """Configurable strictness knobs shared by static and runtime audits."""

    allow_read_old: bool = True
    allow_unwritten_scratch: bool = True
    require_jump_free: bool = False


@dataclass(frozen=True)
class StaticAuditReport:
    """Structured result of static hazard and utilization checks on a Program."""

    facts: ProgramFacts
    unwritten_reads: frozenset[int]
    unwritten_reads_exact: bool
    same_bundle_read_old: tuple[tuple[int, frozenset[int]], ...]
    jump_pcs: tuple[int, ...]
    idle_slots: dict[Engine, int]
    ve_utilization: float
    issues: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.issues


def audit_static_validated(
    validated: ValidatedProgram,
    policy: AuditPolicy | None = None,
) -> StaticAuditReport:
    """Run static read-old, scratch-init, and utilization checks on a ValidatedProgram."""
    active_policy = policy or AuditPolicy()
    program = validated.program
    config = validated.config
    facts = validated.facts

    # Track when each scratch word becomes defined. For straight-line programs, track exact
    # visibility cycle (pc + latency); for jump programs, track words written anywhere prior
    # or conservatively across control-flow cycles.
    ready_cycle: dict[int, int] = {}
    unwritten_reads: set[int] = set()
    same_bundle_read_old: list[tuple[int, frozenset[int]]] = []
    jump_pcs: list[int] = []

    if not facts.jump_free:
        # In jump programs a loop body may read words written on a later PC from an earlier
        # iteration; collect all written words for conservative static reporting.
        all_written: set[int] = set()
        for bundle in program.bundles:
            for slot in bundle.all_slots():
                all_written.update(slot_footprint(slot, config).writes)
    else:
        all_written = set()

    for pc, bundle in enumerate(program.bundles):
        bundle_reads: set[int] = set()
        bundle_writes: set[int] = set()
        scheduled_ready: list[tuple[int, int]] = []
        has_jump = False

        for slot in bundle.all_slots():
            spec = lookup_op(slot.engine, slot.op)
            if spec is not None and spec.is_jump:
                has_jump = True
            fp = slot_footprint(slot, config)
            bundle_reads.update(fp.reads)
            bundle_writes.update(fp.writes)
            lat = config.latency(slot.engine)
            for addr in fp.writes:
                scheduled_ready.append((addr, pc + lat))

        if has_jump:
            jump_pcs.append(pc)

        overlap = bundle_reads & bundle_writes
        if overlap:
            same_bundle_read_old.append((pc, frozenset(overlap)))

        for addr in bundle_reads:
            if facts.jump_free:
                if addr not in ready_cycle or ready_cycle[addr] > pc:
                    unwritten_reads.add(addr)
            else:
                if addr not in all_written:
                    unwritten_reads.add(addr)

        for addr, vis_cycle in scheduled_ready:
            prev = ready_cycle.get(addr)
            if prev is None or vis_cycle < prev:
                ready_cycle[addr] = vis_cycle

    span = facts.issue_cycles if facts.issue_cycles is not None else facts.bundle_count
    idle_slots: dict[Engine, int] = {}
    for eng in Engine:
        capacity = span * config.limit(eng)
        idle_slots[eng] = max(0, capacity - facts.slot_counts[eng])

    max_ve = span * config.ve_per_cycle
    used_ve = facts.slot_counts[Engine.VALU] + facts.slot_counts[Engine.ALU] / config.vlen
    ve_util = (used_ve / max_ve) if max_ve > 0 else 0.0

    issues: list[str] = []
    if active_policy.require_jump_free and not facts.jump_free:
        issues.append(f"program contains jumps at pcs {jump_pcs}")
    if not active_policy.allow_read_old and same_bundle_read_old:
        pcs = [pc for pc, _ in same_bundle_read_old]
        issues.append(f"same-bundle scratch read-old disallowed (pcs {pcs})")
    if not active_policy.allow_unwritten_scratch and unwritten_reads:
        sample = sorted(unwritten_reads)[:8]
        issues.append(f"reads of unwritten/not-yet-ready scratch words: {sample}")

    return StaticAuditReport(
        facts=facts,
        unwritten_reads=frozenset(unwritten_reads),
        unwritten_reads_exact=facts.jump_free,
        same_bundle_read_old=tuple(same_bundle_read_old),
        jump_pcs=tuple(jump_pcs),
        idle_slots=idle_slots,
        ve_utilization=ve_util,
        issues=tuple(issues),
    )


def audit_static(
    program: Program,
    config: MachineConfig,
    policy: AuditPolicy | None = None,
) -> StaticAuditReport:
    """Run static ISA validation followed by read-old, scratch-init, and utilization checks.

    Raises:
        ValidationError: On hard ISA violations (slot overflow, out-of-bounds scratch,
            bad jump targets, or same-bundle scratch double-writes).
    """
    return audit_static_validated(validate_program(program, config), policy=policy)
