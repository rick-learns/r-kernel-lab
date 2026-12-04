"""Static validation for VLIW SIMD programs against a MachineConfig."""

from __future__ import annotations

from dataclasses import dataclass

from kernel_lab.isa.config import Engine, MachineConfig
from kernel_lab.isa.opcodes import OperandKind, Program, Slot, lookup_op, slot_footprint


class ValidationError(ValueError):
    """Raised when a program violates static ISA or MachineConfig constraints."""

    def __init__(self, message: str, *, pc: int | None = None, engine: Engine | None = None):
        self.pc = pc
        self.engine = engine
        prefix_parts: list[str] = []
        if pc is not None:
            prefix_parts.append(f"pc={pc}")
        if engine is not None:
            prefix_parts.append(engine.value)
        prefix = f"{' '.join(prefix_parts)}: " if prefix_parts else ""
        super().__init__(f"{prefix}{message}")


@dataclass(frozen=True)
class ProgramFacts:
    """Static summary produced when a program passes validation."""

    bundle_count: int
    jump_free: bool
    static_cycles: int | None
    issue_cycles: int | None
    drain_cycles: int
    slot_counts: dict[Engine, int]
    engine_floors: dict[Engine, int]
    peak_scratch: int


@dataclass(frozen=True)
class ValidatedProgram:
    """Typed witness that a Program passed static validation against a MachineConfig.

    Construct only via :func:`validate_program`.
    """

    program: Program
    config: MachineConfig
    facts: ProgramFacts


def _check_scratch_span(
    start: int,
    width: int,
    config: MachineConfig,
    *,
    pc: int,
    engine: Engine,
    op: str,
) -> None:
    if start < 0 or start + width > config.scratch_size:
        raise ValidationError(
            f"{op}: scratch range [{start}, {start + width}) out of [0, {config.scratch_size})",
            pc=pc,
            engine=engine,
        )


def _validate_slot(
    slot: Slot,
    config: MachineConfig,
    *,
    pc: int,
    bundle_count: int,
) -> tuple[tuple[int, ...], tuple[int, ...], bool]:
    """Validate one slot and return (reads, writes, is_jump)."""
    spec = lookup_op(slot.engine, slot.op)
    if spec is None:
        raise ValidationError(f"unknown op {slot.op!r}", pc=pc, engine=slot.engine)
    if len(slot.args) != len(spec.operands):
        raise ValidationError(
            f"{slot.op}: expected {len(spec.operands)} operands, got {len(slot.args)}",
            pc=pc,
            engine=slot.engine,
        )
    for arg in slot.args:
        if type(arg) is not int:
            raise ValidationError(
                f"{slot.op}: operands must be plain ints, got {type(arg).__name__}",
                pc=pc,
                engine=slot.engine,
            )

    if slot.engine is Engine.LOAD and slot.op == "load_lane":
        vdst, vaddr, lane = slot.args
        if vdst < 0 or vaddr < 0:
            raise ValidationError(
                f"load_lane: base addresses must be non-negative, got ({vdst}, {vaddr})",
                pc=pc,
                engine=slot.engine,
            )
        if not 0 <= lane < config.vlen:
            raise ValidationError(
                f"load_lane: lane {lane} out of [0, {config.vlen})",
                pc=pc,
                engine=slot.engine,
            )
        _check_scratch_span(vdst + lane, 1, config, pc=pc, engine=slot.engine, op=slot.op)
        _check_scratch_span(vaddr + lane, 1, config, pc=pc, engine=slot.engine, op=slot.op)
    else:
        for arg, kind in zip(slot.args, spec.operands, strict=True):
            if kind is OperandKind.SCALAR:
                _check_scratch_span(arg, 1, config, pc=pc, engine=slot.engine, op=slot.op)
            elif kind is OperandKind.VECTOR:
                _check_scratch_span(
                    arg,
                    config.vlen,
                    config,
                    pc=pc,
                    engine=slot.engine,
                    op=slot.op,
                )
            elif kind is OperandKind.LANE:
                if not 0 <= arg < config.vlen:
                    raise ValidationError(
                        f"{slot.op}: lane {arg} out of [0, {config.vlen})",
                        pc=pc,
                        engine=slot.engine,
                    )
            elif kind is OperandKind.TARGET:
                if not 0 <= arg <= bundle_count:
                    raise ValidationError(
                        f"{slot.op}: jump target {arg} out of [0, {bundle_count}]",
                        pc=pc,
                        engine=slot.engine,
                    )
            elif kind is OperandKind.REL_OFFSET:
                target = pc + 1 + arg
                if not 0 <= target <= bundle_count:
                    raise ValidationError(
                        f"{slot.op}: relative target {target} out of [0, {bundle_count}]",
                        pc=pc,
                        engine=slot.engine,
                    )

    fp = slot_footprint(slot, config)
    return fp.reads, fp.writes, spec.is_jump


def validate_program(program: Program, config: MachineConfig) -> ValidatedProgram:
    """Validate a program against config and return a ValidatedProgram with static facts."""
    bundle_count = len(program.bundles)
    jump_free = True
    issue_cycles = 0
    max_commit_cycle = 0
    halted = False
    slot_counts: dict[Engine, int] = {eng: 0 for eng in Engine}
    peak_scratch = 0

    for pc, bundle in enumerate(program.bundles):
        written_in_bundle: set[int] = set()
        for eng, slots in bundle.by_engine.items():
            if not isinstance(eng, Engine):
                raise ValidationError(f"unknown engine {eng!r}", pc=pc)
            limit = config.limit(eng)
            if len(slots) > limit:
                raise ValidationError(
                    f"{len(slots)} slots exceeds limit {limit}",
                    pc=pc,
                    engine=eng,
                )
            slot_counts[eng] += len(slots)
            for slot in slots:
                if slot.engine is not eng:
                    raise ValidationError(
                        f"slot engine {slot.engine.value!r} mismatches bundle key {eng.value!r}",
                        pc=pc,
                        engine=eng,
                    )
                reads, writes, is_jump = _validate_slot(
                    slot,
                    config,
                    pc=pc,
                    bundle_count=bundle_count,
                )
                if is_jump:
                    jump_free = False
                for addr in reads:
                    peak_scratch = max(peak_scratch, addr + 1)
                for addr in writes:
                    if addr in written_in_bundle:
                        raise ValidationError(
                            f"scratch word {addr} written twice in one bundle",
                            pc=pc,
                            engine=eng,
                        )
                    written_in_bundle.add(addr)
                    peak_scratch = max(peak_scratch, addr + 1)
                spec = lookup_op(slot.engine, slot.op)
                if not halted and (writes or (spec is not None and spec.writes_memory)):
                    max_commit_cycle = max(max_commit_cycle, pc + config.latency(eng))

        if not halted:
            issue_cycles += 1
            if any(s.op == "halt" for s in bundle.for_engine(Engine.FLOW)):
                halted = True

    engine_floors: dict[Engine, int] = {}
    for eng in Engine:
        count = slot_counts[eng]
        limit = config.limit(eng)
        engine_floors[eng] = 0 if count == 0 else -(-count // limit)

    drain_cycles = max(0, max_commit_cycle - issue_cycles) if jump_free else 0
    total_static = (issue_cycles + drain_cycles) if jump_free else None

    facts = ProgramFacts(
        bundle_count=bundle_count,
        jump_free=jump_free,
        static_cycles=total_static,
        issue_cycles=issue_cycles if jump_free else None,
        drain_cycles=drain_cycles,
        slot_counts=slot_counts,
        engine_floors=engine_floors,
        peak_scratch=peak_scratch,
    )
    return ValidatedProgram(program=program, config=config, facts=facts)
