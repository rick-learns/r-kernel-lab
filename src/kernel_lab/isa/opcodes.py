"""Instruction opcodes, typed bundle/program IR, operand footprints, and JSON codecs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any

from kernel_lab.isa.config import Engine, MachineConfig


class OperandKind(StrEnum):
    """Kind of operand encoded in a slot argument tuple."""

    SCALAR = "scalar"
    VECTOR = "vector"
    IMM = "imm"
    LANE = "lane"
    TARGET = "target"
    REL_OFFSET = "rel_offset"


@dataclass(frozen=True)
class OpSpec:
    """Declarative specification for a single engine opcode."""

    engine: Engine
    name: str
    operands: tuple[OperandKind, ...]
    writes_first: bool = False
    is_jump: bool = False
    reads_memory: bool = False
    writes_memory: bool = False


BINARY_ALU_OPS: tuple[str, ...] = (
    "add",
    "sub",
    "mul",
    "div",
    "cdiv",
    "mod",
    "xor",
    "and",
    "or",
    "shl",
    "shr",
    "lt",
    "eq",
)


def _build_op_specs() -> dict[tuple[Engine, str], OpSpec]:
    specs: list[OpSpec] = []

    for op in BINARY_ALU_OPS:
        specs.append(
            OpSpec(
                engine=Engine.ALU,
                name=op,
                operands=(OperandKind.SCALAR, OperandKind.SCALAR, OperandKind.SCALAR),
                writes_first=True,
            )
        )
        specs.append(
            OpSpec(
                engine=Engine.VALU,
                name=op,
                operands=(OperandKind.VECTOR, OperandKind.VECTOR, OperandKind.VECTOR),
                writes_first=True,
            )
        )

    specs.extend(
        [
            OpSpec(
                engine=Engine.VALU,
                name="vbroadcast",
                operands=(OperandKind.VECTOR, OperandKind.SCALAR),
                writes_first=True,
            ),
            OpSpec(
                engine=Engine.VALU,
                name="madd",
                operands=(
                    OperandKind.VECTOR,
                    OperandKind.VECTOR,
                    OperandKind.VECTOR,
                    OperandKind.VECTOR,
                ),
                writes_first=True,
            ),
            OpSpec(
                engine=Engine.LOAD,
                name="const",
                operands=(OperandKind.SCALAR, OperandKind.IMM),
                writes_first=True,
            ),
            OpSpec(
                engine=Engine.LOAD,
                name="load",
                operands=(OperandKind.SCALAR, OperandKind.SCALAR),
                writes_first=True,
                reads_memory=True,
            ),
            OpSpec(
                engine=Engine.LOAD,
                name="vload",
                operands=(OperandKind.VECTOR, OperandKind.SCALAR),
                writes_first=True,
                reads_memory=True,
            ),
            OpSpec(
                engine=Engine.LOAD,
                name="load_lane",
                operands=(OperandKind.VECTOR, OperandKind.VECTOR, OperandKind.LANE),
                writes_first=True,
                reads_memory=True,
            ),
            OpSpec(
                engine=Engine.STORE,
                name="store",
                operands=(OperandKind.SCALAR, OperandKind.SCALAR),
                writes_memory=True,
            ),
            OpSpec(
                engine=Engine.STORE,
                name="vstore",
                operands=(OperandKind.SCALAR, OperandKind.VECTOR),
                writes_memory=True,
            ),
            OpSpec(
                engine=Engine.FLOW,
                name="select",
                operands=(
                    OperandKind.SCALAR,
                    OperandKind.SCALAR,
                    OperandKind.SCALAR,
                    OperandKind.SCALAR,
                ),
                writes_first=True,
            ),
            OpSpec(
                engine=Engine.FLOW,
                name="vselect",
                operands=(
                    OperandKind.VECTOR,
                    OperandKind.VECTOR,
                    OperandKind.VECTOR,
                    OperandKind.VECTOR,
                ),
                writes_first=True,
            ),
            OpSpec(
                engine=Engine.FLOW,
                name="add_imm",
                operands=(OperandKind.SCALAR, OperandKind.SCALAR, OperandKind.IMM),
                writes_first=True,
            ),
            OpSpec(
                engine=Engine.FLOW,
                name="jump",
                operands=(OperandKind.TARGET,),
                is_jump=True,
            ),
            OpSpec(
                engine=Engine.FLOW,
                name="cond_jump",
                operands=(OperandKind.SCALAR, OperandKind.TARGET),
                is_jump=True,
            ),
            OpSpec(
                engine=Engine.FLOW,
                name="cond_jump_rel",
                operands=(OperandKind.SCALAR, OperandKind.REL_OFFSET),
                is_jump=True,
            ),
            OpSpec(
                engine=Engine.FLOW,
                name="jump_indirect",
                operands=(OperandKind.SCALAR,),
                is_jump=True,
            ),
            OpSpec(engine=Engine.FLOW, name="halt", operands=()),
            OpSpec(engine=Engine.FLOW, name="nop", operands=()),
        ]
    )

    return {(s.engine, s.name): s for s in specs}


OP_SPECS: Mapping[tuple[Engine, str], OpSpec] = _build_op_specs()


def lookup_op(engine: Engine, op: str) -> OpSpec | None:
    """Return the OpSpec for (engine, op), or None if unknown."""
    return OP_SPECS.get((engine, op))


@dataclass(frozen=True)
class Slot:
    """Single operation scheduled into one engine slot of a bundle."""

    engine: Engine
    op: str
    args: tuple[int, ...] = ()

    def to_json_obj(self) -> list[Any]:
        return [self.op, *self.args]

    @classmethod
    def from_json_obj(cls, engine: Engine, raw: Any) -> Slot:
        if not isinstance(raw, (list, tuple)) or not raw or not isinstance(raw[0], str):
            raise ValueError(f"Malformed slot for {engine.value}: {raw!r}")
        args: list[int] = []
        for item in raw[1:]:
            if type(item) is not int:
                raise ValueError(f"Slot operands must be plain ints, got {item!r}")
            args.append(item)
        return cls(engine=engine, op=raw[0], args=tuple(args))


@dataclass(frozen=True)
class Bundle:
    """One VLIW cycle containing zero or more operations per engine."""

    by_engine: Mapping[Engine, tuple[Slot, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        frozen = {eng: tuple(slots) for eng, slots in self.by_engine.items()}
        object.__setattr__(self, "by_engine", MappingProxyType(frozen))

    @classmethod
    def from_slots(cls, slots: Sequence[Slot]) -> Bundle:
        grouped: dict[Engine, list[Slot]] = {}
        for slot in slots:
            grouped.setdefault(slot.engine, []).append(slot)
        return cls(by_engine={eng: tuple(items) for eng, items in grouped.items()})

    def for_engine(self, engine: Engine) -> tuple[Slot, ...]:
        return self.by_engine.get(engine, ())

    def all_slots(self) -> tuple[Slot, ...]:
        out: list[Slot] = []
        for eng in Engine:
            out.extend(self.by_engine.get(eng, ()))
        return tuple(out)

    def is_empty(self) -> bool:
        return not any(self.by_engine.values())

    def to_json_obj(self) -> dict[str, list[list[Any]]]:
        return {
            eng.value: [slot.to_json_obj() for slot in slots]
            for eng, slots in self.by_engine.items()
            if slots
        }

    @classmethod
    def from_json_obj(cls, raw: Any) -> Bundle:
        if not isinstance(raw, dict):
            raise ValueError(f"Bundle must be a dict, got {type(raw).__name__}")
        grouped: dict[Engine, tuple[Slot, ...]] = {}
        for key, raw_slots in raw.items():
            try:
                eng = Engine(key)
            except ValueError as exc:
                raise ValueError(f"Unknown engine {key!r}") from exc
            if not isinstance(raw_slots, list):
                raise ValueError(f"Engine {key!r} slots must be a list")
            grouped[eng] = tuple(Slot.from_json_obj(eng, s) for s in raw_slots)
        return cls(by_engine=grouped)


@dataclass(frozen=True)
class Program:
    """Ordered sequence of VLIW bundles with optional metadata."""

    bundles: tuple[Bundle, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "bundles", tuple(self.bundles))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def __len__(self) -> int:
        return len(self.bundles)

    def to_json_obj(self) -> list[dict[str, list[list[Any]]]]:
        return [bundle.to_json_obj() for bundle in self.bundles]

    @classmethod
    def from_json_obj(cls, raw: Any) -> Program:
        if not isinstance(raw, list):
            raise ValueError(f"Program must be a list of bundles, got {type(raw).__name__}")
        return cls(bundles=tuple(Bundle.from_json_obj(item) for item in raw))


@dataclass(frozen=True)
class SlotFootprint:
    """Scratchpad word indices read and written by a single slot."""

    reads: tuple[int, ...]
    writes: tuple[int, ...]


def slot_footprint(slot: Slot, config: MachineConfig) -> SlotFootprint:
    """Compute exact scratchpad word indices read and written by a validated slot."""
    spec = lookup_op(slot.engine, slot.op)
    if spec is None:
        raise ValueError(f"Unknown op ({slot.engine.value}, {slot.op})")
    if len(slot.args) != len(spec.operands):
        raise ValueError(f"Wrong arity for ({slot.engine.value}, {slot.op})")

    if slot.engine is Engine.LOAD and slot.op == "load_lane":
        vdst, vaddr, lane = slot.args
        return SlotFootprint(reads=(vaddr + lane,), writes=(vdst + lane,))

    reads: list[int] = []
    writes: list[int] = []
    for idx, (arg, kind) in enumerate(zip(slot.args, spec.operands, strict=True)):
        span: tuple[int, ...]
        if kind is OperandKind.SCALAR:
            span = (arg,)
        elif kind is OperandKind.VECTOR:
            span = tuple(range(arg, arg + config.vlen))
        else:
            continue

        if idx == 0 and spec.writes_first:
            writes.extend(span)
        else:
            reads.extend(span)

    return SlotFootprint(reads=tuple(reads), writes=tuple(writes))
