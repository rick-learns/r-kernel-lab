"""Configurable VLIW SIMD machine model, opcodes, static validation, and execution semantics."""

from kernel_lab.isa.config import (
    DEFAULT_LATENCIES,
    DEFAULT_SLOT_LIMITS,
    Engine,
    MachineConfig,
    compact_config,
    default_config,
    pipelined_config,
)
from kernel_lab.isa.opcodes import (
    BINARY_ALU_OPS,
    OP_SPECS,
    Bundle,
    OperandKind,
    OpSpec,
    Program,
    Slot,
    SlotFootprint,
    lookup_op,
    slot_footprint,
)
from kernel_lab.isa.semantics import (
    ExecutionError,
    ExecutionResult,
    Machine,
    StepEvent,
    StepObserver,
    eval_binary_op,
    run_program,
)
from kernel_lab.isa.validate import ProgramFacts, ValidationError, validate_program

__all__ = [
    "BINARY_ALU_OPS",
    "DEFAULT_LATENCIES",
    "DEFAULT_SLOT_LIMITS",
    "OP_SPECS",
    "Bundle",
    "Engine",
    "ExecutionError",
    "ExecutionResult",
    "Machine",
    "MachineConfig",
    "OpSpec",
    "OperandKind",
    "Program",
    "ProgramFacts",
    "Slot",
    "SlotFootprint",
    "StepEvent",
    "StepObserver",
    "ValidationError",
    "compact_config",
    "default_config",
    "eval_binary_op",
    "lookup_op",
    "pipelined_config",
    "run_program",
    "slot_footprint",
    "validate_program",
]
