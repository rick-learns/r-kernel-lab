"""Configurable VLIW SIMD machine architecture parameters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType


class Engine(StrEnum):
    """Execution engines present in a VLIW bundle."""

    ALU = "alu"
    VALU = "valu"
    LOAD = "load"
    STORE = "store"
    FLOW = "flow"


DEFAULT_SLOT_LIMITS: dict[Engine, int] = {
    Engine.ALU: 8,
    Engine.VALU: 4,
    Engine.LOAD: 2,
    Engine.STORE: 2,
    Engine.FLOW: 1,
}

DEFAULT_LATENCIES: dict[Engine, int] = {
    Engine.ALU: 1,
    Engine.VALU: 1,
    Engine.LOAD: 1,
    Engine.STORE: 1,
    Engine.FLOW: 1,
}


@dataclass(frozen=True)
class MachineConfig:
    """Configuration for a VLIW SIMD machine model.

    Attributes:
        name: Human-readable architecture label.
        vlen: Number of scalar lanes per vector register.
        scratch_size: Total number of addressable words in scratchpad memory.
        word_bits: Bit width of each unsigned integer word.
        slot_limits: Maximum number of operations per engine in one bundle.
        latencies: Issue-to-commit latency in cycles per engine (>= 1).
        allow_same_bundle_read_old: Whether reading a word written in the same
            bundle observes its pre-bundle value (standard VLIW semantics).
        allow_unwritten_scratch_zero: Whether scratchpad initializes to zeros.
        max_cycles: Safety cycle cap for execution with control-flow jumps.
    """

    name: str = "generic-vliw"
    vlen: int = 8
    scratch_size: int = 1024
    word_bits: int = 32
    slot_limits: Mapping[Engine, int] = field(default_factory=lambda: dict(DEFAULT_SLOT_LIMITS))
    latencies: Mapping[Engine, int] = field(default_factory=lambda: dict(DEFAULT_LATENCIES))
    allow_same_bundle_read_old: bool = True
    allow_unwritten_scratch_zero: bool = True
    max_cycles: int = 100_000

    def __post_init__(self) -> None:
        if self.vlen <= 0:
            raise ValueError(f"vlen must be positive, got {self.vlen}")
        if self.scratch_size <= 0:
            raise ValueError(f"scratch_size must be positive, got {self.scratch_size}")
        if self.word_bits <= 0 or self.word_bits > 64:
            raise ValueError(f"word_bits must be in [1, 64], got {self.word_bits}")
        if self.max_cycles <= 0:
            raise ValueError(f"max_cycles must be positive, got {self.max_cycles}")

        normalized_limits: dict[Engine, int] = {}
        for eng in Engine:
            limit = self.slot_limits.get(eng, 0)
            if type(limit) is not int or limit < 0:
                raise ValueError(f"slot limit for {eng.value} must be a non-negative int")
            normalized_limits[eng] = limit

        normalized_latencies: dict[Engine, int] = {}
        for eng in Engine:
            lat = self.latencies.get(eng, 1)
            if type(lat) is not int or lat < 1:
                raise ValueError(f"latency for {eng.value} must be an int >= 1")
            normalized_latencies[eng] = lat

        object.__setattr__(self, "slot_limits", MappingProxyType(normalized_limits))
        object.__setattr__(self, "latencies", MappingProxyType(normalized_latencies))

    @property
    def word_mask(self) -> int:
        """Bitmask for wrapping unsigned words to word_bits."""
        return (1 << self.word_bits) - 1

    def limit(self, engine: Engine) -> int:
        """Return the per-bundle slot limit for an engine."""
        return self.slot_limits[engine]

    def latency(self, engine: Engine) -> int:
        """Return the issue-to-commit latency in cycles for an engine."""
        return self.latencies[engine]

    @property
    def ve_per_cycle(self) -> float:
        """Vector-equivalent compute throughput per cycle (VALU + ALU / vlen)."""
        return self.slot_limits[Engine.VALU] + self.slot_limits[Engine.ALU] / self.vlen


def default_config() -> MachineConfig:
    """Balanced generic 8-lane VLIW SIMD configuration."""
    return MachineConfig()


def compact_config() -> MachineConfig:
    """Narrow 4-lane configuration useful for fast unit tests and toy kernels."""
    return MachineConfig(
        name="compact-4lane",
        vlen=4,
        scratch_size=256,
        slot_limits={
            Engine.ALU: 4,
            Engine.VALU: 2,
            Engine.LOAD: 1,
            Engine.STORE: 1,
            Engine.FLOW: 1,
        },
    )


def pipelined_config() -> MachineConfig:
    """Configuration with multi-cycle load latency to exercise latency-aware stages."""
    return MachineConfig(
        name="pipelined-load2",
        vlen=8,
        scratch_size=1024,
        slot_limits={
            Engine.ALU: 8,
            Engine.VALU: 4,
            Engine.LOAD: 2,
            Engine.STORE: 2,
            Engine.FLOW: 1,
        },
        latencies={
            Engine.ALU: 1,
            Engine.VALU: 1,
            Engine.LOAD: 2,
            Engine.STORE: 1,
            Engine.FLOW: 1,
        },
    )
