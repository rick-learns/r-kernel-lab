"""Workload specification, deterministic case generation, and data-only forced case parsing."""

from __future__ import annotations

import os
import random
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, ClassVar, Protocol


class CaseKind(StrEnum):
    """Classification of a verification test case for scoring and reporting."""

    RANDOM = "random"
    EDGE = "edge"
    FORCED = "forced"


@dataclass(frozen=True)
class TestCase:
    """Single immutable input/output verification case (pure data, JSON-serializable)."""

    __test__: ClassVar[bool] = False

    name: str
    kind: CaseKind
    memory: tuple[int, ...]
    output_offset: int
    expected: tuple[int, ...]
    seed: int | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("TestCase.name must be non-empty")
        if self.output_offset < 0:
            raise ValueError(f"output_offset must be non-negative, got {self.output_offset}")
        if self.output_offset + len(self.expected) > len(self.memory):
            raise ValueError(
                f"expected output slice [{self.output_offset}, "
                f"{self.output_offset + len(self.expected)}) exceeds memory size {len(self.memory)}"
            )

    @property
    def output_length(self) -> int:
        return len(self.expected)

    def to_json_obj(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind.value,
            "memory": list(self.memory),
            "output_offset": self.output_offset,
            "expected": list(self.expected),
            "seed": self.seed,
        }

    @classmethod
    def from_json_obj(cls, raw: Any) -> TestCase:
        if not isinstance(raw, dict):
            raise ValueError("TestCase JSON must be a dict")
        name = raw.get("name")
        kind = raw.get("kind")
        memory = raw.get("memory")
        output_offset = raw.get("output_offset")
        expected = raw.get("expected")
        seed = raw.get("seed")
        if not isinstance(name, str) or not name:
            raise ValueError("TestCase.name must be a non-empty string")
        if not isinstance(kind, str):
            raise ValueError("TestCase.kind must be a string")
        if not isinstance(memory, list) or not all(type(x) is int for x in memory):
            raise ValueError("TestCase.memory must be a list of plain ints")
        if type(output_offset) is not int:
            raise ValueError("TestCase.output_offset must be a plain int")
        if not isinstance(expected, list) or not all(type(x) is int for x in expected):
            raise ValueError("TestCase.expected must be a list of plain ints")
        if seed is not None and type(seed) is not int:
            raise ValueError("TestCase.seed must be a plain int or None")
        return cls(
            name=name,
            kind=CaseKind(kind),
            memory=tuple(memory),
            output_offset=output_offset,
            expected=tuple(expected),
            seed=seed,
        )


class WorkloadSpec(Protocol):
    """Protocol implemented by generic workloads to produce random and edge verification cases."""

    @property
    def name(self) -> str: ...

    def make_random_case(self, seed: int, name: str) -> TestCase: ...

    def make_edge_cases(self) -> list[TestCase]: ...


def fresh_seed() -> int:
    """Draw a fresh non-negative 63-bit seed from OS entropy."""
    return int.from_bytes(os.urandom(8), "big") >> 1


def generate_suite(
    workload: WorkloadSpec,
    *,
    num_random: int = 16,
    base_seed: int | None = None,
    include_edges: bool = True,
    forced_cases: Sequence[TestCase] = (),
) -> list[TestCase]:
    """Build a verification suite without touching Python's global RNG state."""
    if num_random < 0:
        raise ValueError(f"num_random must be non-negative, got {num_random}")

    root_seed = fresh_seed() if base_seed is None else base_seed
    rng = random.Random(root_seed)

    cases: list[TestCase] = []
    for idx in range(num_random):
        child_seed = rng.getrandbits(63)
        case = workload.make_random_case(child_seed, f"random_{idx:04d}")
        if case.kind is not CaseKind.RANDOM:
            raise ValueError(f"make_random_case must return CaseKind.RANDOM, got {case.kind}")
        cases.append(case)

    if include_edges:
        for edge in workload.make_edge_cases():
            if edge.kind is not CaseKind.EDGE:
                raise ValueError(f"make_edge_cases must return CaseKind.EDGE, got {edge.kind}")
            cases.append(edge)

    for forced in forced_cases:
        if forced.kind is not CaseKind.FORCED:
            raise ValueError(f"forced_cases entries must have CaseKind.FORCED, got {forced.kind}")
        cases.append(forced)

    return cases


def parse_forced_cases(
    raw: Any,
    *,
    max_cases: int = 32,
    max_word: int = (1 << 32) - 1,
) -> list[TestCase]:
    """Validate and parse untrusted data-only forced cases from JSON."""
    if not isinstance(raw, list) or not 1 <= len(raw) <= max_cases:
        raise ValueError(f"forced cases must be a list of 1..{max_cases} entries")
    parsed: list[TestCase] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("each forced case must be a dict")
        case_obj = dict(item)
        case_obj["kind"] = CaseKind.FORCED.value
        case = TestCase.from_json_obj(case_obj)
        if len(case.name) > 80:
            raise ValueError(f"forced case name too long: {len(case.name)} > 80")
        for val in (*case.memory, *case.expected):
            if not 0 <= val <= max_word:
                raise ValueError(f"forced case word {val} out of [0, {max_word}]")
        parsed.append(case)
    return parsed
