"""Toy vector-addition kernel design and reference workload."""

from __future__ import annotations

import random

from kernel_lab.graph import OpGraph
from kernel_lab.isa import Engine, MachineConfig, Slot
from kernel_lab.verify import CaseKind, TestCase


class VectorAddWorkload:
    """Reference workload: ``mem[2n..3n) = (mem[0..n) + mem[n..2n)) mod 2^word_bits``."""

    def __init__(self, length: int, word_bits: int = 32) -> None:
        self.length = length
        self.word_bits = word_bits
        self.mask = (1 << word_bits) - 1
        self.name = f"vec-add-{length}"

    def _build(
        self,
        name: str,
        kind: CaseKind,
        a: list[int],
        b: list[int],
        seed: int | None,
    ) -> TestCase:
        expected = tuple((x + y) & self.mask for x, y in zip(a, b, strict=True))
        mem = tuple([*a, *b, *([0] * self.length)])
        return TestCase(
            name=name,
            kind=kind,
            memory=mem,
            output_offset=2 * self.length,
            expected=expected,
            seed=seed,
        )

    def make_random_case(self, seed: int, name: str) -> TestCase:
        rng = random.Random(seed)
        a = [rng.randrange(0, self.mask + 1) for _ in range(self.length)]
        b = [rng.randrange(0, self.mask + 1) for _ in range(self.length)]
        return self._build(name, CaseKind.RANDOM, a, b, seed)

    def make_edge_cases(self) -> list[TestCase]:
        n = self.length
        return [
            self._build("all_zero", CaseKind.EDGE, [0] * n, [0] * n, None),
            self._build("max_wrap", CaseKind.EDGE, [self.mask] * n, [1] * n, None),
        ]


class VectorAddDesign:
    """Straight-line vectorized elementwise addition across ``num_vectors`` SIMD chunks."""

    def __init__(self, num_vectors: int = 4) -> None:
        if num_vectors < 1:
            raise ValueError(f"num_vectors must be >= 1, got {num_vectors}")
        self.num_vectors = num_vectors
        self.name = f"vector-add-{num_vectors}v"

    def workload(self, config: MachineConfig) -> VectorAddWorkload:
        return VectorAddWorkload(length=self.num_vectors * config.vlen, word_bits=config.word_bits)

    def build_graph(self, config: MachineConfig) -> OpGraph:
        vlen = config.vlen
        n = self.num_vectors * vlen
        slots: list[Slot] = []

        # Allocate distinct scratch regions per vector chunk for full ILP.
        # Scalar address registers: 3 per chunk starting at s[0].
        addr_base = 0
        vec_base = ((3 * self.num_vectors + vlen - 1) // vlen) * vlen

        for k in range(self.num_vectors):
            off = k * vlen
            r_a = addr_base + 3 * k
            r_b = r_a + 1
            r_out = r_a + 2
            v_a = vec_base + (3 * k) * vlen
            v_b = v_a + vlen
            v_out = v_b + vlen

            slots.append(Slot(Engine.LOAD, "const", (r_a, off)))
            slots.append(Slot(Engine.LOAD, "const", (r_b, n + off)))
            slots.append(Slot(Engine.LOAD, "const", (r_out, 2 * n + off)))
            slots.append(Slot(Engine.LOAD, "vload", (v_a, r_a)))
            slots.append(Slot(Engine.LOAD, "vload", (v_b, r_b)))
            slots.append(Slot(Engine.VALU, "add", (v_out, v_a, v_b)))
            slots.append(Slot(Engine.STORE, "vstore", (r_out, v_out)))

        return OpGraph.from_slots(slots, config, allow_read_old=True, order_memory=False)
