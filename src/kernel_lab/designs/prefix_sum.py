"""Toy inclusive prefix-sum (scan) kernel design illustrating critical-path dominance."""

from __future__ import annotations

import random

from kernel_lab.graph import OpGraph
from kernel_lab.isa import Engine, MachineConfig, Slot
from kernel_lab.verify import CaseKind, TestCase


class PrefixSumWorkload:
    """Reference workload: ``mem[n + i] = sum_{j=0}^{i} mem[j] mod 2^word_bits``."""

    def __init__(self, length: int = 12, word_bits: int = 32) -> None:
        self.length = length
        self.word_bits = word_bits
        self.mask = (1 << word_bits) - 1
        self.name = f"prefix-sum-{length}"

    def _build(
        self,
        name: str,
        kind: CaseKind,
        xs: list[int],
        seed: int | None,
    ) -> TestCase:
        out: list[int] = []
        acc = 0
        for x in xs:
            acc = (acc + x) & self.mask
            out.append(acc)
        mem = tuple([*xs, *([0] * self.length)])
        return TestCase(
            name=name,
            kind=kind,
            memory=mem,
            output_offset=self.length,
            expected=tuple(out),
            seed=seed,
        )

    def make_random_case(self, seed: int, name: str) -> TestCase:
        rng = random.Random(seed)
        xs = [rng.randrange(0, 10_000) for _ in range(self.length)]
        return self._build(name, CaseKind.RANDOM, xs, seed)

    def make_edge_cases(self) -> list[TestCase]:
        n = self.length
        return [
            self._build("zeros", CaseKind.EDGE, [0] * n, None),
            self._build("ones", CaseKind.EDGE, [1] * n, None),
            self._build("wrap", CaseKind.EDGE, [self.mask, 1, *([2] * (n - 2))], None),
        ]


class PrefixSumDesign:
    """Scalar inclusive prefix-sum DAG (intentionally carry-chain / critical-path limited)."""

    def __init__(self, length: int = 12) -> None:
        if length < 2:
            raise ValueError(f"length must be >= 2, got {length}")
        self.length = length
        self.name = f"prefix-sum-{length}"

    def workload(self, config: MachineConfig) -> PrefixSumWorkload:
        return PrefixSumWorkload(length=self.length, word_bits=config.word_bits)

    def build_graph(self, config: MachineConfig) -> OpGraph:
        n = self.length
        slots: list[Slot] = []

        # Scratch layout:
        # [0..n): input addresses, [n..2n): output addresses,
        # [2n..3n): loaded inputs, [3n..4n): prefix outputs.
        in_addr = 0
        out_addr = n
        vals = 2 * n
        outs = 3 * n

        for i in range(n):
            slots.append(Slot(Engine.LOAD, "const", (in_addr + i, i)))
            slots.append(Slot(Engine.LOAD, "const", (out_addr + i, n + i)))
            slots.append(Slot(Engine.LOAD, "load", (vals + i, in_addr + i)))

        # out[0] = val[0] (via add_imm +0), then out[i] = out[i-1] + val[i].
        slots.append(Slot(Engine.FLOW, "add_imm", (outs, vals, 0)))
        slots.append(Slot(Engine.STORE, "store", (out_addr, outs)))
        for i in range(1, n):
            slots.append(Slot(Engine.ALU, "add", (outs + i, outs + i - 1, vals + i)))
            slots.append(Slot(Engine.STORE, "store", (out_addr + i, outs + i)))

        return OpGraph.from_slots(slots, config, allow_read_old=True, order_memory=False)
