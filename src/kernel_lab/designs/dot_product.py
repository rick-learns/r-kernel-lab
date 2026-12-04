"""Toy vector dot-product kernel design with horizontal lane reduction."""

from __future__ import annotations

import random

from kernel_lab.graph import OpGraph
from kernel_lab.isa import Engine, MachineConfig, Slot
from kernel_lab.verify import CaseKind, TestCase


class DotProductWorkload:
    """Reference workload: ``mem[2n] = sum_{i=0}^{n-1} mem[i] * mem[n+i] mod 2^word_bits``."""

    def __init__(self, length: int, word_bits: int = 32) -> None:
        self.length = length
        self.word_bits = word_bits
        self.mask = (1 << word_bits) - 1
        self.name = f"dot-product-{length}"

    def _build(
        self,
        name: str,
        kind: CaseKind,
        a: list[int],
        b: list[int],
        seed: int | None,
    ) -> TestCase:
        acc = 0
        for x, y in zip(a, b, strict=True):
            acc = (acc + x * y) & self.mask
        mem = tuple([*a, *b, 0])
        return TestCase(
            name=name,
            kind=kind,
            memory=mem,
            output_offset=2 * self.length,
            expected=(acc,),
            seed=seed,
        )

    def make_random_case(self, seed: int, name: str) -> TestCase:
        rng = random.Random(seed)
        a = [rng.randrange(0, 1024) for _ in range(self.length)]
        b = [rng.randrange(0, 1024) for _ in range(self.length)]
        return self._build(name, CaseKind.RANDOM, a, b, seed)

    def make_edge_cases(self) -> list[TestCase]:
        n = self.length
        return [
            self._build("zeros", CaseKind.EDGE, [0] * n, [0] * n, None),
            self._build("ones", CaseKind.EDGE, [1] * n, [1] * n, None),
            self._build("alternating", CaseKind.EDGE, [i + 1 for i in range(n)], [2] * n, None),
        ]


class DotProductDesign:
    """Vectorized multiply-accumulate dot product followed by a scalar reduction tree."""

    def __init__(self, num_vectors: int = 4) -> None:
        if num_vectors < 1:
            raise ValueError(f"num_vectors must be >= 1, got {num_vectors}")
        self.num_vectors = num_vectors
        self.name = f"dot-product-{num_vectors}v"

    def workload(self, config: MachineConfig) -> DotProductWorkload:
        return DotProductWorkload(length=self.num_vectors * config.vlen, word_bits=config.word_bits)

    def build_graph(self, config: MachineConfig) -> OpGraph:
        vlen = config.vlen
        n = self.num_vectors * vlen
        slots: list[Slot] = []

        # Scalar registers: r_out_addr (0), r_zero (1), plus 2 address regs per chunk.
        r_out_addr = 0
        r_zero = 1
        addr_base = 2
        slots.append(Slot(Engine.LOAD, "const", (r_out_addr, 2 * n)))
        slots.append(Slot(Engine.LOAD, "const", (r_zero, 0)))

        vec_base = ((addr_base + 2 * self.num_vectors + vlen - 1) // vlen) * vlen
        v_acc = vec_base
        slots.append(Slot(Engine.VALU, "vbroadcast", (v_acc, r_zero)))

        for k in range(self.num_vectors):
            off = k * vlen
            r_a = addr_base + 2 * k
            r_b = r_a + 1
            v_a = vec_base + (1 + 2 * k) * vlen
            v_b = v_a + vlen
            slots.append(Slot(Engine.LOAD, "const", (r_a, off)))
            slots.append(Slot(Engine.LOAD, "const", (r_b, n + off)))
            slots.append(Slot(Engine.LOAD, "vload", (v_a, r_a)))
            slots.append(Slot(Engine.LOAD, "vload", (v_b, r_b)))
            slots.append(Slot(Engine.VALU, "madd", (v_acc, v_a, v_b, v_acc)))

        # Balanced binary scalar reduction across the vlen lanes of v_acc.
        live_regs = [v_acc + lane for lane in range(vlen)]
        next_tmp = vec_base + (1 + 2 * self.num_vectors) * vlen
        while len(live_regs) > 1:
            reduced: list[int] = []
            for idx in range(0, len(live_regs), 2):
                if idx + 1 < len(live_regs):
                    dst = next_tmp
                    next_tmp += 1
                    slots.append(Slot(Engine.ALU, "add", (dst, live_regs[idx], live_regs[idx + 1])))
                    reduced.append(dst)
                else:
                    reduced.append(live_regs[idx])
            live_regs = reduced

        slots.append(Slot(Engine.STORE, "store", (r_out_addr, live_regs[0])))
        return OpGraph.from_slots(slots, config, allow_read_old=True, order_memory=False)
