"""Toy binary search tree (BST) descent kernel exercising gathers and branchless compares.

Each vector lane carries an independent search key and descends a small complete binary
search tree stored in level-order (heap) layout, summing the visited node values:
at every level (root included), each lane gathers ``tree[idx]`` via ``load_lane``,
adds ``node_val`` to its running sum, compares ``key < node_val`` with ``VALU.lt``,
and selects child ``2*idx + 1`` or ``2*idx + 2`` using plain vector adds and ``vselect``.
"""

from __future__ import annotations

import random

from kernel_lab.graph import OpGraph
from kernel_lab.isa import Engine, MachineConfig, Slot
from kernel_lab.verify import CaseKind, TestCase


def _sorted_to_heap_bst(sorted_vals: list[int]) -> list[int]:
    """Place ``2^d - 1`` sorted values into a level-order complete BST array."""
    n = len(sorted_vals)
    heap = [0] * n

    def fill(idx: int, lo: int, hi: int) -> None:
        if idx >= n or lo > hi:
            return
        mid = (lo + hi) // 2
        heap[idx] = sorted_vals[mid]
        fill(2 * idx + 1, lo, mid - 1)
        fill(2 * idx + 2, mid + 1, hi)

    fill(0, 0, n - 1)
    return heap


class BstDescentWorkload:
    """Reference workload: ``width`` keys descend a depth-``depth`` heap-layout BST."""

    def __init__(self, width: int, depth: int = 3, word_bits: int = 32) -> None:
        if depth < 2:
            raise ValueError(f"depth must be >= 2, got {depth}")
        self.width = width
        self.depth = depth
        self.num_nodes = (1 << depth) - 1
        self.word_bits = word_bits
        self.mask = (1 << word_bits) - 1
        self.name = f"bst-descent-d{depth}-w{width}"

    def _build(
        self,
        name: str,
        kind: CaseKind,
        keys: list[int],
        tree: list[int],
        seed: int | None,
    ) -> TestCase:
        assert len(keys) == self.width
        assert len(tree) == self.num_nodes
        out: list[int] = []
        for raw_key in keys:
            key = raw_key & self.mask
            idx = 0
            acc = 0
            for level in range(self.depth):
                node_val = tree[idx] & self.mask
                acc = (acc + node_val) & self.mask
                if level + 1 < self.depth:
                    idx = (2 * idx + 1) if key < node_val else (2 * idx + 2)
            out.append(acc)
        # Memory layout: keys[0..width), tree[width..width+num_nodes), out[width+num_nodes..)
        mem = tuple([*keys, *tree, *([0] * self.width)])
        return TestCase(
            name=name,
            kind=kind,
            memory=mem,
            output_offset=self.width + self.num_nodes,
            expected=tuple(out),
            seed=seed,
        )

    def make_random_case(self, seed: int, name: str) -> TestCase:
        rng = random.Random(seed)
        sorted_vals = sorted(rng.sample(range(10, 10_000), self.num_nodes))
        tree = _sorted_to_heap_bst(sorted_vals)
        keys = [rng.randrange(0, 10_010) for _ in range(self.width)]
        return self._build(name, CaseKind.RANDOM, keys, tree, seed)

    def make_edge_cases(self) -> list[TestCase]:
        w = self.width
        sorted_vals = [(i + 1) * 100 for i in range(self.num_nodes)]
        tree = _sorted_to_heap_bst(sorted_vals)
        return [
            self._build("all_left", CaseKind.EDGE, [0] * w, tree, None),
            self._build("all_right", CaseKind.EDGE, [100_000] * w, tree, None),
            self._build("exact_root", CaseKind.EDGE, [tree[0]] * w, tree, None),
        ]


class BstDescentDesign:
    """Vectorized BST descent gathering every level (including root) via ``load_lane``."""

    def __init__(self, depth: int = 3) -> None:
        if depth < 2:
            raise ValueError(f"depth must be >= 2, got {depth}")
        self.depth = depth
        self.num_nodes = (1 << depth) - 1
        self.name = f"bst-descent-d{depth}"

    def workload(self, config: MachineConfig) -> BstDescentWorkload:
        return BstDescentWorkload(
            width=config.vlen,
            depth=self.depth,
            word_bits=config.word_bits,
        )

    def build_graph(self, config: MachineConfig) -> OpGraph:
        vlen = config.vlen
        slots: list[Slot] = []

        # Scalar constants and memory offsets:
        r_keys_addr = 0
        r_tree_addr = 1
        r_out_addr = 2
        r_zero = 3
        r_one = 4
        r_two = 5

        slots.append(Slot(Engine.LOAD, "const", (r_keys_addr, 0)))
        slots.append(Slot(Engine.LOAD, "const", (r_tree_addr, vlen)))
        slots.append(Slot(Engine.LOAD, "const", (r_out_addr, vlen + self.num_nodes)))
        slots.append(Slot(Engine.LOAD, "const", (r_zero, 0)))
        slots.append(Slot(Engine.LOAD, "const", (r_one, 1)))
        slots.append(Slot(Engine.LOAD, "const", (r_two, 2)))

        # Vector registers aligned to vlen:
        base = ((6 + vlen - 1) // vlen) * vlen
        v_tree_base = base
        v_one = base + vlen
        v_two = base + 2 * vlen
        v_key = base + 3 * vlen
        v_idx = base + 4 * vlen
        v_acc = base + 5 * vlen
        v_addr = base + 6 * vlen
        v_node = base + 7 * vlen
        v_lt = base + 8 * vlen
        v_two_idx = base + 9 * vlen
        v_left = base + 10 * vlen
        v_right = base + 11 * vlen

        slots.append(Slot(Engine.VALU, "vbroadcast", (v_tree_base, r_tree_addr)))
        slots.append(Slot(Engine.VALU, "vbroadcast", (v_one, r_one)))
        slots.append(Slot(Engine.VALU, "vbroadcast", (v_two, r_two)))
        slots.append(Slot(Engine.VALU, "vbroadcast", (v_idx, r_zero)))
        slots.append(Slot(Engine.VALU, "vbroadcast", (v_acc, r_zero)))
        slots.append(Slot(Engine.LOAD, "vload", (v_key, r_keys_addr)))

        # Descend every level uniformly (including level 0 root) via load_lane gathers.
        for level in range(self.depth):
            slots.append(Slot(Engine.VALU, "add", (v_addr, v_tree_base, v_idx)))
            for lane in range(vlen):
                slots.append(Slot(Engine.LOAD, "load_lane", (v_node, v_addr, lane)))
            slots.append(Slot(Engine.VALU, "add", (v_acc, v_acc, v_node)))
            if level + 1 < self.depth:
                slots.append(Slot(Engine.VALU, "lt", (v_lt, v_key, v_node)))
                slots.append(Slot(Engine.VALU, "add", (v_two_idx, v_idx, v_idx)))
                slots.append(Slot(Engine.VALU, "add", (v_left, v_two_idx, v_one)))
                slots.append(Slot(Engine.VALU, "add", (v_right, v_two_idx, v_two)))
                slots.append(Slot(Engine.FLOW, "vselect", (v_idx, v_lt, v_left, v_right)))

        slots.append(Slot(Engine.STORE, "vstore", (r_out_addr, v_acc)))
        return OpGraph.from_slots(slots, config, allow_read_old=True)
