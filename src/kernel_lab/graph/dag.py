"""Immutable operation DAG representation and builder for VLIW kernels."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

from kernel_lab.isa import BINARY_ALU_OPS, Engine, MachineConfig, Slot, lookup_op, slot_footprint


class GraphError(ValueError):
    """Raised when an operation graph violates structural or acyclicity invariants."""


@dataclass(frozen=True)
class OpNode:
    """Single scheduled operation inside an OpGraph.

    Attributes:
        node_id: Dense integer identifier in ``0..len(graph)-1``.
        slot: Concrete ISA ``Slot`` executed by this node.
        strict_deps: Predecessors ``u`` that must commit before this node issues
            (``t[self] >= t[u] + latency(u.engine)``).
        weak_deps: Predecessors ``u`` that must issue no later than this node
            (``t[self] >= t[u]``, zero-cycle read-before / anti-dependency).
        flexible: Whether a ``VALU`` op may be scalarized onto ``vlen`` ``ALU`` slots
            when pricing vector-equivalent (VE) capacity.
        tag: Optional human-readable label for critical-path and bound reports.
    """

    node_id: int
    slot: Slot
    strict_deps: tuple[int, ...] = ()
    weak_deps: tuple[int, ...] = ()
    flexible: bool = False
    tag: str = ""

    @property
    def engine(self) -> Engine:
        return self.slot.engine

    @property
    def op(self) -> str:
        return self.slot.op


def op_completion_duration(slot: Slot, config: MachineConfig) -> int:
    """Cycles from issue until this slot's architectural effects finish (at least 1)."""
    fp = slot_footprint(slot, config)
    spec = lookup_op(slot.engine, slot.op)
    writes_state = bool(fp.writes) or (spec is not None and spec.writes_memory)
    return config.latency(slot.engine) if writes_state else 1


def is_elementwise_valu(slot: Slot) -> bool:
    """Return True if slot is an elementwise VALU binary op that can be scalarized onto ALU."""
    return slot.engine is Engine.VALU and slot.op in BINARY_ALU_OPS


class OpGraph:
    """Validated, immutable directed acyclic graph of ISA operations."""

    def __init__(self, nodes: Sequence[OpNode]) -> None:
        node_tuple = tuple(nodes)
        n = len(node_tuple)
        strict_children: list[list[int]] = [[] for _ in range(n)]
        weak_children: list[list[int]] = [[] for _ in range(n)]
        indegree = [0] * n

        for idx, node in enumerate(node_tuple):
            if node.node_id != idx:
                raise GraphError(f"node at index {idx} has mismatched node_id {node.node_id}")
            seen_strict: set[int] = set()
            for p in node.strict_deps:
                if not 0 <= p < n or p == idx:
                    raise GraphError(f"node {idx}: invalid strict_dep {p}")
                if p not in seen_strict:
                    seen_strict.add(p)
                    strict_children[p].append(idx)
                    indegree[idx] += 1
            seen_weak: set[int] = set()
            for p in node.weak_deps:
                if not 0 <= p < n or p == idx:
                    raise GraphError(f"node {idx}: invalid weak_dep {p}")
                if p not in seen_strict and p not in seen_weak:
                    seen_weak.add(p)
                    weak_children[p].append(idx)
                    indegree[idx] += 1

        # Kahn topological sort verifies acyclicity across all strict and weak edges.
        queue: deque[int] = deque(i for i in range(n) if indegree[i] == 0)
        topo: list[int] = []
        while queue:
            u = queue.popleft()
            topo.append(u)
            for v in strict_children[u]:
                indegree[v] -= 1
                if indegree[v] == 0:
                    queue.append(v)
            for v in weak_children[u]:
                indegree[v] -= 1
                if indegree[v] == 0:
                    queue.append(v)

        if len(topo) != n:
            raise GraphError("OpGraph contains a dependency cycle")

        self._nodes: tuple[OpNode, ...] = node_tuple
        self._strict_children: tuple[tuple[int, ...], ...] = tuple(
            tuple(ch) for ch in strict_children
        )
        self._weak_children: tuple[tuple[int, ...], ...] = tuple(tuple(ch) for ch in weak_children)
        self._topo_order: tuple[int, ...] = tuple(topo)

    @property
    def nodes(self) -> tuple[OpNode, ...]:
        return self._nodes

    @property
    def topo_order(self) -> tuple[int, ...]:
        return self._topo_order

    def __len__(self) -> int:
        return len(self._nodes)

    def __getitem__(self, node_id: int) -> OpNode:
        return self._nodes[node_id]

    def strict_children(self, node_id: int) -> tuple[int, ...]:
        return self._strict_children[node_id]

    def weak_children(self, node_id: int) -> tuple[int, ...]:
        return self._weak_children[node_id]

    def all_children(self, node_id: int) -> tuple[int, ...]:
        return self._strict_children[node_id] + self._weak_children[node_id]

    def all_parents(self, node_id: int) -> tuple[int, ...]:
        node = self._nodes[node_id]
        if not node.weak_deps:
            return node.strict_deps
        if not node.strict_deps:
            return node.weak_deps
        strict_set = set(node.strict_deps)
        return node.strict_deps + tuple(p for p in node.weak_deps if p not in strict_set)

    def engine_counts(self) -> dict[Engine, int]:
        counts: dict[Engine, int] = {eng: 0 for eng in Engine}
        for node in self._nodes:
            counts[node.engine] += 1
        return counts

    @classmethod
    def from_slots(
        cls,
        slots: Sequence[Slot],
        config: MachineConfig,
        *,
        allow_read_old: bool = True,
        order_memory: bool = True,
        tags: Sequence[str] | None = None,
    ) -> OpGraph:
        """Build a dependency DAG from an ordered sequence of straight-line ISA Slots.

        Dependencies derived from scratch footprints (and conservatively from memory ops):
        - RAW (write -> read): strict dependency.
        - WAR (read -> write): weak read-before dependency when ``allow_read_old=True``,
          else strict dependency.
        - WAW (write -> write): strict dependency so later writes never collide with or
          overtake earlier writes on the same scratch word.
        - Memory ordering (when ``order_memory=True``): conservative RAW/WAR/WAW chain
          between memory loads and stores since addresses are data-dependent.
        """
        if tags is not None and len(tags) != len(slots):
            raise ValueError(f"tags length {len(tags)} != slots length {len(slots)}")

        last_writer: dict[int, int] = {}
        readers_since_write: dict[int, list[int]] = {}
        last_mem_store: int | None = None
        mem_loads_since_store: list[int] = []

        builder = OpGraphBuilder()
        for idx, slot in enumerate(slots):
            fp = slot_footprint(slot, config)
            spec = lookup_op(slot.engine, slot.op)
            if spec is None:
                raise GraphError(f"slot {idx}: unknown op {slot.engine.value}.{slot.op}")
            if spec.is_jump:
                raise GraphError(f"slot {idx}: jump op {slot.op!r} is not supported in an OpGraph")

            strict_deps: set[int] = set()
            weak_deps: set[int] = set()

            # Scratch RAW
            for r in fp.reads:
                if r in last_writer:
                    strict_deps.add(last_writer[r])

            # Scratch WAW and WAR
            for w in fp.writes:
                if w in last_writer:
                    strict_deps.add(last_writer[w])
                for prev_r in readers_since_write.get(w, ()):
                    if allow_read_old:
                        weak_deps.add(prev_r)
                    else:
                        strict_deps.add(prev_r)

            # Conservative memory ordering
            if order_memory:
                if spec.reads_memory and last_mem_store is not None:
                    strict_deps.add(last_mem_store)
                if spec.writes_memory:
                    if last_mem_store is not None:
                        strict_deps.add(last_mem_store)
                    for prev_ld in mem_loads_since_store:
                        if allow_read_old:
                            weak_deps.add(prev_ld)
                        else:
                            strict_deps.add(prev_ld)

            weak_deps -= strict_deps
            node_id = builder.add(
                slot,
                strict_deps=sorted(strict_deps),
                weak_deps=sorted(weak_deps),
                flexible=is_elementwise_valu(slot),
                tag=tags[idx] if tags is not None else "",
            )

            for r in fp.reads:
                readers_since_write.setdefault(r, []).append(node_id)
            for w in fp.writes:
                last_writer[w] = node_id
                readers_since_write[w] = []
            if order_memory:
                if spec.reads_memory:
                    mem_loads_since_store.append(node_id)
                if spec.writes_memory:
                    last_mem_store = node_id
                    mem_loads_since_store = []

        return builder.build()


class OpGraphBuilder:
    """Incremental builder for constructing a validated immutable OpGraph."""

    def __init__(self) -> None:
        self._nodes: list[OpNode] = []

    def add(
        self,
        slot: Slot,
        *,
        strict_deps: Sequence[int] = (),
        weak_deps: Sequence[int] = (),
        flexible: bool = False,
        tag: str = "",
    ) -> int:
        node_id = len(self._nodes)
        s_deps = tuple(dict.fromkeys(strict_deps))
        s_set = set(s_deps)
        w_deps = tuple(dict.fromkeys(p for p in weak_deps if p not in s_set))
        self._nodes.append(
            OpNode(
                node_id=node_id,
                slot=slot,
                strict_deps=s_deps,
                weak_deps=w_deps,
                flexible=flexible,
                tag=tag,
            )
        )
        return node_id

    def build(self) -> OpGraph:
        return OpGraph(self._nodes)
