"""Configurable VLIW SIMD execution semantics and reference simulator."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from kernel_lab.isa.config import Engine, MachineConfig
from kernel_lab.isa.opcodes import Bundle, Program, Slot
from kernel_lab.isa.validate import ValidatedProgram, validate_program


class ExecutionError(RuntimeError):
    """Raised when a runtime invariant fails during program execution."""


@dataclass(frozen=True)
class StepEvent:
    """Snapshot of one bundle's scratch and memory activity before writes commit."""

    cycle: int
    pc: int
    bundle: Bundle
    scratch_reads: frozenset[int]
    scratch_writes: frozenset[int]
    mem_reads: tuple[int, ...]
    mem_writes: tuple[int, ...]
    scratch_ready: tuple[tuple[int, int], ...] = ()
    """``(address, commit_cycle)`` for every scratch write issued by this bundle."""


class StepObserver(Protocol):
    """Hook interface for runtime auditing or tracing without subclassing Machine."""

    def on_step(self, event: StepEvent) -> None: ...


@dataclass(frozen=True)
class ExecutionResult:
    """Final architectural state after running a program to completion."""

    cycles: int
    halted: bool
    memory: list[int]
    scratch: list[int]


def eval_binary_op(op: str, lhs: int, rhs: int, *, word_bits: int, mask: int) -> int:
    """Evaluate a scalar unsigned binary ALU operation."""
    if op == "add":
        return (lhs + rhs) & mask
    if op == "sub":
        return (lhs - rhs) & mask
    if op == "mul":
        return (lhs * rhs) & mask
    if op == "div":
        if rhs == 0:
            raise ExecutionError("division by zero")
        return (lhs // rhs) & mask
    if op == "cdiv":
        if rhs == 0:
            raise ExecutionError("ceiling division by zero")
        return ((lhs + rhs - 1) // rhs) & mask
    if op == "mod":
        if rhs == 0:
            raise ExecutionError("modulo by zero")
        return (lhs % rhs) & mask
    if op == "xor":
        return (lhs ^ rhs) & mask
    if op == "and":
        return (lhs & rhs) & mask
    if op == "or":
        return (lhs | rhs) & mask
    if op == "shl":
        if rhs >= word_bits:
            return 0
        return (lhs << rhs) & mask
    if op == "shr":
        if rhs >= word_bits:
            return 0
        return (lhs >> rhs) & mask
    if op == "lt":
        return 1 if lhs < rhs else 0
    if op == "eq":
        return 1 if lhs == rhs else 0
    raise ExecutionError(f"Unsupported binary op {op!r}")


class Machine:
    """Cycle-accurate simulator for a configurable VLIW SIMD architecture.

    Semantics:
    - All operands read in cycle ``t`` observe state committed strictly before ``t``.
    - Each engine write issued in cycle ``t`` with latency ``L`` becomes visible
      at the start of cycle ``t + L``.
    - If ``L == 1`` for all engines, writes commit at the end of cycle ``t`` and
      are visible in cycle ``t + 1`` with no extra drain cycles.
    - If multi-cycle writes remain in flight when the program halts or reaches
      the end of its bundles, remaining cycles drain until all writes commit.
    - Writes commit strictly by ``issue_cycle + latency``. If an older higher-latency
      write and a younger lower-latency write target the same word on different
      commit cycles, both succeed and the older write lands last; if they share
      the same commit cycle, ``ExecutionError`` is raised.
    """

    def __init__(
        self,
        validated: ValidatedProgram,
        memory: Sequence[int],
        *,
        observer: StepObserver | None = None,
    ) -> None:
        self.validated = validated
        self.config = validated.config
        self.program = validated.program
        self.observer = observer
        mask = self.config.word_mask
        self.memory: list[int] = [int(v) & mask for v in memory]
        self.scratch: list[int] = [0] * self.config.scratch_size
        self.pc: int = 0
        self.cycle: int = 0
        self.halted: bool = False
        self._pending_scratch: dict[int, list[tuple[int, int]]] = {}
        self._pending_mem: dict[int, list[tuple[int, int]]] = {}
        self._step_scratch_ready: list[tuple[int, int]] = []

    def _commit_due(self, target_cycle: int) -> None:
        s_writes = self._pending_scratch.pop(target_cycle, None)
        if s_writes:
            seen_s: set[int] = set()
            for addr, val in s_writes:
                if addr in seen_s:
                    raise ExecutionError(
                        f"cycle {target_cycle}: conflicting scratch commit at word {addr}"
                    )
                seen_s.add(addr)
                self.scratch[addr] = val

        m_writes = self._pending_mem.pop(target_cycle, None)
        if m_writes:
            seen_m: set[int] = set()
            for addr, val in m_writes:
                if addr in seen_m:
                    raise ExecutionError(
                        f"cycle {target_cycle}: conflicting memory commit at address {addr}"
                    )
                seen_m.add(addr)
                self.memory[addr] = val

    def _check_mem_range(self, addr: int, width: int, context: str) -> None:
        if addr < 0 or addr + width > len(self.memory):
            raise ExecutionError(
                f"cycle {self.cycle} ({context}): memory range [{addr}, {addr + width}) "
                f"out of [0, {len(self.memory)})"
            )

    def _schedule_scratch(self, ready_cycle: int, addr: int, value: int) -> None:
        self._step_scratch_ready.append((addr, ready_cycle))
        self._pending_scratch.setdefault(ready_cycle, []).append(
            (addr, value & self.config.word_mask)
        )

    def _schedule_mem(self, ready_cycle: int, addr: int, value: int) -> None:
        self._pending_mem.setdefault(ready_cycle, []).append((addr, value & self.config.word_mask))

    def _exec_alu(self, slot: Slot, s_reads: set[int], s_writes: set[int]) -> None:
        dst, lhs_a, rhs_a = slot.args
        s_reads.update((lhs_a, rhs_a))
        s_writes.add(dst)
        val = eval_binary_op(
            slot.op,
            self.scratch[lhs_a],
            self.scratch[rhs_a],
            word_bits=self.config.word_bits,
            mask=self.config.word_mask,
        )
        ready = self.cycle + self.config.latency(Engine.ALU)
        self._schedule_scratch(ready, dst, val)

    def _exec_valu(self, slot: Slot, s_reads: set[int], s_writes: set[int]) -> None:
        vlen = self.config.vlen
        mask = self.config.word_mask
        ready = self.cycle + self.config.latency(Engine.VALU)
        if slot.op == "vbroadcast":
            vdst, src = slot.args
            s_reads.add(src)
            val = self.scratch[src]
            for lane in range(vlen):
                s_writes.add(vdst + lane)
                self._schedule_scratch(ready, vdst + lane, val)
            return
        if slot.op == "madd":
            vdst, va, vb, vc = slot.args
            for lane in range(vlen):
                s_reads.update((va + lane, vb + lane, vc + lane))
                s_writes.add(vdst + lane)
                res = (
                    self.scratch[va + lane] * self.scratch[vb + lane] + self.scratch[vc + lane]
                ) & mask
                self._schedule_scratch(ready, vdst + lane, res)
            return
        vdst, vlhs, vrhs = slot.args
        for lane in range(vlen):
            s_reads.update((vlhs + lane, vrhs + lane))
            s_writes.add(vdst + lane)
            res = eval_binary_op(
                slot.op,
                self.scratch[vlhs + lane],
                self.scratch[vrhs + lane],
                word_bits=self.config.word_bits,
                mask=mask,
            )
            self._schedule_scratch(ready, vdst + lane, res)

    def _exec_load(
        self,
        slot: Slot,
        s_reads: set[int],
        s_writes: set[int],
        m_reads: list[int],
    ) -> None:
        ready = self.cycle + self.config.latency(Engine.LOAD)
        if slot.op == "const":
            dst, imm = slot.args
            s_writes.add(dst)
            self._schedule_scratch(ready, dst, imm)
            return
        if slot.op == "load":
            dst, addr_reg = slot.args
            s_reads.add(addr_reg)
            s_writes.add(dst)
            addr = self.scratch[addr_reg]
            self._check_mem_range(addr, 1, "load")
            m_reads.append(addr)
            self._schedule_scratch(ready, dst, self.memory[addr])
            return
        if slot.op == "vload":
            vdst, addr_reg = slot.args
            s_reads.add(addr_reg)
            addr = self.scratch[addr_reg]
            vlen = self.config.vlen
            self._check_mem_range(addr, vlen, "vload")
            for lane in range(vlen):
                m_reads.append(addr + lane)
                s_writes.add(vdst + lane)
                self._schedule_scratch(ready, vdst + lane, self.memory[addr + lane])
            return
        if slot.op == "load_lane":
            vdst, vaddr, lane = slot.args
            s_reads.add(vaddr + lane)
            s_writes.add(vdst + lane)
            addr = self.scratch[vaddr + lane]
            self._check_mem_range(addr, 1, "load_lane")
            m_reads.append(addr)
            self._schedule_scratch(ready, vdst + lane, self.memory[addr])
            return
        raise ExecutionError(f"Unsupported load op {slot.op!r}")

    def _exec_store(
        self,
        slot: Slot,
        s_reads: set[int],
        m_writes: list[int],
    ) -> None:
        ready = self.cycle + self.config.latency(Engine.STORE)
        if slot.op == "store":
            addr_reg, src = slot.args
            s_reads.update((addr_reg, src))
            addr = self.scratch[addr_reg]
            self._check_mem_range(addr, 1, "store")
            m_writes.append(addr)
            self._schedule_mem(ready, addr, self.scratch[src])
            return
        if slot.op == "vstore":
            addr_reg, vsrc = slot.args
            s_reads.add(addr_reg)
            addr = self.scratch[addr_reg]
            vlen = self.config.vlen
            self._check_mem_range(addr, vlen, "vstore")
            for lane in range(vlen):
                s_reads.add(vsrc + lane)
                m_writes.append(addr + lane)
                self._schedule_mem(ready, addr + lane, self.scratch[vsrc + lane])
            return
        raise ExecutionError(f"Unsupported store op {slot.op!r}")

    def _exec_flow(
        self,
        slot: Slot,
        s_reads: set[int],
        s_writes: set[int],
    ) -> tuple[int | None, bool]:
        """Execute a flow slot, returning (jump_target_or_None, did_halt)."""
        ready = self.cycle + self.config.latency(Engine.FLOW)
        op = slot.op
        if op == "nop":
            return None, False
        if op == "halt":
            return None, True
        if op == "select":
            dst, cond, when_true, when_false = slot.args
            s_reads.update((cond, when_true, when_false))
            s_writes.add(dst)
            chosen = (
                self.scratch[when_true] if self.scratch[cond] != 0 else self.scratch[when_false]
            )
            self._schedule_scratch(ready, dst, chosen)
            return None, False
        if op == "vselect":
            vdst, vcond, vtrue, vfalse = slot.args
            for lane in range(self.config.vlen):
                s_reads.update((vcond + lane, vtrue + lane, vfalse + lane))
                s_writes.add(vdst + lane)
                chosen = (
                    self.scratch[vtrue + lane]
                    if self.scratch[vcond + lane] != 0
                    else self.scratch[vfalse + lane]
                )
                self._schedule_scratch(ready, vdst + lane, chosen)
            return None, False
        if op == "add_imm":
            dst, src, imm = slot.args
            s_reads.add(src)
            s_writes.add(dst)
            self._schedule_scratch(ready, dst, self.scratch[src] + imm)
            return None, False
        if op == "jump":
            return slot.args[0], False
        if op == "cond_jump":
            cond, target = slot.args
            s_reads.add(cond)
            return (target if self.scratch[cond] != 0 else None), False
        if op == "cond_jump_rel":
            cond, offset = slot.args
            s_reads.add(cond)
            return (self.pc + 1 + offset if self.scratch[cond] != 0 else None), False
        if op == "jump_indirect":
            (addr_reg,) = slot.args
            s_reads.add(addr_reg)
            target = self.scratch[addr_reg]
            if not 0 <= target <= len(self.program.bundles):
                raise ExecutionError(
                    f"cycle {self.cycle}: indirect jump target {target} "
                    f"out of [0, {len(self.program.bundles)}]"
                )
            return target, False
        raise ExecutionError(f"Unsupported flow op {op!r}")

    def step(self) -> bool:
        """Execute one bundle at self.pc. Returns True if execution continues."""
        if self.halted or self.pc >= len(self.program.bundles):
            return False
        if self.cycle >= self.config.max_cycles:
            raise ExecutionError(f"cycle limit {self.config.max_cycles} exceeded")

        self._commit_due(self.cycle)
        bundle = self.program.bundles[self.pc]
        s_reads: set[int] = set()
        s_writes: set[int] = set()
        m_reads: list[int] = []
        m_writes: list[int] = []
        next_pc: int | None = None
        did_halt = False
        self._step_scratch_ready = []

        for slot in bundle.for_engine(Engine.ALU):
            self._exec_alu(slot, s_reads, s_writes)
        for slot in bundle.for_engine(Engine.VALU):
            self._exec_valu(slot, s_reads, s_writes)
        for slot in bundle.for_engine(Engine.LOAD):
            self._exec_load(slot, s_reads, s_writes, m_reads)
        for slot in bundle.for_engine(Engine.STORE):
            self._exec_store(slot, s_reads, m_writes)
        for slot in bundle.for_engine(Engine.FLOW):
            jump_target, slot_halt = self._exec_flow(slot, s_reads, s_writes)
            if jump_target is not None:
                if next_pc is not None:
                    raise ExecutionError(f"cycle {self.cycle}: multiple jumps taken in one bundle")
                next_pc = jump_target
            if slot_halt:
                did_halt = True

        if self.observer is not None:
            self.observer.on_step(
                StepEvent(
                    cycle=self.cycle,
                    pc=self.pc,
                    bundle=bundle,
                    scratch_reads=frozenset(s_reads),
                    scratch_writes=frozenset(s_writes),
                    mem_reads=tuple(m_reads),
                    mem_writes=tuple(m_writes),
                    scratch_ready=tuple(self._step_scratch_ready),
                )
            )

        self.cycle += 1
        self._commit_due(self.cycle)

        if did_halt:
            self.halted = True
            return False
        self.pc = next_pc if next_pc is not None else self.pc + 1
        return self.pc < len(self.program.bundles)

    def _drain_pending(self) -> None:
        """Advance cycle counter until all multi-cycle writes have committed."""
        while self._pending_scratch or self._pending_mem:
            if self.cycle >= self.config.max_cycles:
                raise ExecutionError(f"cycle limit {self.config.max_cycles} exceeded during drain")
            self.cycle += 1
            self._commit_due(self.cycle)

    def run(self) -> ExecutionResult:
        """Run until halt or end of program, draining any multi-cycle writes."""
        while self.step():
            pass
        self._drain_pending()
        return ExecutionResult(
            cycles=self.cycle,
            halted=self.halted,
            memory=list(self.memory),
            scratch=list(self.scratch),
        )


def run_validated(
    validated: ValidatedProgram,
    memory: Sequence[int],
    *,
    observer: StepObserver | None = None,
) -> ExecutionResult:
    """Execute a previously validated program without re-validating it."""
    return Machine(validated, memory, observer=observer).run()


def run_program(
    config: MachineConfig,
    program: Program,
    memory: Sequence[int],
    *,
    observer: StepObserver | None = None,
) -> ExecutionResult:
    """Validate and run a program to completion."""
    return run_validated(validate_program(program, config), memory, observer=observer)
