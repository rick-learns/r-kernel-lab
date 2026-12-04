"""Runtime memory and hazard auditor implemented via isa.StepObserver."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from kernel_lab.audit.static_audit import AuditPolicy
from kernel_lab.isa import ExecutionResult, MachineConfig, Program, StepEvent, run_program


class AuditFailure(RuntimeError):
    """Raised immediately in fail-fast mode when a runtime audit violation occurs."""


@dataclass(frozen=True)
class RuntimeViolation:
    """Single runtime invariant violation observed during execution."""

    cycle: int
    pc: int
    kind: str
    addresses: tuple[int, ...]
    detail: str


@dataclass(frozen=True)
class RuntimeAuditReport:
    """Summary of runtime hazard and memory-access audit checks."""

    bundles_observed: int
    mem_double_writes: int
    mem_read_old_events: int
    scratch_read_old_events: int
    write_only_reads: int
    violations: tuple[RuntimeViolation, ...]
    unwritten_scratch_reads: int = 0

    @property
    def ok(self) -> bool:
        return not self.violations


class RuntimeAuditor:
    """StepObserver checking memory double-writes, read-old, write-only regions, and scratch init.

    Write-only region tracking marks a word as written at its store issue cycle rather
    than its commit cycle; for store latency > 1 this is conservative and therefore sound.
    """

    def __init__(
        self,
        *,
        policy: AuditPolicy | None = None,
        write_only_ranges: Sequence[range] = (),
        fail_fast: bool = False,
    ) -> None:
        self.policy = policy or AuditPolicy()
        self.fail_fast = fail_fast
        self._write_only_words: set[int] = set()
        for r in write_only_ranges:
            self._write_only_words.update(r)
        self._written_write_only: set[int] = set()
        self._bundles_observed: int = 0
        self._mem_double_writes: int = 0
        self._mem_read_old_events: int = 0
        self._scratch_read_old_events: int = 0
        self._write_only_reads: int = 0
        self._unwritten_scratch_reads: int = 0
        # Earliest cycle at which each scratch word holds a committed program write.
        self._scratch_defined_at: dict[int, int] = {}
        self._violations: list[RuntimeViolation] = []

    def _record(self, violation: RuntimeViolation) -> None:
        self._violations.append(violation)
        if self.fail_fast:
            raise AuditFailure(
                f"cycle {violation.cycle} (pc={violation.pc}) [{violation.kind}]: "
                f"{violation.detail}"
            )

    def on_step(self, event: StepEvent) -> None:
        """Inspect one bundle's scratch and memory reads/writes before commit."""
        self._bundles_observed += 1

        # 1. Fatal: same-bundle memory double-write
        seen_writes: set[int] = set()
        dup_writes: set[int] = set()
        for addr in event.mem_writes:
            if addr in seen_writes:
                dup_writes.add(addr)
            seen_writes.add(addr)
        if dup_writes:
            self._mem_double_writes += 1
            addrs = tuple(sorted(dup_writes))
            self._record(
                RuntimeViolation(
                    cycle=event.cycle,
                    pc=event.pc,
                    kind="mem-double-write",
                    addresses=addrs,
                    detail=f"same-bundle duplicate memory writes to {addrs}",
                )
            )

        # 2. Fatal: reading a write-only/sink address after it has been written
        read_set = set(event.mem_reads)
        bad_wo_reads = read_set & self._written_write_only
        if bad_wo_reads:
            self._write_only_reads += 1
            addrs = tuple(sorted(bad_wo_reads))
            self._record(
                RuntimeViolation(
                    cycle=event.cycle,
                    pc=event.pc,
                    kind="write-only-read",
                    addresses=addrs,
                    detail=f"load observed previously written write-only address(es) {addrs}",
                )
            )
        if self._write_only_words:
            self._written_write_only.update(seen_writes & self._write_only_words)

        # 3. Same-bundle memory read-old
        mem_overlap = read_set & seen_writes
        if mem_overlap:
            self._mem_read_old_events += 1
            if not self.policy.allow_read_old:
                addrs = tuple(sorted(mem_overlap))
                self._record(
                    RuntimeViolation(
                        cycle=event.cycle,
                        pc=event.pc,
                        kind="mem-read-old",
                        addresses=addrs,
                        detail=f"same-bundle load/store overlap at {addrs}",
                    )
                )

        # 4. Same-bundle scratch read-old
        scratch_overlap = event.scratch_reads & event.scratch_writes
        if scratch_overlap:
            self._scratch_read_old_events += 1
            if not self.policy.allow_read_old:
                addrs = tuple(sorted(scratch_overlap))
                self._record(
                    RuntimeViolation(
                        cycle=event.cycle,
                        pc=event.pc,
                        kind="scratch-read-old",
                        addresses=addrs,
                        detail=f"same-bundle scratch read/write overlap at {addrs}",
                    )
                )

        # 5. Scratch read before any program write to that word has committed. Checked on
        # the executed path, so it is exact for jump programs where the static audit can
        # only approximate.
        undefined = frozenset(
            addr
            for addr in event.scratch_reads
            if self._scratch_defined_at.get(addr, event.cycle + 1) > event.cycle
        )
        if undefined:
            self._unwritten_scratch_reads += 1
            if not self.policy.allow_unwritten_scratch:
                addrs = tuple(sorted(undefined))
                self._record(
                    RuntimeViolation(
                        cycle=event.cycle,
                        pc=event.pc,
                        kind="unwritten-scratch-read",
                        addresses=addrs,
                        detail=f"read of scratch word(s) {addrs} before any committed write",
                    )
                )
        for addr, ready in event.scratch_ready:
            prev = self._scratch_defined_at.get(addr)
            if prev is None or ready < prev:
                self._scratch_defined_at[addr] = ready

    def report(self) -> RuntimeAuditReport:
        """Build an immutable report of all observed events and violations."""
        return RuntimeAuditReport(
            bundles_observed=self._bundles_observed,
            mem_double_writes=self._mem_double_writes,
            mem_read_old_events=self._mem_read_old_events,
            scratch_read_old_events=self._scratch_read_old_events,
            write_only_reads=self._write_only_reads,
            violations=tuple(self._violations),
            unwritten_scratch_reads=self._unwritten_scratch_reads,
        )


def audit_execution(
    program: Program,
    config: MachineConfig,
    memory: Sequence[int],
    *,
    policy: AuditPolicy | None = None,
    write_only_ranges: Sequence[range] = (),
    fail_fast: bool = False,
) -> tuple[ExecutionResult, RuntimeAuditReport]:
    """Run a program under RuntimeAuditor and return both execution and audit results."""
    auditor = RuntimeAuditor(
        policy=policy,
        write_only_ranges=write_only_ranges,
        fail_fast=fail_fast,
    )
    result = run_program(config, program, memory, observer=auditor)
    return result, auditor.report()
