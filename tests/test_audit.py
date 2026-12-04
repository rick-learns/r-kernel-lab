"""Unit tests for static and runtime hazard, read-old, and scratch audits."""

from __future__ import annotations

import pytest

from kernel_lab.audit import (
    AuditFailure,
    AuditPolicy,
    RuntimeAuditor,
    audit_execution,
    audit_static,
)
from kernel_lab.isa import (
    Bundle,
    Engine,
    MachineConfig,
    Program,
    Slot,
    ValidationError,
    default_config,
    pipelined_config,
    run_program,
)


def _bundle(*slots: Slot) -> Bundle:
    return Bundle.from_slots(slots)


def test_static_audit_clean_and_utilization() -> None:
    cfg = default_config()
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (0, 3)), Slot(Engine.LOAD, "const", (1, 4))),
            _bundle(Slot(Engine.ALU, "add", (2, 0, 1)), Slot(Engine.FLOW, "halt")),
        )
    )
    report = audit_static(prog, cfg, AuditPolicy(allow_unwritten_scratch=False))
    assert report.ok is True
    assert report.unwritten_reads == frozenset()
    assert report.unwritten_reads_exact is True
    assert report.same_bundle_read_old == ()
    assert report.jump_pcs == ()
    assert report.idle_slots[Engine.LOAD] == 2 * cfg.limit(Engine.LOAD) - 2
    assert report.ve_utilization > 0.0


def test_static_audit_unwritten_reads_under_pipelined_latency() -> None:
    cfg = pipelined_config()  # LOAD latency = 2
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (1, 10))),  # ready at pc=2
            _bundle(Slot(Engine.ALU, "add", (2, 1, 0))),  # reads s[1] early & unwritten s[0]
            _bundle(Slot(Engine.FLOW, "halt")),
        )
    )
    permissive = audit_static(prog, cfg)
    assert permissive.ok is True
    assert permissive.unwritten_reads == frozenset({0, 1})
    assert permissive.unwritten_reads_exact is True

    strict = audit_static(prog, cfg, AuditPolicy(allow_unwritten_scratch=False))
    assert strict.ok is False
    assert any("unwritten" in msg for msg in strict.issues)


def test_static_audit_marks_jump_unwritten_reads_inexact_and_enforces_jump_free() -> None:
    cfg = default_config()
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (0, 5))),
            _bundle(Slot(Engine.FLOW, "cond_jump", (0, 2))),
            _bundle(Slot(Engine.FLOW, "halt")),
        )
    )
    report = audit_static(prog, cfg, AuditPolicy(require_jump_free=True))
    assert report.ok is False
    assert report.unwritten_reads_exact is False
    assert report.jump_pcs == (1,)
    assert any("jumps" in msg for msg in report.issues)


def test_static_audit_detects_same_bundle_read_old() -> None:
    cfg = default_config()
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (0, 5))),
            _bundle(Slot(Engine.ALU, "add", (0, 0, 0))),
            _bundle(Slot(Engine.FLOW, "halt")),
        )
    )
    report = audit_static(prog, cfg, AuditPolicy(allow_read_old=False))
    assert report.ok is False
    assert report.same_bundle_read_old == ((1, frozenset({0})),)
    assert any("read-old" in msg for msg in report.issues)


def test_static_audit_propagates_double_write_validation_error() -> None:
    cfg = default_config()
    bad = Program(
        bundles=(
            _bundle(
                Slot(Engine.LOAD, "const", (0, 1)),
                Slot(Engine.LOAD, "const", (0, 2)),
            ),
        )
    )
    with pytest.raises(ValidationError, match="written twice"):
        audit_static(bad, cfg)


def test_runtime_audit_memory_double_write_fail_fast_and_report() -> None:
    cfg = default_config()  # store limit = 2
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (0, 1)), Slot(Engine.LOAD, "const", (1, 9))),
            _bundle(
                Slot(Engine.STORE, "store", (0, 1)),
                Slot(Engine.STORE, "store", (0, 1)),
            ),
        )
    )
    with pytest.raises(AuditFailure, match="mem-double-write"):
        audit_execution(prog, cfg, [0, 0], fail_fast=True)

    auditor = RuntimeAuditor(fail_fast=False)
    with pytest.raises(RuntimeError):
        run_program(cfg, prog, [0, 0], observer=auditor)
    report = auditor.report()
    assert report.ok is False
    assert report.bundles_observed == 2
    assert report.mem_double_writes == 1
    assert report.violations[0].addresses == (1,)


def test_runtime_audit_read_old_toggle() -> None:
    cfg = default_config()
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (0, 1)), Slot(Engine.LOAD, "const", (1, 42))),
            _bundle(
                Slot(Engine.ALU, "add", (1, 1, 0)),
                Slot(Engine.LOAD, "load", (2, 0)),
                Slot(Engine.STORE, "store", (0, 1)),
            ),
            _bundle(Slot(Engine.FLOW, "halt")),
        )
    )
    res, allowed_report = audit_execution(
        prog,
        cfg,
        [0, 99],
        policy=AuditPolicy(allow_read_old=True),
    )
    assert res.scratch[2] == 99
    assert res.memory[1] == 42
    assert allowed_report.ok is True
    assert allowed_report.bundles_observed == 3
    assert allowed_report.mem_read_old_events == 1
    assert allowed_report.scratch_read_old_events == 1

    _, strict_report = audit_execution(
        prog,
        cfg,
        [0, 99],
        policy=AuditPolicy(allow_read_old=False),
    )
    assert strict_report.ok is False
    kinds = {v.kind for v in strict_report.violations}
    assert kinds == {"mem-read-old", "scratch-read-old"}


def test_runtime_audit_write_only_region_violation() -> None:
    cfg = MachineConfig()
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (0, 2)), Slot(Engine.LOAD, "const", (1, 7))),
            _bundle(Slot(Engine.LOAD, "load", (3, 0))),  # read before write: permitted
            _bundle(Slot(Engine.STORE, "store", (0, 1))),  # activates sink word 2
            _bundle(Slot(Engine.LOAD, "load", (4, 0))),  # illegal read of written sink word
            _bundle(Slot(Engine.FLOW, "halt")),
        )
    )
    _, report = audit_execution(prog, cfg, [0, 0, 5], write_only_ranges=[range(2, 3)])
    assert report.ok is False
    assert report.write_only_reads == 1
    assert report.violations[0].kind == "write-only-read"
    assert report.violations[0].addresses == (2,)

    with pytest.raises(AuditFailure, match="write-only-read"):
        audit_execution(
            prog,
            cfg,
            [0, 0, 5],
            write_only_ranges=[range(2, 3)],
            fail_fast=True,
        )


def _jump_program_reading_unwritten_scratch() -> Program:
    # s[1] is read at pc=0 but only written at pc=1. The jump makes the static audit fall
    # back to "written anywhere", so only the runtime audit can catch it.
    return Program(
        bundles=(
            _bundle(Slot(Engine.ALU, "add", (2, 1, 1))),
            _bundle(Slot(Engine.LOAD, "const", (1, 5)), Slot(Engine.FLOW, "jump", (2,))),
            _bundle(Slot(Engine.FLOW, "halt")),
        )
    )


def test_runtime_audit_catches_unwritten_scratch_read_in_jump_program() -> None:
    cfg = default_config()
    prog = _jump_program_reading_unwritten_scratch()
    strict = AuditPolicy(allow_unwritten_scratch=False)

    static_report = audit_static(prog, cfg, strict)
    assert static_report.ok is True
    assert static_report.unwritten_reads_exact is False

    _, report = audit_execution(prog, cfg, [0], policy=strict)
    assert report.ok is False
    assert report.unwritten_scratch_reads == 1
    assert report.violations[0].kind == "unwritten-scratch-read"
    assert report.violations[0].addresses == (1,)

    _, permissive = audit_execution(prog, cfg, [0])
    assert permissive.ok is True
    assert permissive.unwritten_scratch_reads == 1


def test_runtime_audit_unwritten_scratch_respects_latency() -> None:
    cfg = pipelined_config()  # LOAD latency = 2
    strict = AuditPolicy(allow_unwritten_scratch=False)
    early = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (1, 10))),  # visible from cycle 2
            _bundle(Slot(Engine.ALU, "add", (2, 1, 1))),  # cycle 1: too early
            _bundle(Slot(Engine.FLOW, "halt")),
        )
    )
    _, report = audit_execution(early, cfg, [0], policy=strict)
    assert [v.kind for v in report.violations] == ["unwritten-scratch-read"]

    on_time = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (1, 10))),
            _bundle(),
            _bundle(Slot(Engine.ALU, "add", (2, 1, 1))),  # cycle 2: visible
            _bundle(Slot(Engine.FLOW, "halt")),
        )
    )
    _, report = audit_execution(on_time, cfg, [0], policy=strict)
    assert report.ok is True
