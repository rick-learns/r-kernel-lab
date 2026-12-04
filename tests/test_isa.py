"""Unit tests for the configurable VLIW SIMD ISA, validator, and simulator."""

from __future__ import annotations

import pytest

from kernel_lab.isa import (
    Bundle,
    Engine,
    ExecutionError,
    MachineConfig,
    Program,
    Slot,
    StepEvent,
    ValidationError,
    compact_config,
    default_config,
    eval_binary_op,
    pipelined_config,
    run_program,
    slot_footprint,
    validate_program,
)


def _bundle(*slots: Slot) -> Bundle:
    return Bundle.from_slots(slots)


def test_machine_config_validation_and_immutability() -> None:
    cfg = default_config()
    assert cfg.vlen == 8
    assert cfg.word_mask == (1 << 32) - 1
    assert cfg.ve_per_cycle == pytest.approx(5.0)
    with pytest.raises(TypeError):
        cfg.slot_limits[Engine.ALU] = 99  # type: ignore[index]

    with pytest.raises(ValueError, match="vlen"):
        MachineConfig(vlen=0)
    with pytest.raises(ValueError, match="scratch_size"):
        MachineConfig(scratch_size=-1)
    with pytest.raises(ValueError, match="word_bits"):
        MachineConfig(word_bits=128)
    with pytest.raises(ValueError, match="slot limit"):
        MachineConfig(slot_limits={Engine.ALU: -1})
    with pytest.raises(ValueError, match="latency"):
        MachineConfig(latencies={Engine.LOAD: 0})


def test_program_json_roundtrip_and_malformed_rejection() -> None:
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (0, 42)), Slot(Engine.FLOW, "nop")),
            _bundle(Slot(Engine.FLOW, "halt")),
        )
    )
    raw = prog.to_json_obj()
    restored = Program.from_json_obj(raw)
    assert restored.bundles == prog.bundles

    with pytest.raises(ValueError, match="plain ints"):
        Program.from_json_obj([{"load": [["const", 0, True]]}])
    with pytest.raises(ValueError, match="Unknown engine"):
        Program.from_json_obj([{"unknown": [["nop"]]}])


def test_slot_footprint_covers_scalar_vector_and_lane_ops() -> None:
    cfg = compact_config()  # vlen=4
    assert slot_footprint(Slot(Engine.ALU, "add", (2, 0, 1)), cfg) == (
        slot_footprint(Slot(Engine.ALU, "sub", (2, 0, 1)), cfg)
    )
    fp_v = slot_footprint(Slot(Engine.VALU, "madd", (16, 4, 8, 12)), cfg)
    assert fp_v.writes == (16, 17, 18, 19)
    assert fp_v.reads == (4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)

    fp_lane = slot_footprint(Slot(Engine.LOAD, "load_lane", (20, 8, 3)), cfg)
    assert fp_lane.writes == (23,)
    assert fp_lane.reads == (11,)

    fp_store = slot_footprint(Slot(Engine.STORE, "vstore", (1, 8)), cfg)
    assert fp_store.writes == ()
    assert fp_store.reads == (1, 8, 9, 10, 11)


def test_validator_rejects_limit_bounds_double_write_and_bad_jumps() -> None:
    cfg = compact_config()  # vlen=4, scratch=256, alu=4, valu=2, load=1, store=1, flow=1

    # Slot limit exceeded (2 loads > limit 1)
    too_many_loads = Program(
        bundles=(_bundle(Slot(Engine.LOAD, "const", (0, 1)), Slot(Engine.LOAD, "const", (1, 2))),)
    )
    with pytest.raises(ValidationError, match="exceeds limit"):
        validate_program(too_many_loads, cfg)

    # Same-bundle double write (vector overlaps scalar)
    double_write = Program(
        bundles=(
            _bundle(
                Slot(Engine.VALU, "vbroadcast", (4, 0)),
                Slot(Engine.ALU, "add", (6, 0, 1)),
            ),
        )
    )
    with pytest.raises(ValidationError, match="written twice"):
        validate_program(double_write, cfg)

    # Out-of-bounds vector scratch range
    oob_vec = Program(bundles=(_bundle(Slot(Engine.VALU, "vbroadcast", (254, 0))),))
    with pytest.raises(ValidationError, match="out of"):
        validate_program(oob_vec, cfg)

    # Bad load_lane index and negative base
    bad_lane = Program(bundles=(_bundle(Slot(Engine.LOAD, "load_lane", (0, 4, 4))),))
    with pytest.raises(ValidationError, match="lane 4"):
        validate_program(bad_lane, cfg)
    neg_base = Program(bundles=(_bundle(Slot(Engine.LOAD, "load_lane", (-1, 4, 1))),))
    with pytest.raises(ValidationError, match="non-negative"):
        validate_program(neg_base, cfg)

    # Bad absolute and relative jump targets
    bad_jump = Program(bundles=(_bundle(Slot(Engine.FLOW, "jump", (5,))),))
    with pytest.raises(ValidationError, match="jump target"):
        validate_program(bad_jump, cfg)
    bad_rel = Program(bundles=(_bundle(Slot(Engine.FLOW, "cond_jump_rel", (0, -3))),))
    with pytest.raises(ValidationError, match="relative target"):
        validate_program(bad_rel, cfg)

    # Bool rejected as operand
    bool_op = Program(bundles=(_bundle(Slot(Engine.LOAD, "const", (0, True))),))
    with pytest.raises(ValidationError, match="plain ints"):
        validate_program(bool_op, cfg)


def test_validator_program_facts_static_cycles_and_floors() -> None:
    cfg = compact_config()
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (0, 5))),
            _bundle(Slot(Engine.ALU, "add", (1, 0, 0)), Slot(Engine.FLOW, "halt")),
            _bundle(Slot(Engine.ALU, "add", (2, 1, 0))),  # unreachable after halt
        )
    )
    facts = validate_program(prog, cfg)
    assert facts.bundle_count == 3
    assert facts.jump_free is True
    assert facts.static_cycles == 2
    assert facts.slot_counts[Engine.ALU] == 2
    assert facts.engine_floors[Engine.ALU] == 1
    assert facts.peak_scratch == 3


def test_binary_alu_semantics_and_errors() -> None:
    mask8 = 0xFF
    assert eval_binary_op("add", 250, 10, word_bits=8, mask=mask8) == 4
    assert eval_binary_op("sub", 2, 5, word_bits=8, mask=mask8) == 253
    assert eval_binary_op("cdiv", 7, 3, word_bits=8, mask=mask8) == 3
    assert eval_binary_op("div", 7, 3, word_bits=8, mask=mask8) == 2
    assert eval_binary_op("mod", 7, 3, word_bits=8, mask=mask8) == 1
    assert eval_binary_op("shl", 1, 8, word_bits=8, mask=mask8) == 0
    assert eval_binary_op("shr", 0xF0, 4, word_bits=8, mask=mask8) == 0x0F
    assert eval_binary_op("lt", 3, 5, word_bits=8, mask=mask8) == 1
    assert eval_binary_op("eq", 5, 5, word_bits=8, mask=mask8) == 1

    for op in ("div", "cdiv", "mod"):
        with pytest.raises(ExecutionError, match="zero"):
            eval_binary_op(op, 5, 0, word_bits=8, mask=mask8)


def test_vliw_read_old_semantics_scratch_and_memory() -> None:
    cfg = default_config()
    # Initialize s[0]=10, s[1]=20, s[2]=0 (mem addr 0 holds 99)
    # In one bundle: swap s[0] and s[1] via add with zero s[3], AND load mem[0] while storing 10
    prog = Program(
        bundles=(
            _bundle(
                Slot(Engine.LOAD, "const", (0, 10)),
                Slot(Engine.LOAD, "const", (1, 20)),
            ),
            _bundle(
                Slot(Engine.ALU, "add", (0, 1, 3)),  # s[0] <- old s[1] (20)
                Slot(Engine.ALU, "add", (1, 0, 3)),  # s[1] <- old s[0] (10)
                Slot(Engine.LOAD, "load", (4, 2)),  # s[4] <- old mem[0] (99)
                Slot(Engine.STORE, "store", (2, 0)),  # mem[0] <- old s[0] (10)
            ),
            _bundle(Slot(Engine.FLOW, "halt")),
        )
    )
    res = run_program(cfg, prog, [99, 0])
    assert res.cycles == 3
    assert res.halted is True
    assert res.scratch[0] == 20
    assert res.scratch[1] == 10
    assert res.scratch[4] == 99
    assert res.memory[0] == 10


def test_pipelined_load_latency_and_drain() -> None:
    cfg = pipelined_config()  # LOAD latency = 2
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "load", (1, 0))),  # issued c=0, ready c=2
            _bundle(Slot(Engine.ALU, "add", (2, 1, 0))),  # c=1: sees OLD s[1] == 0
            _bundle(Slot(Engine.ALU, "add", (3, 1, 0))),  # c=2: sees LOADED s[1] == 77
            _bundle(Slot(Engine.LOAD, "const", (4, 55))),  # issued c=3, ready c=5 (drains)
        )
    )
    facts = validate_program(prog, cfg)
    res = run_program(cfg, prog, [77])
    assert res.scratch[1] == 77
    assert res.scratch[2] == 0
    assert res.scratch[3] == 77
    assert res.scratch[4] == 55
    assert facts.issue_cycles == 4
    assert facts.drain_cycles == 1
    assert facts.static_cycles == res.cycles == 5


def test_bundle_and_program_immutability() -> None:
    bundle = _bundle(Slot(Engine.FLOW, "nop"))
    prog = Program(bundles=(bundle,), metadata={"author": "test"})
    with pytest.raises(TypeError):
        bundle.by_engine[Engine.ALU] = ()  # type: ignore[index]
    with pytest.raises(TypeError):
        prog.metadata["author"] = "other"  # type: ignore[index]


def test_out_of_order_commits_older_higher_latency_lands_last() -> None:
    cfg = MachineConfig(
        latencies={Engine.LOAD: 3, Engine.ALU: 1, Engine.VALU: 1, Engine.STORE: 1, Engine.FLOW: 1}
    )
    # Cycle 0: LOAD writes s[5]=100 (commits at cycle 3)
    # Cycle 1: ALU writes s[5]=0 (commits at cycle 2)
    # Cycle 2: s[5] is 0; Cycle 3: LOAD commits s[5]=100 last!
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (5, 100))),
            _bundle(Slot(Engine.ALU, "add", (5, 0, 0))),
            _bundle(Slot(Engine.ALU, "add", (6, 5, 0))),  # reads s[5] at c=2 -> 0
            _bundle(Slot(Engine.ALU, "add", (7, 5, 0))),  # reads s[5] at c=3 -> 100
        )
    )
    res = run_program(cfg, prog, [])
    assert res.scratch[6] == 0
    assert res.scratch[7] == 100
    assert res.scratch[5] == 100


def test_control_flow_loop_and_observer() -> None:
    cfg = compact_config()
    # Sum mem[0..4) into s[2] using a loop with cond_jump_rel
    # s[0] = idx (0), s[1] = limit (4), s[2] = acc (0), s[3] = val, s[4] = cond
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (1, 4))),  # pc=0
            _bundle(
                Slot(Engine.LOAD, "load", (3, 0)),  # pc=1: s[3] = mem[idx]
                Slot(Engine.FLOW, "add_imm", (0, 0, 1)),  # idx += 1
            ),
            _bundle(
                Slot(Engine.ALU, "add", (2, 2, 3)),  # pc=2: acc += s[3]
                Slot(Engine.ALU, "lt", (4, 0, 1)),  # cond = (idx < 4)
            ),
            _bundle(Slot(Engine.FLOW, "cond_jump_rel", (4, -3))),  # pc=3: loop back to pc=1
            _bundle(Slot(Engine.FLOW, "halt")),  # pc=4
        )
    )
    events: list[StepEvent] = []

    class Recorder:
        def on_step(self, event: StepEvent) -> None:
            events.append(event)

    facts = validate_program(prog, cfg)
    assert facts.jump_free is False
    assert facts.static_cycles is None

    res = run_program(cfg, prog, [3, 5, 7, 11], observer=Recorder())
    assert res.halted is True
    assert res.scratch[2] == 26
    assert res.cycles == 1 + 4 * 3 + 1
    assert len(events) == res.cycles
    assert [e.mem_reads for e in events if e.mem_reads] == [(0,), (1,), (2,), (3,)]


def test_vector_add_and_madd_end_to_end() -> None:
    cfg = compact_config()  # vlen=4
    # Memory layout: [0..4)=a, [4..8)=b, [8..12)=c, [12..16)=out (a*b + c)
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (0, 0))),  # addr_a = 0
            _bundle(Slot(Engine.LOAD, "const", (1, 4))),  # addr_b = 4
            _bundle(Slot(Engine.LOAD, "const", (2, 8))),  # addr_c = 8
            _bundle(Slot(Engine.LOAD, "const", (3, 12))),  # addr_out = 12
            _bundle(Slot(Engine.LOAD, "vload", (16, 0))),  # v[16..20) = a
            _bundle(Slot(Engine.LOAD, "vload", (20, 1))),  # v[20..24) = b
            _bundle(Slot(Engine.LOAD, "vload", (24, 2))),  # v[24..28) = c
            _bundle(Slot(Engine.VALU, "madd", (28, 16, 20, 24))),  # v[28..32) = a*b + c
            _bundle(Slot(Engine.STORE, "vstore", (3, 28)), Slot(Engine.FLOW, "halt")),
        )
    )
    mem = [1, 2, 3, 4, 10, 20, 30, 40, 5, 6, 7, 8, 0, 0, 0, 0]
    res = run_program(cfg, prog, mem)
    assert res.memory[12:16] == [15, 46, 97, 168]


def test_runtime_errors_oob_memory_and_cycle_cap() -> None:
    cfg = MachineConfig(max_cycles=10)
    infinite = Program(bundles=(_bundle(Slot(Engine.FLOW, "jump", (0,))),))
    with pytest.raises(ExecutionError, match="cycle limit"):
        run_program(cfg, infinite, [])

    oob_load = Program(bundles=(_bundle(Slot(Engine.LOAD, "load", (1, 0))),))
    with pytest.raises(ExecutionError, match="memory range"):
        run_program(cfg, oob_load, [])

    oob_indirect = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (0, 99))),
            _bundle(Slot(Engine.FLOW, "jump_indirect", (0,))),
        )
    )
    with pytest.raises(ExecutionError, match="indirect jump target"):
        run_program(cfg, oob_indirect, [])


def test_select_vselect_vbroadcast_load_lane_and_jump_indirect() -> None:
    cfg = compact_config()  # vlen=4
    # Memory holds [100, 101, 102, 103, 104]
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (0, 1))),  # s[0] = 1 (true cond)
            _bundle(Slot(Engine.LOAD, "const", (1, 10))),
            _bundle(Slot(Engine.LOAD, "const", (2, 20))),
            _bundle(Slot(Engine.LOAD, "const", (3, 4))),  # mem index 4
            _bundle(
                Slot(Engine.FLOW, "select", (4, 0, 1, 2)),  # s[4] = 10
                Slot(Engine.VALU, "vbroadcast", (8, 1)),  # v[8..12) = [10,10,10,10]
                Slot(Engine.VALU, "vbroadcast", (12, 2)),  # v[12..16) = [20,20,20,20]
            ),
            _bundle(
                Slot(Engine.ALU, "add", (16, 0, 5)),  # vcond lane 0 = 1, lanes 1..3 = 0
                Slot(Engine.ALU, "add", (22, 3, 5)),  # vaddr lane 2 (s[20+2]) = 4
            ),
            _bundle(
                Slot(Engine.FLOW, "vselect", (24, 16, 8, 12)),  # [10, 20, 20, 20]
                Slot(Engine.LOAD, "load_lane", (28, 20, 2)),  # s[30] = mem[4] = 104
            ),
            _bundle(Slot(Engine.LOAD, "const", (6, 9))),  # indirect jump target = 9 (halt)
            _bundle(Slot(Engine.FLOW, "jump_indirect", (6,))),
            _bundle(Slot(Engine.FLOW, "halt")),
        )
    )
    res = run_program(cfg, prog, [100, 101, 102, 103, 104])
    assert res.halted is True
    assert res.scratch[4] == 10
    assert res.scratch[24:28] == [10, 20, 20, 20]
    assert res.scratch[30] == 104


def test_conflicting_delayed_commit_raises() -> None:
    cfg = pipelined_config()  # LOAD latency = 2, ALU latency = 1
    # Cycle 0: LOAD writes s[5] (ready at c=2)
    # Cycle 1: ALU writes s[5] (ready at c=2) -> commit conflict at cycle 2!
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (5, 11))),
            _bundle(Slot(Engine.ALU, "add", (5, 0, 0))),
        )
    )
    with pytest.raises(ExecutionError, match="conflicting scratch commit"):
        run_program(cfg, prog, [])
