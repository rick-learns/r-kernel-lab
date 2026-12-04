"""Unit tests for the configurable VLIW SIMD ISA, validator, and simulator."""

from __future__ import annotations

import pytest

from kernel_lab.isa import (
    Bundle,
    Engine,
    ExecutionError,
    Machine,
    MachineConfig,
    Program,
    Slot,
    StepEvent,
    ValidatedProgram,
    ValidationError,
    compact_config,
    default_config,
    eval_binary_op,
    pipelined_config,
    run_program,
    run_validated,
    slot_footprint,
    validate_program,
)


def _bundle(*slots: Slot) -> Bundle:
    return Bundle.from_slots(slots)


def test_machine_config_defaults_and_immutability() -> None:
    cfg = default_config()
    assert cfg.vlen == 8
    assert cfg.word_mask == (1 << 32) - 1
    assert cfg.ve_per_cycle == pytest.approx(5.0)
    with pytest.raises(TypeError):
        cfg.slot_limits[Engine.ALU] = 99  # type: ignore[index]


@pytest.mark.parametrize(
    ("kwargs", "pattern"),
    [
        ({"vlen": 0}, "vlen"),
        ({"scratch_size": -1}, "scratch_size"),
        ({"word_bits": 128}, "word_bits"),
        ({"slot_limits": {Engine.ALU: -1}}, "slot limit"),
        ({"latencies": {Engine.LOAD: 0}}, "latency"),
    ],
)
def test_machine_config_rejects_invalid_fields(kwargs: dict[str, object], pattern: str) -> None:
    with pytest.raises(ValueError, match=pattern):
        MachineConfig(**kwargs)  # type: ignore[arg-type]


def test_program_json_roundtrip() -> None:
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (0, 42)), Slot(Engine.FLOW, "nop")),
            _bundle(Slot(Engine.FLOW, "halt")),
        )
    )
    restored = Program.from_json_obj(prog.to_json_obj())
    assert restored.bundles == prog.bundles


def test_program_from_json_rejects_bool_and_unknown_engine() -> None:
    with pytest.raises(ValueError, match="plain ints"):
        Program.from_json_obj([{"load": [["const", 0, True]]}])
    with pytest.raises(ValueError, match="Unknown engine"):
        Program.from_json_obj([{"unknown": [["nop"]]}])


def test_slot_footprint_scalar_vector_lane_and_store() -> None:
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


def test_validator_rejects_slot_limit_overflow() -> None:
    cfg = compact_config()  # load limit = 1
    prog = Program(
        bundles=(_bundle(Slot(Engine.LOAD, "const", (0, 1)), Slot(Engine.LOAD, "const", (1, 2))),)
    )
    with pytest.raises(ValidationError, match="exceeds limit"):
        validate_program(prog, cfg)


def test_validator_rejects_same_bundle_scratch_double_write() -> None:
    cfg = compact_config()
    prog = Program(
        bundles=(
            _bundle(
                Slot(Engine.VALU, "vbroadcast", (4, 0)),
                Slot(Engine.ALU, "add", (6, 0, 1)),
            ),
        )
    )
    with pytest.raises(ValidationError, match="written twice"):
        validate_program(prog, cfg)


def test_validator_rejects_oob_scratch_and_lane_bounds() -> None:
    cfg = compact_config()  # vlen=4, scratch=256
    with pytest.raises(ValidationError, match="out of"):
        validate_program(
            Program(bundles=(_bundle(Slot(Engine.VALU, "vbroadcast", (254, 0))),)), cfg
        )
    with pytest.raises(ValidationError, match="lane 4"):
        validate_program(
            Program(bundles=(_bundle(Slot(Engine.LOAD, "load_lane", (0, 4, 4))),)), cfg
        )
    with pytest.raises(ValidationError, match="non-negative"):
        validate_program(
            Program(bundles=(_bundle(Slot(Engine.LOAD, "load_lane", (-1, 4, 1))),)), cfg
        )


def test_validator_rejects_bad_jumps_and_bool_operands() -> None:
    cfg = compact_config()
    with pytest.raises(ValidationError, match="jump target"):
        validate_program(Program(bundles=(_bundle(Slot(Engine.FLOW, "jump", (5,))),)), cfg)
    with pytest.raises(ValidationError, match="relative target"):
        validate_program(
            Program(bundles=(_bundle(Slot(Engine.FLOW, "cond_jump_rel", (0, -3))),)), cfg
        )
    with pytest.raises(ValidationError, match="plain ints"):
        validate_program(Program(bundles=(_bundle(Slot(Engine.LOAD, "const", (0, True))),)), cfg)


def test_validate_program_returns_validated_program_and_facts() -> None:
    cfg = compact_config()
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (0, 5))),
            _bundle(Slot(Engine.ALU, "add", (1, 0, 0)), Slot(Engine.FLOW, "halt")),
            _bundle(Slot(Engine.ALU, "add", (2, 1, 0))),  # unreachable after halt
        )
    )
    validated = validate_program(prog, cfg)
    assert isinstance(validated, ValidatedProgram)
    assert validated.facts.bundle_count == 3
    assert validated.facts.jump_free is True
    assert validated.facts.static_cycles == 2
    assert validated.facts.slot_counts[Engine.ALU] == 2
    assert validated.facts.engine_floors[Engine.ALU] == 1
    assert validated.facts.peak_scratch == 3

    res = run_validated(validated, [])
    assert res.cycles == 2
    assert res.scratch[1] == 10
    assert Machine(validated, []).run().scratch[1] == 10


def test_binary_alu_semantics_and_divide_by_zero() -> None:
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
    validated = validate_program(prog, cfg)
    res = run_validated(validated, [77])
    assert res.scratch[1] == 77
    assert res.scratch[2] == 0
    assert res.scratch[3] == 77
    assert res.scratch[4] == 55
    assert validated.facts.issue_cycles == 4
    assert validated.facts.drain_cycles == 1
    assert validated.facts.static_cycles == res.cycles == 5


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
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (1, 4))),
            _bundle(
                Slot(Engine.LOAD, "load", (3, 0)),
                Slot(Engine.FLOW, "add_imm", (0, 0, 1)),
            ),
            _bundle(
                Slot(Engine.ALU, "add", (2, 2, 3)),
                Slot(Engine.ALU, "lt", (4, 0, 1)),
            ),
            _bundle(Slot(Engine.FLOW, "cond_jump_rel", (4, -3))),
            _bundle(Slot(Engine.FLOW, "halt")),
        )
    )
    events: list[StepEvent] = []

    class Recorder:
        def on_step(self, event: StepEvent) -> None:
            events.append(event)

    validated = validate_program(prog, cfg)
    assert validated.facts.jump_free is False
    assert validated.facts.static_cycles is None

    res = run_validated(validated, [3, 5, 7, 11], observer=Recorder())
    assert res.halted is True
    assert res.scratch[2] == 26
    assert res.cycles == 1 + 4 * 3 + 1
    assert len(events) == res.cycles
    assert [e.mem_reads for e in events if e.mem_reads] == [(0,), (1,), (2,), (3,)]


def test_vector_madd_end_to_end() -> None:
    cfg = compact_config()  # vlen=4
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (0, 0))),
            _bundle(Slot(Engine.LOAD, "const", (1, 4))),
            _bundle(Slot(Engine.LOAD, "const", (2, 8))),
            _bundle(Slot(Engine.LOAD, "const", (3, 12))),
            _bundle(Slot(Engine.LOAD, "vload", (16, 0))),
            _bundle(Slot(Engine.LOAD, "vload", (20, 1))),
            _bundle(Slot(Engine.LOAD, "vload", (24, 2))),
            _bundle(Slot(Engine.VALU, "madd", (28, 16, 20, 24))),
            _bundle(Slot(Engine.STORE, "vstore", (3, 28)), Slot(Engine.FLOW, "halt")),
        )
    )
    mem = [1, 2, 3, 4, 10, 20, 30, 40, 5, 6, 7, 8, 0, 0, 0, 0]
    res = run_program(cfg, prog, mem)
    assert res.memory[12:16] == [15, 46, 97, 168]


def test_runtime_errors_cycle_cap_oob_mem_and_bad_indirect_jump() -> None:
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


def test_select_and_vselect() -> None:
    cfg = compact_config()  # vlen=4
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (0, 1))),
            _bundle(Slot(Engine.LOAD, "const", (1, 10))),
            _bundle(Slot(Engine.LOAD, "const", (2, 20))),
            _bundle(
                Slot(Engine.FLOW, "select", (4, 0, 1, 2)),
                Slot(Engine.VALU, "vbroadcast", (8, 1)),
                Slot(Engine.VALU, "vbroadcast", (12, 2)),
            ),
            _bundle(Slot(Engine.ALU, "add", (16, 0, 5))),  # lane 0 = 1, lanes 1..3 = 0
            _bundle(Slot(Engine.FLOW, "vselect", (24, 16, 8, 12))),
            _bundle(Slot(Engine.FLOW, "halt")),
        )
    )
    res = run_program(cfg, prog, [])
    assert res.scratch[4] == 10
    assert res.scratch[24:28] == [10, 20, 20, 20]


def test_load_lane_and_jump_indirect() -> None:
    cfg = compact_config()  # vlen=4
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (3, 4))),
            _bundle(Slot(Engine.ALU, "add", (22, 3, 5))),  # vaddr lane 2 (s[20+2]) = 4
            _bundle(Slot(Engine.LOAD, "load_lane", (28, 20, 2))),  # s[30] = mem[4]
            _bundle(Slot(Engine.LOAD, "const", (6, 5))),
            _bundle(Slot(Engine.FLOW, "jump_indirect", (6,))),
            _bundle(Slot(Engine.FLOW, "halt")),
        )
    )
    res = run_program(cfg, prog, [100, 101, 102, 103, 104])
    assert res.halted is True
    assert res.scratch[30] == 104


def test_conflicting_delayed_commit_raises() -> None:
    cfg = pipelined_config()  # LOAD latency = 2, ALU latency = 1
    prog = Program(
        bundles=(
            _bundle(Slot(Engine.LOAD, "const", (5, 11))),
            _bundle(Slot(Engine.ALU, "add", (5, 0, 0))),
        )
    )
    with pytest.raises(ExecutionError, match="conflicting scratch commit"):
        run_program(cfg, prog, [])
