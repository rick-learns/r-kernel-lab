"""Isolated JSON-only worker executed by SealedRunner in a fresh ``python -I -B`` process."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from kernel_lab.audit import AuditFailure, AuditPolicy, RuntimeAuditor
from kernel_lab.isa import Engine, ExecutionError, MachineConfig, Program, run_program
from kernel_lab.verify.cases import TestCase


def encode_config(config: MachineConfig) -> dict[str, Any]:
    """Serialize MachineConfig to a plain JSON-compatible dict."""
    return {
        "name": config.name,
        "vlen": config.vlen,
        "scratch_size": config.scratch_size,
        "word_bits": config.word_bits,
        "slot_limits": {eng.value: config.limit(eng) for eng in Engine},
        "latencies": {eng.value: config.latency(eng) for eng in Engine},
        "allow_same_bundle_read_old": config.allow_same_bundle_read_old,
        "allow_unwritten_scratch_zero": config.allow_unwritten_scratch_zero,
        "max_cycles": config.max_cycles,
    }


def decode_config(raw: dict[str, Any]) -> MachineConfig:
    """Reconstruct MachineConfig from a JSON dict."""
    return MachineConfig(
        name=str(raw["name"]),
        vlen=int(raw["vlen"]),
        scratch_size=int(raw["scratch_size"]),
        word_bits=int(raw["word_bits"]),
        slot_limits={Engine(k): int(v) for k, v in raw["slot_limits"].items()},
        latencies={Engine(k): int(v) for k, v in raw["latencies"].items()},
        allow_same_bundle_read_old=bool(raw["allow_same_bundle_read_old"]),
        allow_unwritten_scratch_zero=bool(raw["allow_unwritten_scratch_zero"]),
        max_cycles=int(raw["max_cycles"]),
    )


def evaluate_case(
    program: Program,
    config: MachineConfig,
    case: TestCase,
    *,
    audit_policy: AuditPolicy | None = None,
) -> dict[str, Any]:
    """Run one TestCase on the simulator and return a JSON-serializable result dict."""
    auditor = (
        RuntimeAuditor(policy=audit_policy, fail_fast=True) if audit_policy is not None else None
    )
    try:
        res = run_program(config, program, case.memory, validate=False, observer=auditor)
    except (ExecutionError, AuditFailure) as exc:
        return {
            "name": case.name,
            "kind": case.kind.value,
            "passed": False,
            "cycles": None,
            "error": str(exc),
            "mismatches": 0,
        }

    got = tuple(res.memory[case.output_offset : case.output_offset + case.output_length])
    mismatches = sum(1 for a, b in zip(got, case.expected, strict=True) if a != b)
    return {
        "name": case.name,
        "kind": case.kind.value,
        "passed": mismatches == 0,
        "cycles": res.cycles,
        "error": None,
        "mismatches": mismatches,
    }


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("usage: _sealed_worker.py <input.json> <output.json>", file=sys.stderr)
        return 2

    in_path, out_path = Path(args[0]), Path(args[1])
    payload = json.loads(in_path.read_text(encoding="utf-8"))
    config = decode_config(payload["config"])
    program = Program.from_json_obj(payload["program"])
    raw_policy = payload.get("audit_policy")
    policy = (
        AuditPolicy(
            allow_read_old=bool(raw_policy["allow_read_old"]),
            allow_unwritten_scratch=bool(raw_policy["allow_unwritten_scratch"]),
            require_jump_free=bool(raw_policy["require_jump_free"]),
        )
        if raw_policy is not None
        else None
    )
    cases = [TestCase.from_json_obj(c) for c in payload["cases"]]
    results = [evaluate_case(program, config, case, audit_policy=policy) for case in cases]
    out_path.write_text(json.dumps(results), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
