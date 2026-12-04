"""JSON codecs, content digests, and single-case evaluation for sealed verification."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from kernel_lab.audit import AuditFailure, AuditPolicy, RuntimeAuditor
from kernel_lab.isa import (
    Engine,
    ExecutionError,
    MachineConfig,
    Program,
    ValidatedProgram,
    run_validated,
)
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
        max_cycles=int(raw["max_cycles"]),
    )


def encode_policy(policy: AuditPolicy | None) -> dict[str, bool] | None:
    """Serialize AuditPolicy (or None) to a JSON-compatible dict."""
    if policy is None:
        return None
    return {
        "allow_read_old": policy.allow_read_old,
        "allow_unwritten_scratch": policy.allow_unwritten_scratch,
        "require_jump_free": policy.require_jump_free,
    }


def decode_policy(raw: dict[str, Any] | None) -> AuditPolicy | None:
    """Reconstruct AuditPolicy (or None) from a JSON dict."""
    if raw is None:
        return None
    return AuditPolicy(
        allow_read_old=bool(raw["allow_read_old"]),
        allow_unwritten_scratch=bool(raw["allow_unwritten_scratch"]),
        require_jump_free=bool(raw["require_jump_free"]),
    )


def program_digest(program: Program) -> str:
    """Compute a deterministic SHA-256 digest of a serialized Program."""
    canonical = json.dumps(program.to_json_obj(), separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def config_digest(config: MachineConfig) -> str:
    """Compute a deterministic SHA-256 digest of a serialized MachineConfig."""
    canonical = json.dumps(encode_config(config), separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def evaluate_case(
    validated: ValidatedProgram,
    case: TestCase,
    *,
    audit_policy: AuditPolicy | None = None,
) -> dict[str, Any]:
    """Run one TestCase on a ValidatedProgram and return a JSON-serializable result dict."""
    auditor = (
        RuntimeAuditor(policy=audit_policy, fail_fast=True) if audit_policy is not None else None
    )
    try:
        res = run_validated(validated, case.memory, observer=auditor)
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
