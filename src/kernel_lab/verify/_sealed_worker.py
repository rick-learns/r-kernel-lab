"""Isolated JSON-only worker entry point executed in a fresh ``python -I -B`` process."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from kernel_lab.isa import Program, validate_program
from kernel_lab.verify.cases import TestCase
from kernel_lab.verify.codec import decode_config, decode_policy, evaluate_case


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("usage: _sealed_worker.py <input.json> <output.json>", file=sys.stderr)
        return 2

    in_path, out_path = Path(args[0]), Path(args[1])
    payload = json.loads(in_path.read_text(encoding="utf-8"))
    config = decode_config(payload["config"])
    program = Program.from_json_obj(payload["program"])
    validated = validate_program(program, config)
    policy = decode_policy(payload.get("audit_policy"))
    cases = [TestCase.from_json_obj(c) for c in payload["cases"]]
    results = [evaluate_case(validated, case, audit_policy=policy) for case in cases]
    out_path.write_text(json.dumps(results), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
