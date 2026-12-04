# Banking Checklist

Use this checklist before banking (promoting to main or recording as a new best) any kernel
candidate or toolkit stage.

## 1. Correctness & Sealed Verification
- [ ] Program passes `validate_program(program, config)` with zero static errors.
- [ ] Static audit (`audit_static_validated`) passes under the lane's active `AuditPolicy`.
- [ ] Sealed verification (`verify_program(..., isolated=True)`) passes on fresh random seeds,
      all deterministic edge cases, and any forced adversarial cases.
- [ ] For jump-free kernels: simulated cycles equal `ProgramFacts.static_cycles` on every case.
- [ ] For jumping kernels: score is the worst-case (`max`) cycles across **all** cases.
- [ ] Both `program_sha256` and `config_sha256` are recorded alongside the score.

## 2. Bounds & Performance Accounting
- [ ] `compute_all_bounds(graph, config)` ran on the exact `OpGraph` and `MachineConfig`.
- [ ] `overall_bound <= packed_cycles` (if violated, stop immediately — bound bug!).
- [ ] Binding constraint(s), `gap_to_bound`, and `efficiency` are logged on the board.

## 3. Code Quality & Hygiene
- [ ] Feature and unit tests land together in focused Conventional Commits.
- [ ] `ruff check .`, `ruff format --check .`, `mypy --strict`, and `pytest` all pass.
- [ ] Repository hygiene scan (`scrub_check.py --git-log`) is clean.
- [ ] No unintended visibility changes, stray temporary files, or leaked credentials/paths.
