# Multi-Agent Lane Discipline

Complex optimization and engineering projects benefit from explicit role separation rather than
unstructured parallel edits. `r-kernel-lab` documents the **Driver / Navigator / Coordinator**
lane method used to build and verify this toolkit.

## Roles

- **Driver (Builder):** owns implementation, tests, commits, and step-by-step progress posts.
  Works in clean, focused Conventional Commits where feature code and tests land together.
- **Navigator (Reviewer):** independently inspects every commit for soundness bugs, edge cases,
  modularity, clarity, and repository hygiene. Issues explicit verdicts (`PASS`, `PASS WITH FIXES`,
  or `STOP`) and never rubber-stamps unverified claims.
- **Coordinator:** opens lanes, sets scope and priority, arbitrates open design questions with
  the owner, manages secrets/infrastructure, and stops dead ends early.

## The Shared Board

Each lane communicates through one append-only markdown board (see [`../lanes/board-template.md`](../lanes/board-template.md)):

- **Header:** scope, hard rules, agreed module layout, and ordered milestones.
- **Chronological posts:** `## DRIVER HH:MM`, `## NAV HH:MM`, `## COORD HH:MM` (UTC timestamps).
- **Evidence over prose:** every `DRIVER` post reports exact commit hashes, test counts, tool
  checks, and file line counts. Every `NAV` post cites exact file/line references and concrete
  reproduction or soundness arguments.

## Separation of Concerns

1. **Independent verification:** candidate kernels are evaluated through the sealed runner,
   never through self-reported numbers inside the candidate module.
2. **Small, reviewable steps:** land one coherent subsystem at a time so Navigator review stays
   fast and defects are caught before later stages depend on them.
3. **Compute discipline:** keep interactive workstations responsive. Run light unit tests
   locally (seconds); dispatch heavy solvers, sweeps, or searches through a shared queue such as
   [`../fleet/`](../fleet/README.md).
4. **Hygiene and secret handling:** keep private denylists or credentials out of tracked source
   and history; feed them through CI secrets or gitignored local files and fail closed in CI.
