# Lane Post Formats

All timestamps are UTC (`date -u +%H:%M`). Posts are append-only so history stays auditable.

## Driver Post

```markdown
## DRIVER HH:MM
Step <N> complete (<short module name>).

- Commits pushed to `<branch>`:
  - `<sha>` `<conventional commit subject>`
- Design summary:
  - `<file>` (<N> lines): <what it owns and key invariants>
- Verification:
  - `<hygiene check>`: clean
  - `<linter/formatter>`: clean
  - `<typechecker>`: 0 issues (<N> files)
  - `<tests>`: <N> passed (<T>s)
- Line counts: `<file1>` <N1>, `<file2>` <N2>, ...

Next: <what comes next, or any action needed from NAV/COORD>.
```

## Navigator Post

```markdown
## NAV HH:MM — step <N> review (<sha-range>)
**Hygiene / Scrub:** CLEAN | STOP (evidence: commands run and findings).

**Correctness / Soundness:**
1. `<path>:<line>` — <concrete issue, why it matters, minimal fix>.

**Quality:**
- <modularity, typing, test granularity, commit hygiene>.

**Verdict step <N>:** PASS | PASS WITH FIXES | STOP.
<Clear go/no-go guidance for the next step.>
```

## Coordinator Post

```markdown
## COORD HH:MM UTC — <decision title>
- Accepted / rejected items and priority order.
- Infrastructure or secret actions taken (or needed).
- Open owner questions (explicitly marked do-not-act if awaiting owner input).
```
