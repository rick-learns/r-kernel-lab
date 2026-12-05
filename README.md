# r-kernel-lab

A clean, modular toolkit for designing, bounding, packing, and verifying compute kernels on a
configurable VLIW SIMD machine model, paired with a config-driven fleet scheduling policy core
and state store plus a structured multi-agent engineering lane method.

## Result

I used this bound-first method on Anthropic's original performance take-home and finished in
the top 10 of the [community leaderboard](https://www.paradigm.xyz/puzzles/anthropic-challenge):
864 cycles, within 0.5% of #1, in 6 submissions. The solution itself is not published here.

## Attribution & Machine Model

The VLIW SIMD machine model in `kernel_lab.isa` (five execution engines — `alu`, `valu`,
`load`, `store`, `flow` — with read-old bundle semantics and scratchpad memory) is modelled
on [Anthropic's published performance take-home machine](https://github.com/anthropics/original_performance_takehome),
generalized with configurable vector width (`vlen`), scratch capacity, slot limits, and
multi-cycle latencies. This repository contains only generic toy workloads and toolkit code;
no take-home workload or solution is included. This is an independent project and is not
affiliated with or endorsed by Anthropic.

## The Method in One Page

1. **Model the machine explicitly (`kernel_lab.isa`):** express vector width (`vlen`), scratch
   capacity, engine slot limits, and multi-cycle latencies in an immutable `MachineConfig`.
   Static validation returns a proof-carrying `ValidatedProgram` required by `Machine`.
2. **Build an operation DAG (`kernel_lab.graph`):** separate *what* the kernel computes from
   *when* slots issue. `OpGraph` represents strict (RAW/WAW) and weak (read-before WAR)
   dependencies and computes exact latency-aware release/tail windows and critical paths.
3. **Bound before packing (`kernel_lab.bounds`):** prove lower bounds on schedule makespan
   before spending time on packing:
   - Critical path (`graph.analysis.compute_windows`)
   - Exact release/tail engine windows (`ve`, `loads`, `stores`, `flow`); `ve` supports
     `respect_flexibility=True` when `latency(ALU) >= latency(VALU)`
   - Two-sided $s$-$t$ min-cut over ancestor-closed partitions (`mincut`, iterative exact
     pure-Python Dinic)
   - Value-level mandatory-liveness scratch pressure & footprint report (`scratch`)
   Every bound is tested for soundness against an independent brute-force optimal scheduler
   on tiny DAGs.
4. **Pack with pluggable policies (`kernel_lab.pack`):** run the cycle-by-cycle reference VLIW
   list scheduler across priority policies (`critical_tail`, `min_slack`, `load_first`,
   `fanout`, `fifo`), with optional scalarization of flexible elementwise vector ops onto `ALU`
   (when `latency(ALU) == latency(VALU)` and `limit(ALU) >= vlen`).
5. **Audit and verify in a sealed process (`kernel_lab.audit`, `kernel_lab.verify`):** enforce
   static and runtime hazard policies (`AuditPolicy`) and execute JSON-serialized programs in
   fresh `python -I -B` subprocesses over random, edge, and forced cases. Jumping programs are
   scored by worst-case cycles across all cases.
6. **Run end-to-end (`kernel_lab.sandbox`, `kernel_lab.designs`):** wire any `KernelDesign`
   through `design -> graph -> bounds -> pack -> audit -> verify` with structured reports that
   verify `overall_bound <= score` and `packed_cycles == score` as part of acceptance.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run lint, strict types, tests, and scrub hygiene check
ruff check .
ruff format --check .
mypy src fleet tests scripts
pytest
python scripts/scrub_check.py --git-log
```

**Scrub denylist:** `scripts/scrub_check.py` always checks generic structural rules (local
home paths, non-RFC2606 emails, internal links). Without `SCRUB_DENYLIST` or a local
gitignored `.scrub-denylist`, local runs check zero private entries; pass `--require-denylist`
to fail closed (as CI does via the `SCRUB_DENYLIST` repository secret). Note that pull
requests from forks do not receive repository secrets, so the CI scrub step fails closed on
fork PRs.

Run a toy kernel through the full sealed pipeline:

```python
from kernel_lab.designs import DotProductDesign
from kernel_lab.isa import default_config
from kernel_lab.sandbox import format_report, run_pipeline

report = run_pipeline(DotProductDesign(num_vectors=4), default_config())
print(format_report(report))
```

## Repository Layout

```text
r-kernel-lab/
  README.md              Overview, attribution, quickstart, and method in one page
  docs/                  method.md, bounds.md, lanes.md, lessons.md
  src/kernel_lab/
    isa/                 MachineConfig, opcodes, ValidatedProgram, simulator
    verify/              Sealed JSON-only runner, cases, codecs, worst-case scoring
    audit/               Static and runtime hazard, read-old, and scratch auditors
    graph/               OpGraph DAG, dependency extraction, ancestry, windows
    bounds/              VE, load/store/flow windows, scratch pressure, two-sided cut
    pack/                Heap-based reference list scheduler and priority policies
    sandbox/             End-to-end pipeline and formatted/JSON reports
    designs/             Generic toy designs (vec_add, dot_product, prefix_sum, bst_descent)
  fleet/                 Config-driven scheduling policy core + atomic file state store
  lanes/                 Board template, DRIVER/NAV/COORD post formats, banking checklist
  scripts/               Repository scrub hygiene checker
  tests/                 Unit, brute-force soundness, and end-to-end sealed tests
```

## Trust Model

The toolkit assumes the people running it and the designs they plug in are trusted.

- **Programs** are JSON data run by a bounds-checked interpreter in a fresh `python -I -B`
  process. They never execute as Python. The runtime audit enforces `AuditPolicy` on the
  path actually executed, including uninitialized-scratch reads in programs with jumps.
- **`KernelDesign` and `WorkloadSpec`** are Python and run in the calling process. Do not
  load them from untrusted sources. To grade third-party work, accept serialized programs
  only and keep workloads, expected outputs, and scoring under your control.
- **Not yet hardened for hostile submitters:** no size caps on programs or forced cases, no
  OS-level CPU/memory limits on the worker, no write-only output regions in sealed scoring,
  and worker results are trusted as written. Add these before exposing verification to
  untrusted users.
- **Random cases** use a fresh OS-entropy seed by default. `PipelineReport.base_seed` records
  it for replay.
- **Fleet store** expects a state directory owned by the scheduler user (mode `0700`) and
  ticket IDs from a trusted caller. Validate host aliases before passing them to SSH or rsync.

## Documentation & Templates

- [Method](docs/method.md) — bound-first kernel design workflow
- [Bounds](docs/bounds.md) — theorems, assumptions, and proof sketches for every lower bound
- [Lanes](docs/lanes.md) — Driver / Navigator / Coordinator workflow
- [Lessons](docs/lessons.md) — distilled engineering lessons
- [Fleet Scheduler](fleet/README.md) — config-driven scheduling policy core & state store
- [Lane Templates](lanes/board-template.md) — board template, [post formats](lanes/post-formats.md), and [banking checklist](lanes/banking-checklist.md)
