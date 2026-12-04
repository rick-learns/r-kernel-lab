# r-kernel-lab

A clean, modular toolkit for designing, bounding, packing, and verifying compute kernels on a
configurable VLIW SIMD machine model, paired with a config-driven fleet queue runner and a
structured multi-agent engineering lane method.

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
   - Exact release/tail engine windows (`ve`, `loads`, `stores`, `flow`)
   - Two-sided $s$-$t$ min-cut over ancestor-closed partitions (`mincut`, exact pure-Python Dinic)
   - Mandatory-liveness scratch pressure (`scratch`)
   Every bound is tested for soundness against a brute-force optimal scheduler on tiny DAGs.
4. **Pack with pluggable policies (`kernel_lab.pack`):** run the cycle-by-cycle reference VLIW
   list scheduler across priority policies (`critical_tail`, `min_slack`, `load_first`,
   `fanout`, `fifo`), with optional scalarization of flexible elementwise vector ops onto `ALU`.
5. **Audit and verify in a sealed process (`kernel_lab.audit`, `kernel_lab.verify`):** enforce
   static and runtime hazard policies (`AuditPolicy`) and execute JSON-serialized programs in
   fresh `python -I -B` subprocesses over random, edge, and forced cases. Jumping programs are
   scored by worst-case cycles across all cases.
6. **Run end-to-end (`kernel_lab.sandbox`, `kernel_lab.designs`):** wire any `KernelDesign`
   through `design -> graph -> bounds -> pack -> audit -> verify` with structured reports.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run hygiene, lint, strict types, and tests
python scripts/scrub_check.py --git-log
ruff check .
ruff format --check .
mypy src fleet tests scripts
pytest
```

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
  README.md              Overview, quickstart, and method in one page
  docs/                  method.md, bounds.md, lanes.md, lessons.md
  src/kernel_lab/
    isa/                 MachineConfig, opcodes, ValidatedProgram, simulator
    verify/              Sealed JSON-only runner, cases, codecs, worst-case scoring
    audit/               Static and runtime hazard, read-old, and scratch auditors
    graph/               OpGraph DAG, dependency extraction, ancestry, windows
    bounds/              VE, load/store/flow windows, scratch pressure, two-sided cut
    pack/                Reference list scheduler and priority policies
    sandbox/             End-to-end pipeline and formatted/JSON reports
    designs/             Generic toy designs (vec_add, dot_product, prefix_sum, tree_walk)
  fleet/                 Config-driven queue scheduler (FIFO, priority, backfill, thermal gate)
  lanes/                 Board template, DRIVER/NAV/COORD post formats, banking checklist
  scripts/               Repository scrub hygiene checker
  tests/                 Unit, brute-force soundness, and end-to-end sealed tests
```

## Documentation & Templates

- [Method](docs/method.md) — bound-first kernel design workflow
- [Bounds](docs/bounds.md) — theorems, assumptions, and proofs for every lower bound
- [Lanes](docs/lanes.md) — Driver / Navigator / Coordinator workflow
- [Lessons](docs/lessons.md) — distilled engineering lessons
- [Fleet Runner](fleet/README.md) — config-driven shared queue scheduler
- [Lane Templates](lanes/board-template.md) — board template, [post formats](lanes/post-formats.md), and [banking checklist](lanes/banking-checklist.md)
