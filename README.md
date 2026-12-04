# r-kernel-lab

A clean, modular toolkit for designing, bounding, packing, and verifying compute kernels on a configurable VLIW SIMD machine model, paired with a structured multi-agent workflow.

## Goals

- **Configurable VLIW SIMD model (`kernel_lab.isa`):** express slot limits, vector width, scratch capacity, engine latencies, and instruction semantics as explicit configuration rather than hardcoded globals.
- **Sealed verification & auditing (`kernel_lab.verify`, `kernel_lab.audit`):** validate instruction streams statically, run isolated evaluation over randomized and adversarial edge cases, support jump-aware worst-case scoring, and audit hazard/scratch/memory invariants.
- **Graph analysis & tight lower bounds (`kernel_lab.graph`, `kernel_lab.bounds`):** build operation DAGs and compute engine-utilization, load-window, flow, store, scratch-pressure, and two-sided cut bounds.
- **Reference packing & sandbox pipeline (`kernel_lab.pack`, `kernel_lab.sandbox`, `kernel_lab.designs`):** list-schedule operation DAGs with pluggable priority policies and run an end-to-end `design -> graph -> bounds -> pack -> validate` pipeline on generic toy workloads.
- **Fleet runner & lane method (`fleet/`, `lanes/`, `docs/`):** config-driven job queue runner with thermal gating, plus templates and documentation for driver/navigator engineering lanes.

## Repository Layout

```text
r-kernel-lab/
  README.md
  docs/                  Method, bounds, lanes, and lessons
  src/kernel_lab/
    isa/                 Machine config, opcodes, slot limits, semantics
    verify/              Sealed runner, case generation, scoring, jump-aware mode
    audit/               Same-bundle double writes, read-old, scratch checks
    graph/               Op DAG, ancestors/descendants, critical path
    bounds/              VE, load windows, flow, stores, scratch, two-sided cut
    pack/                List scheduler and priority policies
    sandbox/             End-to-end pipeline and structured reports
    designs/             Generic toy kernel designs
  fleet/                 Config-driven queue runner with thermal gate
  lanes/                 Board templates and post formats
  scripts/               Repository hygiene and CI checks
  tests/                 Unit and end-to-end tests
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python scripts/scrub_check.py --git-log
ruff check .
mypy src tests scripts
pytest
```
