# The Kernel Engineering Method

Optimizing straight-line or loop-based compute kernels on wide VLIW SIMD machines (such as
the configurable machine model in `kernel_lab.isa`, modelled on Anthropic's published
performance take-home machine) fails when algorithmic design, instruction scheduling, and
verification are tangled into a single script. `r-kernel-lab` separates the workflow into
five composable stages with typed interfaces.

## 1. Separate Design from Packing

A kernel **design** specifies *what* operations happen and *which* data dependencies connect
them (`OpGraph`), not the exact cycle each instruction issues. Keeping design separate from
scheduling lets you:

- price a design's theoretical floor in seconds before running any scheduler;
- reuse the same list scheduler or solver across every candidate design;
- distinguish an algorithmic bottleneck (too many loads or too deep a dependency chain) from
  a packing bottleneck (scheduler leaving idle slots while dependencies are ready).

## 2. Bound Before You Pack

Never spend compute tuning a packer against an unpriced design. For every candidate `OpGraph`,
run `compute_all_bounds(graph, config)` first:

1. **Critical path** — longest latency-weighted dependency chain.
2. **Engine release/tail windows** (`ve`, `loads`, `stores`, `flow`) — catches work concentrated
   in the middle of the schedule where front-end release delays and back-end drain tails shrink
   the available issue window.
3. **Two-sided min-cut** — catches phase-split bottlenecks where one engine dominates before a
   pivot and a different engine dominates after it.
4. **Scratch value-liveness & footprint** — on pre-allocation (virtual-register) DAGs, catches
   mandatory live-value peaks that exceed scratch capacity at tight horizons; on post-allocation
   concrete-address DAGs, reports scratch footprint and live-value pressure.

If the proven lower bound is already worse than your target cycle budget, **kill the design
immediately** without packing it. Only designs whose lower bound clears the target move on to
packing.

## 3. Pack Against the Gap

Once a design clears the bound gate, pack it (`pack_best`) and inspect `gap_to_bound = packed - bound`:

- **Gap is zero (or tiny):** the packer is done; further improvement requires changing the
  *design* (reducing the binding resource or shortening the binding window/cut).
- **Gap is large:** the design has headroom; try alternative priority policies, enable
  scalarization of flexible vector ops (`allow_scalarize=True` when
  `latency(ALU) == latency(VALU)`), or investigate hazard constraints (e.g. read-old vs
  strict anti-dependencies).

## 4. Audit and Verify in a Sealed Process

Every candidate program passes through two independent gates before banking:

1. **Static and runtime audits (`kernel_lab.audit`):** verify slot limits, scratch bounds,
   same-bundle write conflicts, optional read-old rules, unwritten-scratch initialization,
   and write-only memory regions.
2. **Sealed verification (`kernel_lab.verify`):** serialize the program and machine config to
   plain JSON and execute all test cases (random, edge, and forced adversarial inputs) in a
   fresh isolated `python -I -B` subprocess that never imports candidate code.
   - Jump-free kernels receive their fixed cycle count (verified against `ProgramFacts.static_cycles`).
   - Jumping kernels receive the **worst-case (maximum) cycle count across all cases**
     (random, edge, and forced), never a mean or random-only slice.
   - Pipeline acceptance additionally requires `overall_bound <= score` and
     `packed_cycles == score` so an inconsistent bound fails loudly.

## 5. Bank Cleanly and Iterate

Only a program that passes static audit, runtime audit, bound-consistency checks, and sealed
verification on fresh seeds plus edge/forced cases gets banked. Record the program digest,
config digest, bound report, and verified score together so every result is reproducible.
