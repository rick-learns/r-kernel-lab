# Engineering Lessons

Practical lessons distilled while designing, bounding, packing, and verifying VLIW kernels:

1. **Bound before packing.** Writing a clever scheduler for a graph whose analytical lower
   bound already exceeds your target wastes hours. Release/tail window bounds and two-sided
   min-cuts take milliseconds and tell you immediately whether to redesign the graph or tune
   the packer.

2. **Naive resource totals miss phase bottlenecks.** A kernel whose first half is load-bound
   and whose second half is compute-bound can look balanced in total slot counts while still
   being impossible to schedule near $\max(\lceil L/C_L \rceil, \lceil V/C_V \rceil)$. A
   two-sided $s$-$t$ min-cut over ancestor-closed partitions catches this exactly.

3. **Test bound soundness by brute force, not by example numbers.** Hand-derived examples can
   hide off-by-one bugs under multi-cycle latency or zero-cycle weak edges. Testing every bound
   against an exact branch-and-bound optimal scheduler on dozens of random tiny DAGs catches
   unsound assumptions immediately.

4. **Make the fast path type-safe instead of adding bypass flags.** Validating a program inside
   `Machine.__init__` is safe but $O(\text{cases} \times \text{program})$ during verification.
   Returning a `ValidatedProgram` witness from `validate_program` and requiring it in `Machine`
   gives $O(1)$ per-case startup with zero temptation to add a `validate=False` escape hatch.

5. **Score jumping programs on the worst case across all cases.** Excluding edge or forced
   adversarial cases from the primary score lets data-dependent branches look fast on random
   inputs while stalling on worst-case inputs. Always score $\max$ across all cases and report
   the random distribution separately for diagnostics.

6. **Enforce static and runtime policies together in the sealed runner.** Passing an
   `AuditPolicy` into a verification runner creates a false sense of security if the runner
   only wires up the runtime observer and ignores static flags (`allow_unwritten_scratch`,
   `require_jump_free`). Run static audit once in the parent and runtime audit in every worker.

7. **Never store unsalted hashes of short strings in a public repo.** Low-entropy tokens (short
   hostnames, names, or 32-bit constants) can be brute-forced from an unsalted SHA-256 prefix in
   seconds. Keep generic structural rules in tracked code and load private denylists at runtime
   from CI secrets or a gitignored local file, failing closed in CI when the secret is absent.

8. **Bound backfill to prevent starvation on shared clusters.** Pure FIFO wastes idle slots
   behind wide jobs; unbounded backfill starves wide jobs forever. Capping backfill by the
   head job's wait time (`backfill_max_s`) and gating new admissions on host temperature keeps
   small shared clusters both busy and fair.
