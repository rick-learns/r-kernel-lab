# Lower Bounds Reference

Every bound in `kernel_lab.bounds` is a proven lower bound on the optimal schedule makespan
$T^*$ of an `OpGraph` on a `MachineConfig` (whose VLIW SIMD execution model is modelled on
Anthropic's published performance take-home machine with configurable parameters). No bound
uses workload-specific constants or empirical fudge factors; all parameters come strictly
from the graph and machine config.

## Scheduling Model

A valid schedule assigns each node $i \in V$ an integer issue cycle $t_i \ge 0$ such that:

- **Strict dependency** $(u \to v) \in E_{\text{strict}}$: $t_v \ge t_u + L(u)$, where
  $L(u) = \text{config.latency}(u.\text{engine}) \ge 1$.
- **Weak (read-before) dependency** $(u \to v) \in E_{\text{weak}}$: $t_v \ge t_u$.
- **Slot limits**: for every cycle $c \ge 0$ and engine $e$,
  $|\{i : \text{eng}(i) = e,\; t_i = c\}| \le \text{limit}(e)$.
- **Makespan**: letting $d(i) = L(i)$ if node $i$ writes scratch or memory and $d(i) = 1$
  otherwise, $T = \max_{i \in V} (t_i + d(i))$.

Under unit latency ($L(e) = 1$ for all $e$), $d(i) = 1$ and $T = \max_i t_i + 1$.

---

## 1. Release, Tail, and Critical Path (`graph.analysis.compute_windows`)

Define by forward and backward dynamic programming over the DAG:

$$r_i = \max\Bigl(0,\; \max_{(u,i)\in E_{\text{strict}}} (r_u + L(u)),\; \max_{(u,i)\in E_{\text{weak}}} r_u\Bigr)$$

$$q_i = \max\Bigl(d(i) - 1,\; \max_{(i,v)\in E_{\text{strict}}} (L(i) + q_v),\; \max_{(i,v)\in E_{\text{weak}}} q_v\Bigr)$$

**Theorem.** For every valid schedule of makespan $T$ and every node $i$:

$$r_i \le t_i \le T - 1 - q_i \qquad \text{and} \qquad T \ge \max_{i \in V} (r_i + 1 + q_i) = \text{CP}.$$

*Proof sketch:*
- $r_i \le t_i$ follows by induction in topological order: $t_i \ge 0$, every strict parent $u$
  gives $t_i \ge t_u + L(u) \ge r_u + L(u)$, and every weak parent $u$ gives $t_i \ge t_u \ge r_u$.
- $t_i + 1 + q_i \le T$ follows by induction in reverse topological order: the base case
  $t_i + d(i) \le T$ gives $t_i + 1 + (d(i) - 1) \le T$, every strict child $v$ gives
  $t_i + L(i) + 1 + q_v \le t_v + 1 + q_v \le T$, and every weak child $v$ gives
  $t_i + 1 + q_v \le t_v + 1 + q_v \le T$.
- Combining $r_i \le t_i$ with $t_i + 1 + q_i \le T$ yields $T \ge r_i + 1 + q_i$ for all $i$.

*Assumptions:* valid DAG, positive engine latencies $L(e) \ge 1$.

---

## 2. Exact Release/Tail Window Bound (`bounds.common.exact_window_bound`)

Used by `loads.py`, `stores.py`, `flow.py`, and `ve.py`.

**Theorem.** Let each node $i$ carry non-negative integer resource weight $w_i$ against a
per-cycle capacity $C \ge 1$. For any thresholds $(r_0, q_0) \in \mathbb{N}^2$, let
$S(r_0, q_0) = \{i \in V : r_i \ge r_0 \text{ and } q_i \ge q_0\}$ and
$W(r_0, q_0) = \sum_{i \in S(r_0, q_0)} w_i$. Every op in $S(r_0, q_0)$ must issue within the
$T - r_0 - q_0$ integer cycles $[r_0, T - 1 - q_0]$. Therefore whenever $W(r_0, q_0) > 0$:

$$T \ge r_0 + \left\lceil \frac{W(r_0, q_0)}{C} \right\rceil + q_0.$$

Maximizing over all distinct tail values $q_0 \in \{0\} \cup \{q_i\}$ and release values
$r_0 \in \{r_i\}$ computes the exact global maximum over $\mathbb{N}^2$.

*Assumptions:* arbitrary positive engine latencies.

---

## 3. Vector-Equivalent (VE) Bound (`bounds.ve.ve_bound`)

In scalar-lane units, each `VALU` op costs $\text{vlen}$ lanes and each `ALU` op costs $1$ lane,
with combined per-cycle lane capacity $C_{\text{VE}} = \text{limit}(\text{VALU}) \cdot \text{vlen} + \text{limit}(\text{ALU})$.
`ve_bound` takes the maximum of three `exact_window_bound` calls:

1. Combined `ALU + VALU` lane demand against $C_{\text{VE}}$;
2. Scalar `ALU` demand against $\text{limit}(\text{ALU})$;
3. `VALU` demand against $\text{limit}(\text{VALU})$ — restricted to non-flexible ops when
   `respect_flexibility=True`, or all `VALU` ops when `respect_flexibility=False`.

*Assumptions:*
- `respect_flexibility=False`: sound for arbitrary positive latencies when `VALU` ops are not
  scalarized onto `ALU`.
- `respect_flexibility=True`: remains sound even if flexible elementwise `VALU` ops are
  scalarized onto `vlen` `ALU` slots, **provided $\text{latency}(\text{ALU}) \ge \text{latency}(\text{VALU})$**
  (otherwise scalarizing onto a faster `ALU` could shorten release/tail windows). `ve_bound`
  and `compute_all_bounds` enforce this condition and raise `ValueError` if it is violated.

---

## 4. Two-Sided Min-Cut Bound (`bounds.mincut.two_sided_cut_bound`)

Single-engine windows cannot capture a kernel that is load-bound in its first half and
compute-bound in its second half. The two-sided cut bound closes this gap.

**Theorem.** Fix any pivot $x \in V$ and any valid schedule $t$ of makespan $T$. Partition $V$
into $B = \{i : t_i \le t_x\}$ (issued in $t_x + 1$ cycles) and $A = V \setminus B = \{i : t_i \ge t_x + 1\}$
(issued in $T - (t_x + 1)$ cycles). Then:

1. $x \in B$;
2. $B$ is ancestor-closed under both strict and weak edges;
3. Every strict descendant $y$ of $x$ (reachable via a path containing at least one strict
   edge) satisfies $t_y \ge t_x + 1$, so $y \in A$.

For any two active resources $(R_1, R_2)$ with capacities $(C_1, C_2)$ and convex weights
$a, b \in [0, 1]$, define per-node normalized costs
$c_B(i) = a\frac{w_1(i)}{C_1} + (1-a)\frac{w_2(i)}{C_2}$ and
$c_A(i) = b\frac{w_1(i)}{C_1} + (1-b)\frac{w_2(i)}{C_2}$.
Since $\sum_{i \in B} c_B(i) \le t_x + 1$ and $\sum_{i \in A} c_A(i) \le T - (t_x + 1)$, adding
eliminates $t_x + 1$:

$$T \ge \min_{\text{valid } (B, A)} \left[ \sum_{i \in B} c_B(i) + \sum_{i \in A} c_A(i) \right].$$

This minimum over ancestor-closed partitions is solved exactly as an integer $s$-$t$ min-cut
using iterative pure-Python Dinic max-flow (reusing the closure graph per pivot, with exact
common-denominator scaling via $\text{lcm}(C_1, C_2)$) and rounded up with $\lceil \cdot \rceil$.

*Assumptions:* arbitrary positive engine latencies and weak edges.

---

## 5. Scratch Value-Liveness Bound & Footprint Report (`bounds.scratch.scratch_bound`)

**Theorem (pre-allocation value liveness).** Treat each output word $(u, w)$ written by node
$u$ and read by at least one strict child $v$ for which $u$ is a reaching writer (no
intervening writer $z$ of $w$ lies on strict paths $u \to^+ z \to^+ v$) as a distinct live
value (width $1$ for scalar, up to $\text{vlen}$ for vector). In any valid schedule of
makespan $T \le H$ that admits a register allocation into $C = \text{config.scratch\_size}$
physical scratch words (without spilling or recomputation):

- $u$ commits by cycle $\text{latest\_commit}(u, H) = (H - 1 - q_u) + L(u)$;
- the last consumer reads $(u, w)$ no earlier than $\text{earliest\_last\_use}(u, w) = \max_v r_v$.

Whenever $\text{latest\_commit}(u, H) \le \text{earliest\_last\_use}(u, w)$, value $(u, w)$
is guaranteed live throughout $[\text{latest\_commit}(u, H), \text{earliest\_last\_use}(u, w)]$
and must occupy a dedicated word. The peak count of simultaneously live values
$\text{live}(H)$ is monotonically non-increasing in $H$. If $\text{live}(H) > C$, no schedule
of makespan $\le H$ fits in $C$ words, and binary search up to the closed-form horizon where
all intervals empty yields a sound lower bound $T \ge H + 1$.

**Post-allocation scope:** once concrete scratch addresses are already allocated within
$[0, C)$ with WAR/WAW edges, every valid schedule of the DAG already fits in $C$ words, so
`lower_bound` is `0` and `ScratchBoundResult` reports the static footprint (`allocated_words`),
largest single-op footprint, and peak mandatory live values.

---

## Soundness Testing

`tests/test_bounds.py` verifies every bound against independent exact branch-and-bound
optimal schedulers (`optimal_makespan_bruteforce` without using `tail` for pruning, plus
scalarization-aware and scratch-capacity-constrained oracles) over randomized tiny DAGs with
mixed engines, strict and weak edges, and both unit and multi-cycle pipelined latencies.
