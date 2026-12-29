# Twofoil Roadmap

*Exact dynamic programming, counting, distributions, sampling, and expectimax for discrete Python programs — pure Python 3.10+, zero runtime dependencies.*

Completed work is tracked in [`CHANGELOG.md`](CHANGELOG.md). Items here are strictly
scoped to problems where exact path aggregation shines — leaving single-solution
CSP/MILP solving to OR-Tools/Gurobi/Z3 and approximate continuous inference to
PyMC/NumPyro.

---

## 1. Exact Probabilistic & Combinatorial Analysis

- [ ] **Query-independent additive statistics (`tw.mark()`) & single-pass moments.**
  - *Problem:* Computing generating functions currently requires manual `symbol()` / `weight()` / `table(Poly.var, ...)` plumbing, and `moments()` materializes `dist()` before running `DualSemiring` (failing or blowing up when the output domain is huge).
  - *Design:* Add `tw.mark(name, expr)` as an IR-level additive statistic lowered per query:
    - Ignored by `count()` (zero frontier overhead).
    - Lowered to `PolySemiring` for `gf()`.
    - Lowered directly to `DualSemiring` inside `run_forward()` so `mean()`, `variance()`, `covariance()`, and higher moments run in a single pass without materializing the full output distribution.

- [ ] **Exact single-pass parameter sensitivity & `what_if()`.**
  - *Problem:* Auditing which link, component, or probability parameter matters most (e.g. grid network reliability, risk models, game balance) currently requires re-running the full query once per parameter.
  - *Design:* Add `tw.sensitivity()` / `Model.sensitivity()` using the shared forward-backward graph to compute exact marginal sensitivities for every independent Bernoulli choice in one pass:
    $$\frac{\partial P(E)}{\partial p_i} = P(E \mid X_i = 1) - P(E \mid X_i = 0)$$
    along with exact single-parameter `what_if(name=new_p)` (via multilinearity in $p_i$) and ranked influence summaries.

- [ ] **Structured `marginals()` over derived model outputs.**
  - *Problem:* `marginals()` currently returns only flat `{choice_name: Distribution}` posteriors, not marginal distributions over structured return values (e.g. every cell of a Minesweeper grid or every field of a `@tw.model` dict output).
  - *Design:* Allow `marginals()` to project onto structured model outputs (`dict`, `tuple`, nested lists/grids) and support convenience extraction (e.g. `value=1` for binary grids).

- [ ] **Exact combinatorial `rank()` / `unrank()` (`nth(k)`) & without-replacement sampling.**
  - *Problem:* Combinatorial spaces like $4^{48}$ DNA constructs or valid card hands often need deterministic indexed access or distinct draws without replacement, where rejection sampling fails when valid density is tiny or $n$ is large.
  - *Design:* Reuse backward exact integer completion counts from `_partition()` to jump directly to the $k$-th valid outcome (e.g. $k = 10^{25}$) in $O(\text{steps} \cdot |\mathcal{D}|)$ using canonical trace-order indexing, and build exact `sample(n, replace=False)` on top of distinct random ranks.

---

## 2. Sequential Processes, Markov Chains & Optimal Policies

- [ ] **Explicit state-evolution loops (`tw.scan()` / `tw.until()`) & transfer-matrix exponentiation ($M^n$).**
  - *Problem:* Long finite-horizon Markov chains and dynamic programs currently unroll Python loops into thousands of SSA IR nodes, scaling linearly in horizon $n$.
  - *Design:* Add `tw.scan(step, initial, steps=n)`, `tw.fold(fn, initial, xs)`, and `tw.until(step, initial, stop=pred, max_steps=...)`. Detect stationary finite-state transition operators and compile them to **exact transfer-matrix exponentiation** ($M^n$ via repeated squaring over `int`, `ModP`, or `Fraction`), enabling $n = 10^9$ exact counts and distributions on bounded state spaces.

- [ ] **Callable `Policy` object from `tw.best()`.**
  - *Problem:* `run_expectimax()` already computes the full backward state-action policy table, then discards all but a single witness trajectory in `BestResult.decisions`.
  - *Design:* Support optional `state={...}` naming on `tw.decide(...)` and expose `result.policy` on `BestResult` with `.action(name, **state)`, `.table()`, `.dist()` (exact outcome distribution under the optimal policy), and `.sample(n)` (exact trajectories following the optimal policy).

---

## 3. Core Engine Extensibility & Performance

- [ ] **Public custom semiring API (`tw.evaluate()` + `twofoil.algebra`).**
  - *Problem:* `run_forward()` already accepts any `Semiring` protocol implementation, but users have no clean public entry point or composable built-in semirings.
  - *Design:* Expose `tw.evaluate(prog, semiring=...)` (and `Model.evaluate(semiring=...)`) plus a dedicated `twofoil.algebra` submodule with built-in semirings (`Boolean`, `LogSumExp`, `TropicalMax`, `TropicalMin`, `TruncatedPoly`) and `product(...)` combinators for single-pass multi-aggregate evaluation.

- [ ] **Shared-plan caching across query families & `engine.py` hot-loop cleanup.**
  - Extend `Model` plan caching so compatible queries (`count`, `prob`, `mass`, `explain`, `gf`) reuse compiled schedules without recompiling, and reuse traced sub-graphs across parameter sweeps.
  - Profile and tighten pure-Python frontier hot loops on flagship benchmarks (`dna_construct_48`, `grid_reliability_4x6`, `nonogram_10x6`) while keeping `engine.py` and `compiler.py` simple and readable.

---

## 4. Diagnostics & Domain Helpers

- [ ] **Source-attributed `explain()` & step-by-step `tw.profile()`.**
  - Capture user source locations (`file:line`) during tracing so `explain()` points directly to the line creating the peak frontier and offers concrete modeling suggestions (e.g. returning every choice prevents merging; use `.select()` or `marginals()`).
  - Add `tw.profile(prog)` reporting per-step measured frontier sizes (`states_in`, `states_out`, `merged`, `wall_ms`) so users can pinpoint exactly where frontier width grows.

- [ ] **Focused streaming domain helpers (`regex`, `graph`, `grid`).**
  - `twofoil.regex`: bounded motif-count constraints and weighted regular expressions (DFA transitions with weights).
  - `twofoil.graph`: exact $k$-terminal and all-terminal reliability over arbitrary graphs via streaming frontier partitions.
