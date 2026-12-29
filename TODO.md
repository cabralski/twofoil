# Twofoil Roadmap

*Exact dynamic programming, counting, distributions, sampling, and expectimax for discrete Python programs — pure Python 3.10+, zero runtime dependencies.*

Completed work is tracked in [`CHANGELOG.md`](CHANGELOG.md). Items here are strictly
scoped to problems where exact path aggregation shines — leaving single-solution
CSP/MILP solving to OR-Tools/Gurobi/Z3 and approximate continuous inference to
PyMC/NumPyro.

---

## 1. Exact Probabilistic & Combinatorial Analysis

- [x] **Query-independent additive statistics (`tw.mark()`) & single-pass moments.** *(Completed — see `CHANGELOG.md`.)*
- [x] **Exact single-pass parameter sensitivity & `what_if()`.** *(Completed — see `CHANGELOG.md`.)*
- [x] **Structured `marginals()` over derived model outputs.** *(Completed — see `CHANGELOG.md`.)*
- [x] **Exact combinatorial `rank()` / `unrank()` (`nth(k)`) & without-replacement sampling.** *(Completed — see `CHANGELOG.md`.)*

---

## 2. Sequential Processes, Markov Chains & Optimal Policies

- [x] **Explicit state-evolution loops (`tw.scan()` / `tw.until()`) & transfer-matrix exponentiation ($M^n$).** *(Completed — see `CHANGELOG.md`.)*
- [x] **Callable `Policy` object from `tw.best()`.** *(Completed — see `CHANGELOG.md`.)*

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
