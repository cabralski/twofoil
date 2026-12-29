# Twofoil Engineering TODO & Roadmap

This document tracks concrete, fixable engineering gaps in the current `twofoil`
codebase, ways to hook the standalone ATG primitives into the compiler and
solver, the research-informed compiler/engine roadmap, and the user-facing
modeling and query API roadmap to make `twofoil` a fast, exact, zero-dependency
pure-Python compiler for querying every possible execution of a symbolic Python
program (with an eventual optional native execution core). Completed items are
tracked in [`CHANGELOG.md`](CHANGELOG.md).

---

## 1. Immediate Fixable Issues in the Current Codebase

### 1.1 Planner, Cost Model & Graph Ordering (`geometry.py`, `compiler.py`, `graph.py`)
- [ ] **Upgrade schedule cost objective to include total exponential work & expose execution stats (`v0.2`).**
  - *Current state:* `_simulate_peak_live()` scores `(peak_cut_bits, peak_live_vars, total_bit_rent)`,
    which breaks ties on peak cut by variable count and linear bit-rent rather
    than total exponential work. Runtime queries also do not report actual
    frontier statistics.
  - *Fix:* Score candidate schedules with
    $\operatorname{cost}(\pi) = (\max_t B_t,\; \log_2 \sum_t 2^{B_t},\; \sum_t B_t)$
    where $B_t = \sum_{v \in F_t} \log_2 |\mathcal{D}_v|$ (estimating peak dense
    state-space size, total computational work, and cumulative memory pressure).
    Add optional execution statistics (planning time, execution time, peak
    *actual* frontier entries, total expanded states, total merged states) and
    candidate-planner comparison output in `tw.plan()` / `tw.explain()`.
- [ ] **Add pre-trace automatic edge ordering in `twofoil.graph` (`tw.graph.order_edges`, `v0.3`).**
  - *Current state:* `graph.require_connected()` streams edges strictly in caller
    order, forcing examples like `examples/06_grid_network_reliability.py` to
    hand-craft column-sweep orders. Once the sequential `table()` partition chain
    is traced, its data dependencies lock in execution order so the generic
    compiler scheduler cannot reorder edges afterward.
  - *Fix:* Add `tw.graph.order_edges(edges, terminals=(src, dst), planner="auto", trials=64, seed=0)`
    to optimize edge order *before* calling `edge_choices()` / `require_connected()`.
    Score candidate edge orders using an **exact active-vertex frontier scorer**
    (active frontier vertex count including pinned terminals, Bell-number
    state-space bound $B_k$, and log-sum-exp total work) rather than generic
    compiler live-variable estimates. Use this as an isolated benchmark for
    Gaussian sweeps and local refinement.

### 1.2 Execution Engine, NTT/WHT & CRT Bottlenecks (`engine.py`, `ntt.py`, `forest.py`)
- [ ] **Make `run_crt_count()` actually choose the faster path (Python `int` vs CRT).**
  - *Current state:* `run_crt_count()` runs the entire Python `dict` frontier-DP
    loop $k$ separate times modulo 30-bit NTT primes even when the count fits in
    64–256 bits, where a single pass with Python's C-level arbitrary-precision
    `int` is $k\times$ faster.
  - *Fix:* Benchmark the crossover point in pure Python (likely >1,000-bit
    counts) and default to single-pass `ExactIntSemiring` below the crossover,
    reserving multi-prime CRT for huge bit-widths or the future Rust/C++ `u64`
    backend where fixed-width modular arithmetic actually wins.
- [ ] **Generalize `ntt_fastpath` beyond toy zero-constraint models.**
  - *Current state:* `_detect_ntt_fastpath()` returns `None` whenever *any*
    `require` or `weight` exists, or whenever an additive/XOR sum is part of a
    larger program.
  - *Fix:* Detect independent additive/XOR *sub-DAGs* inside constrained models
    (factoring out independent sub-trees via NTT/WHT before feeding the collapsed
    distribution into the main frontier DP), and support weighted/filtered unary
    distributions.
- [ ] **Generalize `forest.py` beyond treewidth-1 `count()`-only models.**
  - *Current state:* `plan_forest()` only runs for `count()` with no weights,
    no outputs, integer-only domains, and strictly acyclic pairwise constraints
    (any single cycle aborts and falls back to linear pathwidth sweep).
  - *Fix:* Extend message-passing tree contraction to `prob()`, `dist()`,
    `marginals()`, `sample()`, and weighted models first; then generalize from
    treewidth-1 forests to general bounded-treewidth sparse factor / tree
    decompositions (see Section 3, `v0.6`–`v0.7`).
- [ ] **Reduce per-state Python overhead in `run_forward` / `run_sample` / `run_marginals`.**
  - *Current state:* Every step allocates fresh Python tuples (`ext = state + (val,)`,
    `tuple(state[i] for i in keep_indices)`), rebuilds `vals = [...]` lists, and
    boxes `Fraction` objects even when integer weights + one final normalization
    would suffice.
  - *Fix:* Specialize inner loops by step arity (unary/binary ops, no-drop
    fastpath, single-drop fastpath), use exact integer masses with deferred
    normalization wherever weights are rational with common denominator, and
    compile `AFFINE_MOD` / `OP` chains into fused closures.
- [ ] **Fix `repeated_blocks` threshold (`len(step.live_in) <= 4`).**
  - *Current state:* `_count_sweep()` in `queries.py` only short-circuits to the
    linear reusable-transition path when `len(step.live_in) <= 4` (alongside
    `peak_cut_bits <= 20.0`).
  - *Fix:* Base eligibility on actual transition table size (domain product),
    not a hardcoded 4-variable cap.

---

## 2. Hooking Standalone ATG Primitives Into the Solver

Currently, the ATG math functions in `src/twofoil/geometry.py` and
`src/twofoil/abelian.py` (`rank_lower_bound`, `abelian_cut_rank`,
`matroid_capacity`, `half_perimeter`, `gaussian_cut_integral`,
`shared_index_cost`) are **standalone calculator functions** — none of them are
hooked into the actual compiler or execution engine.

Below are concrete, realistic ways to wire them into the solver (without
pretending they break exponential treewidth bounds):

- [ ] **Hook `abelian_cut_rank` (Theorem A.1 / Forney–Trott) into the variable-ordering planner.**
  - *How:* When a model contains a linear/XOR constraint subsystem $Hx = b$, the
    current abelian pass picks an elimination order by divisor/weight/index.
    Instead, use `abelian_cut_rank(H, prefix, mod)` as an exact trellis-width
    objective to order variables (greedy min-cut-rank or local swap search in
    `optimizer.py`) *before* running `successive_digits()`, minimizing the exact
    state-space size across every cut of the linear sub-network.
  - *Bonus:* Use `abelian_cut_rank` to detect zero-cut-rank (decoupled) blocks
    and split the linear system into independent connected components.

- [ ] **Hook `half_perimeter` & `shared_index_cost` (ATG §1–2) into contraction planning & index slicing.**
  - *How:* Instead of merely printing `perimeter_lower_bound` in `plan.summary()`,
    use per-hyperedge `half_perimeter(pts) * log2(d)` as:
    1. A **local-search / refinement objective** inside `optimizer.py` when
       optimizing node placements, hypergraph partitions, and contraction trees.
    2. A **slicing variable selector** (for `v0.5` exact memory-bounded slicing):
       variables whose removal yields the largest drop in `half_perimeter * log2(d)`
       across high-perimeter hyperedges are the best candidates to slice on when
       a frontier exceeds RAM.
    3. A **pre-flight intractability / cost estimator** inside `explain()` and
       solver dispatch, warning when geometric cut cost already proves a linear
       sweep cannot fit in memory.

- [ ] **Hook `rank_lower_bound` (ATG Theorem 2.1) into an optional approximate / modular solver mode.**
  - *How:* Twofoil's default backends are 100% exact, so Theorem 2.1 has nowhere
    to act yet. Once optional approximate tensor-network contraction (SVD /
    CT-bMPS bond-dimension truncation or quantized fixed-point contraction) is
    added:
    1. Use `rank_lower_bound(cut_rank, eps, frac_bits, mod_bits)` **before
       running SVD truncation** at a cut to test whether a requested tolerance
       `eps` and fixed-point precision `frac_bits` can even compress the cut
       meaningfully — if the lower bound is already $\approx \text{cut\_rank}$,
       skip expensive SVD and either keep the cut exact or switch to slicing /
       Monte Carlo.
    2. Use it in precision-budgeting for quantized / modular-arithmetic backends
       (choosing `mod_bits` and `frac_bits` without silently collapsing rank).

- [ ] **Hook `matroid_capacity` (ATG Appendix B, Theorem B.1) into graph/determinantal subproblem detection.**
  - *How:* For graph reliability (`twofoil.graph`), spanning-tree / Kirchhoff
    determinantal constraints, and linear-independence constraints:
    1. Use `matroid_capacity` inside `explain()` / planner diagnostics to
       estimate the intrinsic planar capacity of a graph/matroid constraint
       before attempting exact frontier contraction (e.g., flagging immediately
       why a $15 \times 15$ grid's spanning-tree / connectivity frontier will
       explode).
    2. Where a model reduces to pure spanning-tree counting / weighted
       all-terminal reliability (or Kirchhoff minors), detect the linear-algebraic
       structure and dispatch to an exact **Matrix-Tree / determinant fastpath**
       instead of exponential frontier DP.

---

## 3. Research-Informed Engineering Roadmap

Preserving Twofoil's **exact, zero-dependency, pure-Python 3.10+** philosophy,
the highest-leverage path builds on three core research directions — first
making Twofoil a much stronger **frontier-DP compiler**, then generalizing it
into an **exact tensor-network compiler** where linear frontier DP is one
execution strategy among several:

| Milestone | Focus | Primary Research Inspiration | Preserves Exactness |
| --- | --- | --- | --- |
| **v0.2** | Work-aware cost model ($\log_2 \sum_t 2^{B_t}$), execution stats, plan diagnostics | Compiler engineering | Yes |
| **v0.3** | Gaussian sweep planner (`gaussian.py`) & `tw.graph.order_edges()` | Gaspers — *Gaussian Sweeps* (`arXiv:2611.05146`) | Yes |
| **v0.4** | Time-budgeted linear-order optimizer (`optimizer.py`) | *ArcTN* (`arXiv:2610.31554`) | Yes |
| **v0.5** | Exact memory-bounded index slicing (`slicing="auto"`) | *ArcTN* (`arXiv:2610.31554`) | Yes |
| **v0.6** | Sparse factors & min-fill variable elimination (`factors.py`, `decomposition.py`) | Peterseim & Lopuhaä-Zwakenberg (`arXiv:2604.25321`) | Yes |
| **v0.7** | General tree-decomposition execution (`treecompiler.py`, `treeengine.py`) | *String Diagram Algebraisation* (`arXiv:2604.25321`) | Yes |
| **v0.8** | Exact structural frontier compression & preprocessing | *CT-bMPS* insight (`arXiv:2610.06574`), exact only | Yes |
| **v1.0** | Unified automatic planner & backend selection (`backend="auto"`) | Combined | Yes |
| **Post-1.0** | Optional Rust/C++ core, knowledge compilation (BDD/SDD/d-DNNF), opt-in approximate modes | `Dice`/`d4`, `cotengra`, ATG Thm 2.1 | Core exact; approx opt-in |

### Phase 1 (`v0.2`–`v0.4`): Smarter Linear-Order Planning
- [ ] **`v0.2` — Work-aware cost model & runtime diagnostics.**
  - Complete the `_simulate_peak_live()` total-work upgrade
    $(\max_t B_t,\; \log_2 \sum_t 2^{B_t},\; \sum_t B_t)$ and runtime execution
    statistics from §1.1 (building on the $O(L + n)$ difference-array
    `_cut_profile()` and DAG bit-bound propagation already landed in `v0.1`).
- [ ] **`v0.3` — Gaussian Sweep planner (`src/twofoil/gaussian.py`, inspired by `arXiv:2611.05146`) & `tw.graph.order_edges()`.**
  - Generate correlated neighborhood Gaussian labels over the DAG/hypergraph
    primal adjacency graph across multiple random trials (`trials`, `radius`,
    `seed`), sorting vertices in forward and reverse directions and feeding
    candidates into `compile_program()`'s existing multi-start comparator
    (preserving causal `DECIDE` order restrictions, with zero changes to
    `engine.py`).
  - Expose planner controls on `tw.plan(prog, planner="auto" | "gaussian" | "geometric" | ..., trials=64, radius=3, seed=...)`.
  - Ship a clean Gaussian-sweep-inspired heuristic first to benchmark on sparse
    graphs and `tw.graph.order_edges()`; note that claiming the paper's
    theoretical pathwidth bounds on max-degree 3/4 graphs requires implementing
    its optimized shell coefficients rather than simple exponential decay.
- [ ] **`v0.4` — ArcTN-inspired linear-order optimizer (`src/twofoil/optimizer.py`, inspired by `arXiv:2610.31554`).**
  - Add time-budgeted planner tiers: `planner="light"`, `planner="heavy"`, and
    `planner="auto"` with `planning_budget_ms=...`.
  - Implement linear-order optimization passes driven by the $O(L + n)$
    difference-array cut/work scorer (and verified on the full schedule
    simulator):
    - **Randomized greedy construction** (diverse starting orders)
    - **Adjacent swaps**, **vertex relocation**, and **block reversal** (local refinement)
    - **Simulated annealing** and **parallel tempering** with adaptive stopping
    - **Exact small-window permutation optimization** over short subsequences

### Phase 2 (`v0.5`–`v1.0`): Slicing, Tree Decompositions & Exact Structural Compression
- [ ] **`v0.5` — Exact memory-bounded index slicing (ArcTN-inspired).**
  - When a plan exceeds `max_frontier_states` or `memory_budget_mb` (with
    `slicing="auto"`), select high-impact branching variables $x$ (guided by
    `peak_bottleneck_vars()` and ATG `half_perimeter * log2(d)`) and evaluate
    $$Z = \sum_{a \in \mathcal{D}_x} w_x(a)\, Z_{x = a}$$
    trading runtime for bounded RAM without losing exactness (and naturally
    parallelizable across CPU cores).
  - Preserve original weights and normalization, **recompile the residual
    schedule after conditioning** (since fixing $x$ unlocks constant
    propagation, Abelian elimination, and narrower sweeps), and estimate real
    Python object memory rather than treating raw state count as a strict RAM
    guarantee.
- [ ] **`v0.6`–`v0.7` — String Diagram Algebraisation & tree-decomposition backend (`arXiv:2604.25321`).**
  - Break free of the linear pathwidth ceiling (e.g., balanced binary trees have
    treewidth $1$ but pathwidth $\Theta(\log n)$) by evaluating independent
    regions hierarchically and joining them on small separators:
    - `src/twofoil/factors.py` — sparse `Factor(scope, entries)` supporting
      `multiply`, `eliminate`, `restrict`, and `project` over any Twofoil
      semiring.
    - `src/twofoil/decomposition.py` — min-fill / min-degree tree decompositions
      in pure Python, plus optional pluggable adapters for **FlowCutter**,
      **KaHyPar**, and **`cotengra`**-style hypergraph partitioning.
    - `src/twofoil/treecompiler.py` & `src/twofoil/treeengine.py` — compile
      traced programs into contraction trees and execute joins/eliminations.
  - Roll out incrementally:
    1. `v0.6`: Sparse factors + standard min-fill variable elimination and joins
       (`backend="tree"` for `count()`, `prob()`, `dist()`, `gf()`).
    2. `v0.7`: General tree-decomposition / junction-tree execution (superseding
       the treewidth-1-only `forest.py`).
  - *Semantic guardrails:* Keep `best()` on the causal frontier backend
    initially (interchanging $\max$ and $\sum$ can alter decision semantics),
    and implement backward messages before enabling exact `sample()` /
    `marginals()` on tree decompositions.
- [ ] **`v0.8` — Exact structural frontier compression (inspired by CT-bMPS, `arXiv:2610.06574`, exact only) & preprocessing.**
  - Adopt the core boundary-compression insight (*optimize the frontier's
    representation, not just its variable count*) without giving up exactness:
    - **Dynamic sparse factorization into independent components:** detect and
      maintain factored frontiers $F(a,b,c,d) = G(a,b)\,H(c,d)$ instead of
      materializing Cartesian products of independent live variable groups
      (complementing `bypass_wires` and tree execution).
    - **Exact structural sharing:** hash-consing identical substructures,
      reduced/multi-terminal decision diagrams (BDD/MTBDD/SDD), and automaton
      minimization for streaming `table()` / DFA transitions.
  - Add preprocessing before contraction: unit propagation, domain-arc
    consistency (AC-3 / GAC), equivalence merging, and dynamic
    connected-component splitting (`SharpSAT-TD`, `Ganak`, `d4`).
- [ ] **`v1.0` — Unified automatic planner & backend selection.**
  - Support `tw.plan(prog, backend="auto", planner="auto")` that evaluates
    candidate frontier planners (trace, geometric, Gaussian, optimized) and tree
    decomposition side-by-side, displaying estimated cut bits, peak states, and
    exact arithmetic mode in a single diagnostic summary and automatically
    selecting the best exact backend.

### Phase 3 (Native Execution Engine — Optional Rust / C++ Backend)
- [ ] **Rewrite the hot execution core in Rust (exposed via `PyO3` / `maturin`, keeping pure-Python fallback).**
  - Replace Python `dict[tuple, Fraction]` with flat contiguous arenas,
    bit-packed integer state keys (`u64` / `u128` / small-vec), Robin-Hood /
    SwissTable hash maps (`hashbrown`), or sorted radix-merged dense arrays.
  - Expected speedup: **100×–1,000×** wall-time reduction and **10×–30×** lower
    memory per frontier state.
- [ ] **SIMD / multi-threaded execution & native fixed-width modular CRT:**
  - In Rust with native `u64` / `u128` arithmetic, multi-prime CRT (`ModP`)
    actually becomes massively faster than big-integer arithmetic and
    parallelizes cleanly across primes and sliced subproblems with `rayon`.
- [ ] **Dense tensor-contraction backend option:**
  - For dense low-arity sub-networks, emit flat multidimensional arrays and
    contract via BLAS / `faer` / optional GPU (`cuTensorNet` / `wgpu` / PyTorch)
    instead of sparse hash tables.

### Phase 4 (Compilation Targets, Opt-In Approximate Modes & Honest Benchmarking)
- [ ] **Knowledge-compilation backend (BDD / SDD / d-DNNF):**
  - Follow the `Dice` / `d4` architecture: compile discrete probabilistic
    programs into canonical decision diagrams (BDD/SDD) or d-DNNF circuits so
    repeated queries (`marginals`, `sample`, `leakage`, sensitivity analysis)
    run in linear time in circuit size without re-running DP from scratch.
- [ ] **Opt-in approximate contraction & hybrid inference for high-treewidth models:**
  - Keep default execution strictly exact. Provide an opt-in **MPS / CT-bMPS /
    SVD truncation** backend (gated by ATG Theorem 2.1 `rank_lower_bound`) for
    continuous/probability queries where controlled approximation error is
    acceptable.
  - Add **importance sampling / SMC / collapsed Gibbs** guided by exact
    elimination of low-treewidth sub-components (Rao–Blackwellized inference).
- [ ] **Continuous benchmark suite across standard examples, `hard/` brickwalls & external solvers:**
  - Benchmark every milestone on Nonogram, Minesweeper, constrained-string,
    partition-function, and graph-reliability examples plus `hard/`
    (`01_nonogram_25x25`, `02_random_3sat_100`, `03_cipher_64bit`,
    `04_grid_reliability_15x15`) alongside **OR-Tools CP-SAT**,
    **SharpSAT-TD / d4**, **cotengra**, and **Dice**.
  - Measure and track: planning time, execution time, **peak actual frontier
    entries** (distinct from estimated width), total expanded states, total
    merged states, peak RSS, and exact agreement with the existing backend and
    exhaustive reference interpreter.
  - Never claim speedups against naive brute-force enumeration alone; publish
    exact treewidth and memory limits honestly.

---

## 4. User-Facing API, Modeling Language & Query Layer

*Positioning: "Write a simulation. Query every possible universe."*

Twofoil already ships core primitives (`marginals()`, `solutions()`, `solve()`,
`minimize()`, `maximize()`, `expect()`, `variance()`, `cdf()`, `quantile()`,
`entropy()`, `joint()`, `explain()`, exact integer-ticket rational `sample()`,
and `FrontierTooWideError` guards). The items below capture the highest-leverage
API and modeling additions that expose the frontier-DP and semiring engine
without forcing users to think in tensor networks, while keeping `twofoil.__init__`
small and zero-dependency.

### 4.1 Core Modeling & Query Experience (Highest Priority)

- [ ] **First-class mapping-compatible `Distribution` object & structured `dict` outputs.**
  - *Current state:* `tw.dist()` returns a plain `dict[Any, Fraction | float]`
    (so users manually sum tails or re-run queries), and `_extract_output()` in
    `ir.py` supports tuples and lists (packing lists into hashable tuples) but
    not `dict` return values.
  - *Design:* Return a `Mapping`-compatible `Distribution` object from `dist()`
    (preserving `d[x]`, `.items()`, `.values()`, `dict(d)` compatibility) with:
    - Summaries: `.mean()`, `.variance()`, `.std()`, `.median()`, `.mode()`,
      `.quantile(q)`, `.entropy()`, `.support()`.
    - Event & tail queries: `.at_least(x)`, `.at_most(x)`, `.between(lo, hi)`,
      `.cdf(x)`, `.chance(pred)`, `.expect(fn)`, `.top(k)`.
    - Transforms: `.map(fn)`, `.given(pred)` (renormalized conditional view).
    - Zero-dependency presentation: clean ASCII bar-chart `__str__()` (exact
      fractions, percentages, and summary stats) plus `_repr_html_()` inline
      HTML/SVG for notebooks.
  - Extend `_extract_output()` / `_reconstruct_output()` to handle `dict`
    outputs via immutable internal keys so structured return values work
    consistently across `dist()`, `sample()`, and `best()`.

- [ ] **`@tw.model` — First-class, composable, lazily-compiled models.**
  - *Current state:* Parameterized models require zero-argument closures, and
    each query retraces and recompiles from scratch.
  - *Design:* Add an optional `@tw.model` decorator while keeping the existing
    functional API (`tw.dist(fn)`, `tw.count(fn)`, ...) completely intact:
    - **Outside a trace:** calling `dice(100)` returns a reusable `Model` object
      exposing fluent query methods (`.count()`, `.mass()`, `.dist()`,
      `.mean()`, `.variance()`, `.sample(n)`, `.marginals()`, `.explain()`,
      `.plan()`, etc.) with lazy tracing and caching of compatible
      `CompiledPlan`s.
    - **Inside an active trace (`_ACTIVE_BUILDER` set):** calling `dice(3, 6)`
      inlines its symbolic computation directly so models compose naturally.
    - **Exactness clarity:** separate unweighted satisfying-assignment count
      (`count()`) from unnormalized weighted sum (`mass()`), and default to
      exact `Fraction` results on the new `Model` API (with `exact=False` for
      floats) without breaking existing functional defaults.

- [ ] **Symbolic query algebra: `.given()`, `.select()`, `.chance()`, `.expect()`.**
  - *Current state:* Conditioning or transforming outputs requires writing a
    new wrapper function, and `prob()` computes constraint-satisfaction
    probability rather than the probability of a predicate on the output.
  - *Design:* Implement `.given(pred)`, `.select(fn)`, `.chance(pred)`, and
    `.expect(fn)` directly on the **symbolic IR** (extending the traced DAG with
    `require` / projection nodes), never by materializing the joint distribution
    and post-filtering.
  - Keep `chance(pred)` cleanly distinct from `prob()`: `chance()` computes
    $P(\text{pred}(\text{output}) \mid \text{model constraints})$ while `prob()`
    remains the probability that all `require(...)` constraints hold.

- [ ] **Ergonomic modeling primitives & `@tw.lift`.**
  - *Design:* Add concise exact-by-default random-variable helpers —
    `tw.die(sides)`, `tw.randint(lo, hi)`, `tw.categorical(mapping)`,
    `tw.iid(n, fn)`, and rational shorthand `tw.flip(1, 3)` for
    `Fraction(1, 3)` — plus everyday symbolic ops (`tw.case(...)`,
    `tw.switch(...)`, `tw.minimum`, `tw.maximum`, `tw.abs`, `tw.clip`,
    `tw.all`, `tw.any`, `tw.isin`, `tw.between`, `tw.implies`, and matching
    `Expr` helper methods).
  - Add `@tw.lift` (with optional `domain_size` / `domain_bits` annotations)
    wrapping `tw.table()` so pure Python functions evaluate concretely outside
    tracing and emit `CALL` nodes when given symbolic `Expr` arguments.

### 4.2 High-Leverage Exact Analysis & Verification Primitives

- [ ] **`tw.forced()`, `tw.domains()`, and `tw.check()` — Deduction & exhaustive property verification.**
  - *Design:*
    - **`forced()` / `domains()` / `possible()` / `always()` / `never()`:**
      Extract exact feasible value sets and forced constants (`None` when
      multiple values survive) directly from the shared forward-backward
      reachability graph (no enumeration), matching choice names or output
      structure.
    - **`check(prop)`:** Exhaustive property testing over finite state spaces,
      returning a `CheckReport(holds, counterexample, violations, violation_probability)`.
      Use eager-pruning DFS on `~prop` for fast counterexample witnesses and
      exact counting/probability for violation metrics.

- [ ] **Structured `tw.marginals()` & `tw.sensitivity()` (exact what-if analysis).**
  - *Current state:* `tw.marginals()` already runs a single shared
    forward-backward pass in `engine.py`, but returns only flat
    `dict[choice_name, dict[val, prob]]`.
  - *Design:*
    - Extend `marginals()` to also project onto structured model outputs
      (tuples, lists/grids, dicts — including derived expressions) and support
      convenience value extraction (e.g., `value=1` for binary grids).
    - Add `tw.sensitivity()` computing exact marginal sensitivities for
      independent Bernoulli parameters from the shared forward-backward graph:
      $$\frac{\partial P(E)}{\partial p_i} = P(E \mid X_i = 1) - P(E \mid X_i = 0)$$
      along with exact single-parameter `what_if(var=new_p)` (exploiting
      multilinearity/affineness in each $p_i$) and ranked influence tables.

- [ ] **First-class `Solutions` view with exact `rank()` / `unrank()` (`nth(k)`) & without-replacement sampling.**
  - *Current state:* `tw.solutions()` returns a raw DFS `Iterator[dict[str, Any]]`
    without random access, existence/uniqueness helpers, or without-replacement
    sampling.
  - *Design:* Provide a solution-set interface supporting `.exists()`,
    `.unique()`, `.first()`, `.count()`, `.take(k)`, and exact combinatorial
    **random access** (`.nth(k)` / `.unrank(k)` / `.rank(assignment)`):
    - Using backward exact integer completion counts from `_partition()`, jump
      directly to the $k$-th satisfying assignment (e.g., $k = 10^{30}$) in
      $O(\text{steps} \cdot |\mathcal{D}|)$ without enumerating earlier
      solutions, using a canonical trace-order indexing independent of planner
      order.
    - Build exact `sample(k, replace=False)` on top of distinct random ranks
      (for unweighted spaces) or sequential exclusion.

- [ ] **`tw.mark()` — Query-independent additive statistics (invisible generating functions).**
  - *Current state:* Tracking combinatorial statistics requires manual
    `symbol()`, `weight()`, and `table(Poly.var, ...)` plumbing; meanwhile,
    `moments()` in `queries.py` currently materializes `dist()` before
    evaluating `DualSemiring`.
  - *Design:* Add `tw.mark(name, expr)` as an IR-level additive statistic
    annotation lowered per query:
    - Ignored by `count()` (zero frontier overhead).
    - Lowered to `PolySemiring` for `gf()`.
    - Lowered directly to first/second-order `DualSemiring` inside
      `run_forward()` for `mean()`, `variance()`, and `covariance()` without
      materializing the full distribution.
    - Lowered to sparse integer distribution for `histogram(name)` or tropical
      accumulation for `min()` / `max()`.

### 4.3 Optimization, Policies & Specialized Lowering

- [ ] **Expose callable `Policy` from `tw.best()` & upgrade `minimize()` / `maximize()`.**
  - *Current state:* `run_expectimax()` in `engine.py` already builds the full
    backward state-action `policies` table, then discards all but one witness
    trajectory in `BestResult.decisions`. `minimize()` / `maximize()` return a
    single witness `Optimum`.
  - *Design:*
    - Support optional `state={...}` naming on `tw.decide(...)` and expose
      `result.policy` on `BestResult` with `.action(name, **state)`,
      `.table()`, `.sample(n)`, and `.dist()` (validating that named state
      determines the decision context).
    - Add `optimal_count` (via a `MaxCount` / `(extreme, multiplicity)`
      semiring), uniform `sample(k)` over all optimal assignments, and
      `topk(k)` for `minimize()` / `maximize()`.

- [ ] **First-class constraints DSL (`twofoil.constraints`) with specialized streaming lowering.**
  - *Current state:* `grid.require_runs()` demonstrates specialized streaming
    automata with feasibility pruning, but general combinatorial constraints
    must be hand-encoded and often create wide frontiers.
  - *Design:* Add `twofoil.constraints` (`all_different`, `exactly(k, xs)`,
    `at_most(k, xs)`, `at_least(k, xs)`, `one_of`, `increasing`,
    `non_decreasing`, `no_adjacent`, `sum_equals`) backed by specialized
    compact-state lowering (bounded/saturating counters with remaining-capacity
    pruning, used-value bitsets, 1-state previous-value / no-adjacent latches,
    and general streaming DFAs).

- [ ] **`tw.scan()` / `tw.iterate()` with repeated-operator & transfer-matrix acceleration.**
  - *Design:* Expose explicit state-evolution loops (`tw.scan(step, initial, steps=n)`,
    `tw.fold(fn, initial, xs)`, `tw.until(fn, initial, stop=pred, max_steps=...)`)
    so users express Markov/DP structure directly without unrolling huge Python
    loops.
  - *Backend payoff:* Generalize `repeated_blocks()` to detect stationary
    finite-state transition operators and compile them to **transfer-matrix
    exponentiation** ($M^n$ via repeated squaring over exact integers, `ModP`,
    or `Fraction`), enabling $n = 10^9$ exact counts/distributions on bounded
    state spaces.

### 4.4 Diagnostics, Debugging & Extensibility

- [ ] **Actionable `explain()`, step-by-step `tw.profile()`, and `tw.why()` (UNSAT core debugging).**
  - *Design:*
    - Upgrade `explain()` with source-line attribution for the peak frontier
      and concrete modeling suggestions (e.g., returning every choice prevents
      merging; use `marginals()` or `count()`).
    - Add `tw.profile()` reporting measured per-step execution statistics
      (states in, states out, merged states, wall time), sharing instrumentation
      with the `v0.2` execution stats in §1.1.
    - Support `name=` on `tw.require(cond, name=...)` and add `tw.why()` /
      `unsat_core()` / `redundant_constraints()` using a deletion-based
      irreducible conflict finder over fast feasibility checks.

- [ ] **Public custom semiring API (`tw.evaluate()` + `twofoil.algebra`) & namespace discipline.**
  - *Current state:* `run_forward()` already accepts any `Semiring` protocol
    object, and several semirings are exported flat in `twofoil.__init__`,
    without a high-level `evaluate()` entry point or combinators.
  - *Design:* Expose `tw.evaluate(model, semiring=...)` and a clean
    `twofoil.algebra` submodule with built-in semirings (`Boolean`, `MinPlus`,
    `MaxPlus`, `MaxCount`, `LogSumExp`, `TruncatedPolynomial`) and
    `product(...)` semirings for single-pass multi-aggregate evaluation.
  - Keep `twofoil.__init__` focused on core modeling primitives and flagship
    query verbs, organizing advanced/domain APIs into submodules (`constraints`,
    `grid`, `graph`, `regex`, `bits`, `algebra`, `geometry`).
