# Twofoil Engineering TODO & Roadmap

This document tracks concrete, fixable engineering gaps in the current `twofoil`
codebase, ways to hook the standalone ATG primitives into the compiler and
solver, the research-informed compiler/engine roadmap, and the user-facing
modeling and query API roadmap to make `twofoil` a fast, exact, zero-dependency
pure-Python compiler for querying every possible execution of a symbolic Python
program with an optional Rust execution core. Completed items are
tracked in [`CHANGELOG.md`](CHANGELOG.md).

---

## 1. Immediate Fixable Issues in the Current Codebase

### 1.1 Planner, Cost Model & Graph Ordering (`geometry.py`, `compiler.py`, `graph.py`)
- [x] **Upgrade schedule cost objective to include total exponential work & expose execution stats (`v0.2`).**
  - *Completed:* `_simulate_peak_live()`, `_compute_liveness_and_bypass()`, and `_cut_profile()` now score
    $\operatorname{cost}(\pi) = (\max_t B_t,\; \log_2 \sum_t 2^{B_t},\; \sum_t B_t)$ via `log2_sum_exp2()`.
    Added `PlannerCandidate` comparisons in `tw.plan()` / `tw.explain()`, and optional `ExecutionStats`
    (`return_stats=True`) across frontier-DP, bypass, forest, repeated-blocks, and NTT/WHT queries.
- [x] **Add pre-trace automatic edge ordering in `twofoil.graph` (`tw.graph.order_edges`, `v0.3`).**
  - *Completed:* Added `tw.graph.order_edges(edges, terminals=..., planner="auto", trials=64, seed=0)`
    and `tw.graph.score_edge_order()` (`EdgeOrderScore`) using an exact active-vertex Bell-number
    frontier scorer with greedy, 2D spectral, correlated `gaussian_sweep_orders()`, and local refinement.

### 1.2 Execution Engine, NTT/WHT & CRT Bottlenecks (`engine.py`, `ntt.py`, `forest.py`)
- [x] **Make `run_crt_count()` actually choose the faster path (Python `int` vs CRT).**
  - *Completed:* Benchmarked pure-Python `ExactIntSemiring` vs multi-prime `ModPSemiring` + CRT from 50 to 65,536 bits (single-pass CPython `int` is 2×–1,000× faster across all practical bit-widths). Added `should_use_crt()` and defaulted `count()` / `run_crt_count()` to `use_crt="auto"` (single-pass `ExactIntSemiring` in pure Python, keeping explicit `use_crt=True` for multi-prime CRT and future native `u64` backends). Updated `explain()` accordingly.
- [x] **Generalize `ntt_fastpath` beyond toy zero-constraint models.**
  - *Completed:* Added `NttSubdagFold` and `_collapse_ntt_subdags()` in `compiler.py` (with lazy `NTT_FOLD` materialization via `eval_ntt_fold()` in `engine.py`), factoring independent `ADD` / `XOR` sub-DAGs (including unary-filtered/weighted choices, shifted/negative additive domains, constant offsets, and residual operands) inside constrained/weighted models while preserving exact `prob()` priors and `sample()` output dependencies.
- [x] **Add verified ~256-bit Proth primes and tiered NTT/CRT prime selection (`ntt.py`).**
  - *Completed:* Added `WIDE_NTT_PRIMES` (8 deterministically verified ~256-bit Proth primes $p = k \cdot 2^m + 1$ with $m \ge 256$, covering counts up to ~$2^{2118}$) while keeping `NTT_PRIMES` 32-bit clean. Updated `select_ntt_primes()` to use 1–4 30-bit primes up to ~115 bits, then switch to `WIDE_NTT_PRIMES` with cached deterministic Proth extension (`_is_proth_prime` / `_find_proth_primitive_root`) beyond ~2,118 bits (4×–5.6× faster large-count NTT convolutions, zero regression on small counts).
- [x] **Generalize `forest.py` beyond treewidth-1 `count()`-only models.**
  - *Completed:* Extended `plan_forest()` and sum-product tree contraction to weighted models (choice weights and 0/1/2-variable `weight()` expressions, rational and signed weights), arbitrary hashable domains, and division-free two-pass belief propagation / ancestral sampling across `count()`, `prob()`, `dist()`, `marginals()`, and `sample()` (general bounded-treewidth factor/tree decompositions remain tracked in Section 3, `v0.6`–`v0.7`).
- [x] **Reduce per-state Python overhead in `run_forward` / `run_sample` / `run_marginals`.**
  - *Completed:* Added compiled step evaluators (`_compile_op_eval()`), compiled key projectors (`_compile_keep_append()` / `_compile_keep_no_append()`), fused deterministic non-`CALL` `OP`+`REQUIRE` chains (`_FusedDetChain`), exact integer-scaled deferred normalization (`_prepare_scaled_int_masses()` / `_NonNegIntSemiring`) across `prob()`, `dist()`, `marginals()`, and `sample()`, semiring-specialized inner loops, and lazily cached `bisect_right` integer-ticket sampling (3.1×–5.9× execution speedups on grid, 3-SAT, and network-reliability benchmarks).
- [x] **Fix `repeated_blocks` threshold (`len(step.live_in) <= 4`).**
  - *Completed:* Replaced the hardcoded 4-variable cap in `_count_sweep()` with `_repeated_blocks_eligible()` based on estimated transition-table size (`live_in_bits + action_bits <= 10.0`, `peak_cut_bits <= 12.0`), allowing compact multi-variable binary windows to use linear repeated blocks while keeping wide domains on the geometric planner, and guarded `block.limit >= 1` in `repeated_blocks()`.

---

## 2. Hooking Standalone ATG Primitives Into the Solver

All four ATG math primitives in `src/twofoil/geometry.py` and
`src/twofoil/abelian.py` (`abelian_cut_rank`, `half_perimeter` /
`shared_index_cost`, `rank_lower_bound`, and `matroid_capacity`) are now wired
directly into the compiler, planner, execution engine, graph module, and
`explain()` diagnostics:

- [x] **Hook `abelian_cut_rank` (Theorem A.1 / Forney–Trott) into the variable-ordering planner.**
  - *Completed:* Added `abelian_cut_profile()`, `abelian_decoupled_blocks()` (syntactic + prime-field RREF exact zero-cut-rank block splitting), and `abelian_trellis_order()` (`AbelianOrderResult`, greedy min-`abelian_cut_rank` + exact adjacent-swap local search) in `abelian.py`. Wired into `_apply_abelian_coset_pass()` before `successive_digits()` (preserving unit pivots and weighted-choice priorities) and into `compile_program()` as the `"abelian_trellis"` planner candidate, with `CompiledPlan.abelian_blocks`, `CompiledPlan.abelian_peak_cut_rank`, and `explain()` diagnostics.

- [x] **Hook `half_perimeter` & `shared_index_cost` (ATG §1–2) into contraction planning & index slicing.**
  - *Completed:* Added `refine_embedding_perimeter()` (swap-based 2D placement local search minimizing exact `shared_index_cost` via `half_perimeter`), `refine_order_local()` (linear contraction-order refinement minimizing `(peak, work, 1D half-perimeter bit rent)`), `geometric_cut_lower_bound()` (scale-invariant Cauchy–Crofton cut estimate $(2/\pi) w(Y) / \operatorname{diam}(P)$), and `select_slicing_variables()` (`SlicingCandidate`, ranking variables by exact `half_perimeter * log2(d)` drop). Wired into `geometric_sweep_order()`, `compile_program()` (`"perimeter_refined"` candidate, `CompiledPlan.geometric_cut_bits`, `CompiledPlan.slicing_candidates`), `explain()` pre-flight geometric warnings and slicing suggestions, and exact residual-recompiled index slicing (`slicing="auto"` / `slice_vars=...`) across `count()`, `prob()`, and `dist()`.

- [x] **Hook `rank_lower_bound` (ATG Theorem 2.1) into an optional approximate / modular solver mode.**
  - *Completed:* Added `assess_cut_compression()` (`CompressionAssessment`) and `budget_precision()` (`PrecisionBudget`) in `geometry.py`, plus opt-in approximate / quantized / SVD-truncated frontier contraction (`run_approx_forward()`, `ApproxResult`, `CutCompressionEvent` in `engine.py`; `approx_count()`, `approx_prob()`, `approx_dist()` in `queries.py`) keeping all default backends 100% exact. Calls `rank_lower_bound` before pure-Python Jacobi SVD truncation at wide cuts (skipping SVD whenever Theorem 2.1 proves incompressibility), supports fixed-point `frac_bits` quantization and `mod_bits` wraparound budgeting, and exposes optional `explain(..., eps=..., frac_bits=..., mod_bits=...)` compressibility diagnostics.

- [x] **Hook `matroid_capacity` (ATG Appendix B, Theorem B.1) into graph/determinantal subproblem detection.**
  - *Completed:* Added `graphic_matroid_capacity()` in `geometry.py`, `GraphConstraintSpec` structural annotations in `ir.py`, and `require_spanning_tree()`, `diagnose_graph_constraint()`, `plan_matrix_tree()`, `matrix_tree_count()`, `matrix_tree_prob()`, and `matrix_tree_marginals()` in `graph.py`. `explain()` now computes ATG Theorem B.1 graphic matroid capacity and active-vertex Bell bounds for `require_connected()` / `require_spanning_tree()` models, and pure spanning-tree `count()`, `prob()`, and `marginals()` queries automatically dispatch to an exact $O(|V|^3)$ Kirchhoff Matrix-Tree Bareiss determinant / effective-resistance fastpath (solving a $15 \times 15$ grid's exact 103-digit spanning-tree count in ~0.16 s).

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
- [x] **`v0.2` — Work-aware cost model & runtime diagnostics.**
  - *Completed:* Upgraded `_simulate_peak_live()` to
    $(\max_t B_t,\; \log_2 \sum_t 2^{B_t},\; \sum_t B_t)$, added
    candidate-planner comparison diagnostics in `plan()` / `explain()`, and
    optional `ExecutionStats` (`return_stats=True`) across queries.
- [x] **`v0.3` — Gaussian Sweep planner (`src/twofoil/gaussian.py`, inspired by `arXiv:2611.05146`) & `tw.graph.order_edges()`.**
  - *Completed:* Implemented `src/twofoil/gaussian.py` (`GaussianSweepResult`,
    `critical_decay_shell_weights()`, `gaussian_sweep_order()`,
    `gaussian_sweep_orders()`, `build_primal_adjacency()`) with Gaspers
    Definition 5.2 & Remark 5.3 exact padded critical-decay labels
    $(p - 1)^{-d/2} / \sigma_v$ and irregular mixed path-product labels
    $P(v, w)^{-1/2} / \sigma_v$ (`q(x) = max(2, d(x) - 1)`), plus weighted
    hypergraph diffusion across disconnected components, sorting forward and
    reverse directions and feeding top candidates into `compile_program()`'s
    multi-start comparator (preserving causal `DECIDE` order with zero changes
    to `engine.py`). Exposed `planner="auto" | "gaussian" | "geometric" | ...`,
    `trials`, `radius`, and `seed` across `tw.plan()`, `tw.explain()`,
    `tw.count()`, `tw.prob()`, `tw.dist()`, and `tw.graph.order_edges()`.
- [x] **`v0.4` — ArcTN-inspired linear-order optimizer (`src/twofoil/optimizer.py`, inspired by `arXiv:2610.31554`).**
  - *Completed:* Implemented `src/twofoil/optimizer.py` (`OptimizationResult`,
    `optimize_linear_order()`, `randomized_greedy_order()`,
    `local_refine_order()`, `exact_window_optimize()`,
    `simulated_annealing_order()`, `parallel_tempering_order()`) with
    time-budgeted `planner="light"`, `planner="heavy"`, and `planner="auto"`
    (`planning_budget_ms=...`) tiers driven by $O(L + n)$ difference-array
    hyperedge-cut and live-variable vertex-frontier scorers (verified on the
    full DAG schedule simulator), combining randomized greedy construction,
    $O(\text{deg})$ exact adjacent swaps, bottleneck vertex relocation, block
    reversals, simulated annealing & parallel tempering with adaptive stopping,
    and provably exact two-pass Held-Karp small-window permutation optimization.

### Phase 2 (`v0.5`–`v1.0`): Slicing, Tree Decompositions & Exact Structural Compression
- [x] **`v0.5` — Exact memory-bounded index slicing (ArcTN-inspired).**
  - *Completed:* Upgraded exact residual-recompiled index slicing across `count()`,
    `prob()`, `dist()`, and `gf()` (`run_sliced_count`, `run_sliced_prob`,
    `run_sliced_dist`, `run_sliced_gf` in `engine.py`) with bottleneck + ATG
    `half_perimeter * log2(d)` variable selection (`select_slice_variable`),
    fast $O(|V|)$ constant-folding UNSAT short-circuiting (`_quick_is_unsat`),
    full planner/budget propagation into residual recompilations, realistic
    CPython heap memory estimation (`estimate_frontier_bytes_per_state()` /
    `CompiledPlan.estimate_memory_mb()` accounting for tuple/dict/semiring/double-buffer
    overhead), aggregated `ExecutionStats` (`num_slices`, `estimated_memory_mb`),
    and optional multi-core parallel slice evaluation (`workers=...`, with
    automatic `ProcessPoolExecutor` / `ThreadPoolExecutor` fallback).
- [x] **`v0.6`–`v0.7` — String Diagram Algebraisation & tree-decomposition backend (`arXiv:2604.25321`).**
  - *Completed:* Implemented `src/twofoil/factors.py` (exact sparse `Factor` with
    hash-join `multiply`, `multiply_factors`, `eliminate`, `restrict`, `project`,
    `scale`, `align` over any Twofoil semiring), `src/twofoil/decomposition.py`
    (`TreeDecomposition`, `validate_tree_decomposition()`, pure-Python `min_fill`,
    `weighted_min_fill`, and `min_degree` junction-forest builders plus pluggable
    `register_decomposer()` / `adapter=...` hooks for FlowCutter, KaHyPar, and
    `cotengra`), `src/twofoil/treecompiler.py` (`TreePlan`, `compile_tree_program()`
    without evaluating user tables at plan time), and `src/twofoil/treeengine.py`
    (exact Shenoy–Shafer upward contraction for `count()`, `prob()`, `gf()`,
    division-free two-pass prefix–suffix belief propagation for `dist()` and
    `marginals()`, and exact top-down ancestral junction-tree sampling for
    `sample()`). Kept `best()` / `decide()` on the causal frontier backend.
- [x] **`v0.8` — Exact structural frontier compression (inspired by CT-bMPS, `arXiv:2610.06574`, exact only) & preprocessing.**
  - *Completed:* Added `src/twofoil/preprocess.py` (`PreprocessResult`,
    `preprocess_program()`, `find_connected_components()`) for exact constant
    folding, UNSAT detection, unary domain tightening, AC-3 binary arc
    consistency, unit propagation, and equivalence merging (`x == y`) while
    preserving exact path multiplicity and `prob()` prior normalization. Added
    `src/twofoil/compress.py` with dynamic exact factored frontiers
    (`FactoredFrontier`, `run_factored_forward()`, exact Gauss-Lemma rank-1
    `try_factor_split()`), exact Hopcroft DFA / transition-table minimization
    (`minimize_transition_table()`, `minimize_dfa()`, wired into
    `regex.compile_dfa()` and `regex.require_forbid_any()`), and canonical
    hash-consed Multi-Terminal Decision Diagrams (`MTBDD`).
- [x] **`v1.0` — Unified automatic planner & backend selection.**
  - *Completed:* Added `BackendCandidate` and `backend="auto" | "frontier" | "tree" | "factored"`
    across `tw.plan()`, `tw.explain()`, `tw.count()`, `tw.prob()`, `tw.dist()`,
    `tw.marginals()`, `tw.sample()`, and `tw.gf()`. `compile_program()` evaluates
    frontier DP, tree decomposition, and dynamic factored frontiers side-by-side
    (reporting peak/work bits, estimated states, RAM MiB, and preprocessing
    summaries in `plan()` and `explain()`) and automatically selects the lowest-cost
    exact backend (e.g., 72× fewer peak states and 5.7× faster on a 63-variable
    4-color treewidth-2 tree of triangles; 40× fewer entries and 24× faster on
    interleaved independent streaming chains).

### Phase 3 (Native Execution Engine — Optional Rust / C++ Backend)
- [x] **Optional Rust frontier execution.** PyO3 and maturin build a separate
  wheel. Eligible sweeps use direct indexing, packed `u64` or `u128` hashbrown
  keys, or contiguous arenas. Python remains available without the extension.
- [x] **SIMD, parallel execution and fixed-width modular CRT.** Four 62-bit
  residues share a frontier lookup. Addition supports SIMD, multiplication
  uses scalar `u128`, and Rayon distributes prime groups and eligible count
  slices. Garner reconstruction requires a proven mass bound.
- [x] **Dense tensor contraction.** `backend="dense"` contracts numeric factors
  using exact integer or CRT kernels, faer for floating-point queries,
  or the pure-Python implementation.

The original 100×–1,000× speed and 10×–30× per-state memory projections remain
unverified targets. The [modular walk](examples/09_native_frontier.py) compares
one fixed schedule and measures whole-process RSS separately from timing.

### Phase 4 (Compilation Targets, Opt-In Approximate Modes & Honest Benchmarking)
- [x] **Knowledge-compilation backend (BDD / SDD / d-DNNF):**
  - *Completed:* Added `src/twofoil/kc.py` (`compile_circuit()`, `CompiledCircuit`,
    `CircuitNode`, `CircuitStats`, `SensitivityReport`, and `backend="circuit"`
    across `count`, `prob`, `dist`, `marginals`, `sample`, `leakage`, `plan`,
    and `explain`), compiling discrete Twofoil programs once into canonical
    smooth deterministic decomposable NNF (sd-DNNF / binary BDD) circuits with
    decomposable `AND` component nodes so repeated `count`, `prob`, `dist`,
    `marginals`, `sample`, `leakage`, `condition`, exact Darwiche differential
    `sensitivity`, and `what_if` queries run in $O(|C|)$ time without re-running
    DP from scratch (3.1×–178× faster per query on side-channel, reliability,
    and Minesweeper benchmarks).
- [x] **Opt-in approximate contraction & hybrid inference for high-treewidth models:**
  - *Completed:* Kept default execution strictly exact and added
    `src/twofoil/approx.py` with bond-dimension-bounded **MPS / CT-bMPS**
    contraction (`MPSState`, `MPSResult`, `mps_count`, `mps_prob`, `mps_dist`,
    gated by ATG Theorem 2.1 `rank_lower_bound` with log-scale normalization)
    and **Rao–Blackwellized importance sampling, locally-optimal SMC, and
    collapsed Gibbs** (`select_exact_cutset`, `CutsetPartition`,
    `HybridInferenceResult`, `rb_importance_sample`, `rb_smc`,
    `rb_collapsed_gibbs`) guided by exact junction-tree elimination of
    low-treewidth sub-components (zero variance when the full model fits
    `max_exact_treewidth`). Wired unified `method="svd" | "mps" | "rb_is" | "rb_smc"`
    into `approx_count`, `approx_prob`, and `approx_dist`.
- [x] **Continuous benchmark suite across standard examples, `hard/` brickwalls & external solvers:**
  - *Completed:* Added `benchmarks/` (`models.py`, `solvers.py`, `suite.py`,
    [`benchmarks/README.md`](benchmarks/README.md)) benchmarking standard
    examples, knowledge-compilation amortization, opt-in approximate error
    curves, exact 5-backend vs. exhaustive reference verification, and all four
    `hard/` brickwalls alongside optional **OR-Tools CP-SAT**, **SharpSAT-TD /
    d4** (with DIMACS CNF export), **cotengra**, and **Dice** (with `.dice`
    export) adapters—tracking planning time, median execution time, peak actual
    frontier entries (distinct from estimated width), expanded/merged states,
    separate-subprocess peak RSS, and honest treewidth/memory limits.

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
