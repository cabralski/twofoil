# Changelog

All notable engineering and user-facing changes to `twofoil` are documented in
this file. Open roadmap items live in [`TODO.md`](TODO.md).

## [Unreleased]

### Sequential Processes, Markov Chains & Optimal Policies (Roadmap §2)
- **Explicit state-evolution loops (`tw.scan()`, `tw.fold()`, `tw.until()`) & exact transfer-matrix exponentiation ($M^n$) (`ir.py`, `transfer.py`, `compiler.py`, `engine.py`, `queries.py`, `model.py`):**
  Added `tw.fold(fn, initial, xs)`, `tw.scan(step, initial, steps=n)`, and `tw.until(step, initial, stop=pred, max_steps=...)` supporting scalar and structured (`tuple`/`list`/`dict`) states. Stationary 1-argument `step(state)` operators (and pure `stop(state)` absorbing predicates in `until()`) compile into a compact `SCAN` IR node executed via layer-bounded state-space BFS and exact transfer-matrix repeated squaring (`R @ M^n`) over `ExactIntSemiring`, `ModPSemiring`, `FractionSemiring`/`ProbabilitySemiring` (integer-cleared with deferred `L^n` division), `PolySemiring`, `DualSemiring`/`BivariateDualSemiring` (for exact single-pass moments/covariance/GF of `tw.mark()` inside `scan`/`until`, such as exact expected absorption times), and row-renormalized stochastic `FloatSemiring` for `exact=False` astronomical horizons ($n = 10^9$). Non-stationary `step(state, t)`, closure-capturing steps, `when()`-guarded loops, and `decide()`-containing loops automatically fall back to unrolling.
- **Callable `Policy` object from `tw.best()` & `decide(..., state={...})` (`ir.py`, `compiler.py`, `engine.py`):**
  Added optional `state={...}` naming on `tw.decide(...)` (with automatic live-variable fallback when omitted), `Policy`, and `PolicyTrajectory`, exposed as `BestResult.policy` (preserving full backwards compatibility with 3-argument `BestResult` construction and equality). `Policy` provides `.action(name, **state)` / `policy(name, **state)`, `.table(name=None)` (accepting both `FrozenDict` and plain `dict` lookups), `.dist(exact=True)` (exact conditional outcome `Distribution` following the optimal policy, matching `mean() == result.value`), and `.sample(n, seed=None)` (zero-rejection exact optimal trajectories with `.output`, `.decisions`, `.choices`, and `.states`). Added runnable example [`examples/12_markov_chains_and_policies.py`](examples/12_markov_chains_and_policies.py).

### Exact Probabilistic & Combinatorial Analysis (Roadmap §1)
- **Query-independent additive statistics (`tw.mark()`) & single-pass moments (`ir.py`, `semirings.py`, `queries.py`, `model.py`):**
  Added `tw.mark(name, expr=1)` (respecting `with tw.when(cond):` guards) as an IR-level additive statistic completely ignored by `count()` and `prob()` (zero frontier overhead), automatically lowered to `PolySemiring` in `gf(..., marks=...)`, and lowered directly into `DualSemiring` / `BivariateDualSemiring` inside `run_forward()`. Rewrote `moments()`, `expect()`, `mean()`, `variance()`, and added `covariance()` to run in a single pass with additive-term decomposition and zero `dist()` materialization (handling huge output domains like $500^{40}$ with peak frontier = 1 state).
- **Exact single-pass parameter sensitivity & `what_if()` (`engine.py`, `queries.py`, `model.py`):**
  Added `tw.sensitivity()` / `Model.sensitivity()`, `SensitivityReport`, `SensitivityEntry`, and `what_if()` using one shared forward-backward pass (retaining zero-weight Bernoulli branches in reachability so exact derivatives $\partial P(E)/\partial p_i = P(E \mid X_i = 1) - P(E \mid X_i = 0)$, elasticities, ranked `.top()` summaries, and $O(1)$ multilinear `what_if(name=new_p)` perturbations stay exact even at $p_i \in \{0, 1\}$ and $P(E) = 0$).
- **Structured `marginals()` over derived model outputs (`compiler.py`, `engine.py`, `queries.py`, `model.py`):**
  Extended `marginals()` with `of="choices" | "output" | fn` and `value=...` convenience extraction. Leaf expressions from structured return values (`dict`, `tuple`, nested lists/grids, scalars) are eagerly scheduled via `extra_roots` in `compile_program()` and recorded in one shared forward-backward pass without widening the frontier, while reusing forest/Matrix-Tree fastpaths when all leaves are bare choices or constants.
- **Exact combinatorial `rank()` / `unrank()` / `nth()` & without-replacement sampling (`engine.py`, `queries.py`, `model.py`):**
  Added `CombinatorialRanker`, `tw.rank()`, `tw.unrank()`, `tw.nth()` (cached on `Model`), and `sample(..., replace=False)`. Uses canonical lexicographic trace-order backward completion counts from `_partition()` to jump directly to huge indices (e.g. $k = 10^{25}$ in $4^{48}$ DNA spaces) in $O(\text{steps} \cdot |\mathcal{D}|)$, arbitrary-precision Floyd sampling for uniform `sample(n, replace=False)`, and exact prefix-trie mass subtraction for weighted `sample(n, replace=False)` with zero rejection. Added runnable example [`examples/11_exact_probabilistic_analysis.py`](examples/11_exact_probabilistic_analysis.py).

### Architecture Refocus & Scope-Creep Removal
- **Refocused Twofoil as a pure-Python exact frontier-DP compiler (~33.7k → 13.9k Python LOC including the new modeling layer; 3.9k → 0 Rust LOC):**
  Eliminated four competing library categories so Twofoil has a clear, non-overlapping identity alongside OR-Tools/Gurobi (constraint/MILP solvers) and PyMC/NumPyro (approximate inference):
  - **Removed constraint-solver features & CSP preprocessing:** removed `solve()`, `solutions()`, `minimize()`, `maximize()`, `Optimum`, and `src/twofoil/preprocess.py` (AC-3 / unit propagation / equivalence merging).
  - **Removed approximate inference & tensor-train backends:** removed `src/twofoil/approx.py` (MPS, RB-IS, RB-SMC, Collapsed Gibbs), SVD cut truncation in `engine.py`, and `approx_count` / `approx_prob` / `approx_dist`.
  - **Removed knowledge compilation:** removed `src/twofoil/kc.py` (`compile_circuit`, `CompiledCircuit`, `backend="circuit"`) and `MTBDD` from `compress.py`.
  - **Removed redundant tensor-contraction backends & slicing:** removed `tensor.py`, `decomposition.py`, `factors.py`, `treecompiler.py`, `treeengine.py`, `FactoredFrontier` (moving Hopcroft DFA minimization into `regex.py`), and index slicing from `engine.py`.
  - **Removed optional Rust crate & academic planner tournament:** removed `rust/`, `native.py`, `optimizer.py`, `gaussian.py`, and 2D spectral/Cauchy–Crofton/matroid research utilities in `geometry.py`, replacing the 9-planner × 7-backend tournament with fast sub-millisecond `trace` / `greedy` / `rcm` (Reverse Cuthill–McKee) / `min_fill` frontier ordering.
  - **Trimmed `twofoil.__init__` public namespace:** reduced top-level exports from 165+ internal symbols to ~60 focused modeling primitives, exact query verbs, result types, and domain submodules (`grid`, `bits`, `regex`, `graph`).
  - **Retained core differentiators:** exact frontier DP, abelian coset elimination (`abelian.py`), NTT/WHT + tiered Proth-prime CRT (`ntt.py`), treewidth-1 forest BP (`forest.py`), Kirchhoff Matrix-Tree spanning-tree fastpath (`graph.py`), Hopcroft-minimized regex/Aho-Corasick DFAs (`regex.py`), exact expectimax (`best()`), exact QIF (`leakage()`), and the composable `@tw.model` / `Distribution` modeling interface.

### Core Modeling & Query Experience (§4.1)
- **First-class `Distribution` & structured `dict` outputs (`src/twofoil/distribution.py`, `ir.py`, `engine.py`, `preprocess.py`, `queries.py`, `kc.py`):**
  `dist()`, `joint()`, `marginals()` entries, and `CompiledCircuit.dist()` now return
  a `Mapping`-compatible `Distribution` object (preserving `d[x]`, `.items()`,
  `.values()`, `dict(d)`, and `==` with plain `dict`s) offering summary statistics
  (`.mean()`, `.variance()`, `.std()`, `.median()`, `.mode()`, `.quantile(q)`,
  `.entropy()`, `.support()`), event/tail queries (`.at_least()`, `.at_most()`,
  `.between()`, `.cdf()`, `.chance()`, `.expect()`, `.top()`), transforms
  (`.map()`, `.given()`), zero-dependency ASCII bar-chart `__str__()`, and
  notebook `_repr_html_()` inline SVG views. Extended `_extract_output()`,
  `_reconstruct_output()`, and preprocessing to support nested `dict` return
  values across `dist()` (via immutable hashable `FrozenDict` keys with automatic
  plain-`dict` lookup freezing), `sample()`, and `best()`.
- **Composable, lazily-compiled `@tw.model` & `Model` (`src/twofoil/model.py`):**
  Added `@tw.model` / `Model` while keeping the functional API fully intact and
  interoperable. Outside a trace, calling a `@tw.model` function returns a reusable
  `Model` with lazy tracing, shared `CompiledPlan` caching across compatible
  queries, exact-by-default (`Fraction`) query methods, and explicit separation of
  unweighted satisfying-assignment count (`.count()`) from unnormalized weighted
  path mass (`.mass()` / `tw.mass()`). Inside an active trace, calling a `@tw.model`
  function or instantiated `Model` inlines its symbolic computation directly.
- **Symbolic query algebra (`.given()`, `.select()`, `.chance()`, `.expect()`):**
  Implemented `Model.given(pred)`, `Model.select(fn)`, `Model.chance(pred)` /
  `tw.chance(prog, pred)`, and `Model.expect(fn)` / `tw.expect(prog, fn)` directly
  on the symbolic SSA IR (`ProgramBuilder.from_traced()` + `rebuild_symbolic_output()`),
  keeping `chance()` ($P(\text{pred}(\text{out}) \mid \text{constraints})$) distinct
  from `prob()` (constraint-satisfaction probability) and avoiding joint-distribution
  materialization on huge spaces (e.g., $6^{25}$ dice pools).
- **Ergonomic modeling primitives & `@tw.lift` (`src/twofoil/ir.py`):**
  Added exact-by-default random-variable helpers (`tw.die`, `tw.randint`,
  `tw.categorical`, `tw.iid`, and rational shorthand `tw.flip(1, 3)`), everyday
  symbolic/concrete ops (`tw.case`, `tw.switch`, `tw.minimum`, `tw.maximum`,
  `tw.abs` / `abs(expr)`, `tw.clip`, `tw.all`, `tw.any`, `tw.isin`, `tw.between`,
  `tw.implies`, and matching `Expr` methods), and `@tw.lift` (with optional
  `domain_size` / `domain_bits` hints) wrapping `tw.table()`. Added runnable
  example [`examples/10_composable_models_and_algebra.py`](examples/10_composable_models_and_algebra.py).

### Compilation Targets, Opt-In Approximate Modes & Honest Benchmarking — Phase 4
- **Knowledge-compilation backend (`src/twofoil/kc.py`, `backend="circuit"`):**
  Added `compile_circuit()`, `CompiledCircuit`, `CircuitNode`, `CircuitStats`,
  and `SensitivityReport`, compiling discrete Twofoil programs once into
  canonical smooth deterministic decomposable NNF (sd-DNNF / reduced binary
  BDD) circuits with decomposable `AND` nodes for independent components and
  bottom-up hash-consed `DECISION` / `SCALE` / `OUTPUT` nodes. Repeated queries
  (`count`, `prob`, `dist`, `marginals`, `sample`, `leakage`, `condition`,
  Darwiche differential `sensitivity`, and `what_if`) run in linear $O(|C|)$
  time using exact deferred-normalization integer upward-downward passes
  (falling back to `Fraction` for non-integer `SCALE` nodes). Wired
  `backend="circuit"` into `count`, `prob`, `dist`, `marginals`, `sample`,
  `leakage`, `plan`, and `explain`. Verified exact agreement against the
  exhaustive reference interpreter on 40 generated models; on a Core i7-13700H
  (CPython 3.12.15), compiled-circuit queries run 178× faster on 4×5 Minesweeper
  (`0.243 ms` vs `43.30 ms`), 74× faster on 4×6 grid reliability all-38-link
  sensitivity (`0.514 ms` vs `37.95 ms`), and 3.1× faster on an 8-bit
  side-channel bias sweep (`11.32 ms` vs `34.96 ms`).
- **Opt-in MPS / CT-bMPS & Rao–Blackwellized hybrid inference (`src/twofoil/approx.py`):**
  Kept all default Twofoil backends 100% exact while adding opt-in
  bond-dimension-bounded Matrix Product State contraction (`MPSState`,
  `MPSResult`, `mps_count`, `mps_prob`, `mps_dist`, gated at every SVD split by
  ATG Theorem 2.1 `rank_lower_bound` with log-scale normalization) and
  Rao–Blackwellized hybrid inference (`select_exact_cutset`,
  `CutsetPartition`, `HybridInferenceResult`, `rb_importance_sample`, `rb_smc`,
  `rb_collapsed_gibbs`) that automatically splits variables into a minimal loop
  cutset $C$ and an exact bounded-treewidth sub-problem $R$ analytically
  eliminated via junction-tree contraction (collapsing with zero variance when
  $\operatorname{tw} \le \text{max\_exact\_treewidth}$). Added unified
  `method="svd" | "mps" | "rb_is" | "rb_smc"` dispatch to `approx_count`,
  `approx_prob`, and `approx_dist`.
- **Continuous honest benchmark suite (`benchmarks/`):**
  Added `benchmarks/models.py`, `benchmarks/solvers.py`, `benchmarks/suite.py`,
  and [`benchmarks/README.md`](benchmarks/README.md) benchmarking standard
  examples (Nonogram, Minesweeper, DNA construct, Motzkin/Dyck, 4×4 Ising, 4×6
  grid reliability, 10×10 spanning trees, 8-bit side-channel leakage), scaled
  3-SAT, knowledge-compilation amortization, opt-in approximate error curves,
  and all four `hard/` brickwalls alongside optional external solver adapters
  and exporters (**OR-Tools CP-SAT**, **SharpSAT-TD / d4** DIMACS CNF,
  **cotengra**, and **Dice**). Tracks planning time, median execution time,
  estimated cut width separately from peak actual frontier states, expanded and
  merged states, separate-subprocess peak RSS, and exact cross-backend
  agreement against an independent exhaustive interpreter.

### Optional Rust execution and dense contraction — Phase 3
- Added a separate PyO3/maturin wheel for CPython 3.10+. The Python package
  retains zero runtime dependencies. `backend="native"` requests Rust explicitly
  for `count()`, `prob()` and `dist()`. Automatic frontier execution can fall
  back to Python. Inspect `tw.native_info()` or `ExecutionStats.execution_engine`
  and use `tw.use_native(False)` for comparisons.
- Added packed frontier keys, flat arenas, checked integer arithmetic, native
  NTT convolution, parallel four-lane CRT with bounded reconstruction, and
  Rayon count slices. Preserved signed slice totals, rational normalization,
  Boolean output types and the repeated-block frontier guard.
- Added `backend="dense"` with exact integer and rational contraction, faer
  floating-point multiplication and Python fallback. Shape and size checks
  cover initial factors and intermediate tensors.
- Added exhaustive comparisons and a [reproducible frontier benchmark](examples/09_native_frontier.py).
  On a Core i7-13700H with CPython 3.12.15, the 40-step walk took 457.45 ms
  in Python and 32.51 ms in Rust (median of five calls, including planning).
  Both peaked at 24,558 states. Separate Linux runs measured 25.77 MiB and
  23.68 MiB peak process RSS respectively, including interpreter and imports.

### Slicing, Tree Decompositions, Exact Structural Compression & Unified Backend Selection — Phase 2 (`v0.5`–`v1.0`)
- **Memory-bounded exact index slicing & realistic RAM estimation (`engine.py`, `compiler.py`, `queries.py`, `v0.5`):**
  Added `estimate_frontier_bytes_per_state()` and `CompiledPlan.estimate_memory_mb()`
  accounting for CPython tuple/dict/semiring/double-buffer overhead. Upgraded
  `run_sliced_count`, `run_sliced_prob`, `run_sliced_dist`, and added
  `run_sliced_gf` with combined bottleneck + ATG `half_perimeter * log2(d)`
  variable selection, fast $O(|V|)$ constant-folding UNSAT short-circuiting,
  full planner/budget propagation into residual recompilations, real aggregated
  `ExecutionStats` (`num_slices`, `estimated_memory_mb`), and optional
  multi-core parallel slice evaluation (`workers=...`).
- **Sparse factor algebra & tree decompositions (`src/twofoil/factors.py`, `src/twofoil/decomposition.py`, `v0.6`):**
  Added exact sparse `Factor(scope, entries)` supporting hash-join `multiply`,
  `multiply_factors`, `eliminate`, `restrict`, `project`, `scale`, and `align`
  over any Twofoil semiring. Added pure-Python `min_fill_decomposition()`,
  `weighted_min_fill_decomposition()`, `min_degree_decomposition()`,
  `decompose_hypergraph()`, axiom validator `validate_tree_decomposition()`,
  and pluggable external adapters (`register_decomposer()`, FlowCutter,
  KaHyPar, `cotengra`).
- **General bounded-treewidth junction-tree compiler & engine (`src/twofoil/treecompiler.py`, `src/twofoil/treeengine.py`, `v0.6`–`v0.7`):**
  Added `TreePlan` / `compile_tree_program()` and exact Shenoy–Shafer
  junction-tree execution across `count()`, `prob()`, `dist()`, `gf()`,
  division-free two-pass `marginals()`, and exact top-down ancestral `sample()`
  (keeping causal `decide()` / `best()` on frontier DP). On a 63-variable
  4-color balanced binary tree of triangles (treewidth 2, $4^{63}$ paths),
  junction-tree execution cuts peak states from 1,728 (`frontier`) to 24
  (72× smaller, 5.7× faster).
- **Exact preprocessing, dynamic factored frontiers, Hopcroft DFA minimization & MTBDD (`src/twofoil/preprocess.py`, `src/twofoil/compress.py`, `regex.py`, `v0.8`):**
  Added exact `preprocess_program()` (constant folding, UNSAT detection, unary
  domain tightening, AC-3 binary arc consistency, unit propagation, equivalence
  merging with exact `prob()` prior preservation, and connected-component
  detection), dynamic exact factored frontier execution (`FactoredFrontier`,
  `run_factored_forward()`, exact Gauss-Lemma rank-1 `try_factor_split()` —
  40× fewer peak entries and 24× faster on interleaved independent streaming
  chains), Hopcroft DFA / transition-table minimization (`minimize_dfa()`,
  `minimize_transition_table()`, wired into `regex.compile_dfa()` and
  `regex.require_forbid_any()`), and canonical hash-consed `MTBDD`.
- **Unified automatic backend selection (`compiler.py`, `queries.py`, `v1.0`):**
  Added `BackendCandidate` and `backend="auto" | "frontier" | "tree" | "factored"`
  across `tw.plan()`, `tw.explain()`, `tw.count()`, `tw.prob()`, `tw.dist()`,
  `tw.marginals()`, `tw.sample()`, and `tw.gf()`, comparing candidate backends
  and planners side-by-side and automatically selecting the lowest-cost exact
  execution strategy.

### Smarter Linear-Order Planning — Phase 1 (`gaussian.py`, `optimizer.py`, `compiler.py`, `queries.py`, `graph.py`)
- **Gaussian Sweep planner (`src/twofoil/gaussian.py`, `v0.3`):**
  Added dedicated `twofoil.gaussian` module (`GaussianSweepResult`,
  `critical_decay_shell_weights()`, `gaussian_sweep_order()`,
  `gaussian_sweep_orders()`, `build_primal_adjacency()`; re-exported from
  `twofoil` and `twofoil.geometry`) implementing Serge Gaspers' Definition 5.2
  & Remark 5.3 (`arXiv:2611.05146`) exact **padded critical-decay labels**
  $(p - 1)^{-\operatorname{dist}(v,w)/2} / \sigma_v$ (e.g., $2^{-d/2}$ for
  $\Delta \le 3$, $3^{-d/2}$ for $\Delta = 4$, $2^{-d}$ for $\Delta = 5$) and
  **mixed path-product labels** $P(v, w)^{-1/2} / \sigma_v$ with
  $q(x) = \max(2, d(x) - 1)$ for irregular graphs (plus optional custom
  `shell_weights`, `mode="auto" | "padded" | "mixed" | "diffusion"`, sparse
  diffusion fallback, and weighted hypergraph star-expansion diffusion across
  disconnected components). Wired into `compile_program()`, `tw.plan()`,
  `tw.explain()`, `tw.count()`, `tw.prob()`, `tw.dist()`, and
  `tw.graph.order_edges(..., radius=...)` (preserving causal `DECIDE` order with
  zero changes to `engine.py`).
- **ArcTN-inspired time-budgeted linear-order optimizer (`src/twofoil/optimizer.py`, `v0.4`):**
  Added `twofoil.optimizer` (`OptimizationResult`, `optimize_linear_order()`,
  `randomized_greedy_order()`, `local_refine_order()`,
  `exact_window_optimize()`, `simulated_annealing_order()`,
  `parallel_tempering_order()`) supporting both symmetric hyperedge-cut and
  direction-sensitive live-variable (vertex-frontier) $O(L + n)$
  difference-array cut/work scoring, $O(\text{deg})$ exact incremental adjacent
  swaps, bottleneck vertex relocation, block reversals, provably exact two-pass
  Held-Karp subset-DP window permutation optimization, and simulated annealing /
  parallel tempering with replica exchange and adaptive stopping. Added
  time-budgeted planner tiers (`planner="light"`, `planner="heavy"`,
  `planner="auto"` with `planning_budget_ms=...`, plus single-strategy modes
  `"gaussian"`, `"geometric"`, `"greedy"`, `"min_fill"`, `"trace"`) across
  `compile_program()`, `tw.plan()`, `tw.explain()`, `tw.count()`, `tw.prob()`,
  and `tw.dist()`. On `hard/02_random_3sat_100` (100 variables, 426 clauses),
  estimated peak cut width drops from 88.92 bits (`geometric`) / 89.92 bits
  (`greedy`) to 84.75 bits (`gaussian` / `auto`) and 84.26 bits / 79 live vars
  (`heavy`); on a 48-variable max-degree-3 sparse graph, `heavy`/`auto` cut
  actual peak frontier states from 192 (`geometric`) / 1,024 (`greedy`) to 120.

### Hooked ATG Solver Primitives (`abelian.py`, `geometry.py`, `compiler.py`, `engine.py`, `graph.py`, `ir.py`, `queries.py`)
- **Abelian Theorem A.1 (`abelian_cut_rank`) trellis ordering & decoupled-block splitting:**
  Added `abelian_cut_profile()`, `abelian_decoupled_blocks()` (exact prime-field
  RREF and syntactic zero-cut-rank block splitting), and
  `abelian_trellis_order()` (`AbelianOrderResult`, greedy min-`abelian_cut_rank`
  + exact single-cut adjacent-swap local search) in `abelian.py`. Wired into
  `_apply_abelian_coset_pass()` before `successive_digits()` (preserving unit
  pivots and weighted-choice priorities) and into `compile_program()` as the
  `"abelian_trellis"` planner candidate, surfacing `abelian_blocks` and
  `abelian_peak_cut_rank` in `plan()` and `explain()`.
- **ATG §1–2 (`half_perimeter` / `shared_index_cost`) placement refinement, pre-flight cut bounds & exact index slicing:**
  Added `refine_embedding_perimeter()`, `refine_order_local()`,
  `geometric_cut_lower_bound()` (scale-invariant Cauchy–Crofton cut estimate
  $(2/\pi)\,w(Y)/\operatorname{diam}(P)$), and `select_slicing_variables()`
  (`SlicingCandidate`, ranking variables by exact `half_perimeter * log2(d)`
  drop) in `geometry.py`. Wired into `geometric_sweep_order()`,
  `compile_program()` (`"perimeter_refined"` candidate, `geometric_cut_bits`,
  `slicing_candidates`), `explain()` pre-flight geometric warnings and slicing
  suggestions, and exact residual-recompiled index slicing (`slicing="auto"` /
  `slice_vars=...`) across `count()`, `prob()`, and `dist()`.
- **ATG Theorem 2.1 (`rank_lower_bound`) pre-SVD gating, precision budgeting & opt-in approximate contraction:**
  Added `assess_cut_compression()` (`CompressionAssessment`) and
  `budget_precision()` (`PrecisionBudget`) in `geometry.py`, plus opt-in
  approximate / quantized / Jacobi-SVD-truncated frontier contraction
  (`run_approx_forward()`, `ApproxResult`, `CutCompressionEvent`,
  `approx_count()`, `approx_prob()`, `approx_dist()`) keeping all default
  backends strictly exact. Calls `rank_lower_bound()` before SVD at wide cuts
  (skipping SVD when proven incompressible), budgets `(frac_bits, mod_bits)`
  without silent rank collapse, and exposes optional `explain(..., eps=...)`
  compressibility diagnostics.
- **ATG Appendix B (`matroid_capacity`) graph diagnostics & exact Kirchhoff Matrix-Tree determinant fastpath:**
  Added `graphic_matroid_capacity()` in `geometry.py`, `GraphConstraintSpec`
  annotations in `ir.py`, and `tw.graph.require_spanning_tree()`,
  `diagnose_graph_constraint()`, `plan_matrix_tree()`, `matrix_tree_count()`,
  `matrix_tree_prob()`, and `matrix_tree_marginals()` in `graph.py`.
  `explain()` reports ATG Theorem B.1 graphic matroid capacity and active-vertex
  Bell bounds for `require_connected()` and `require_spanning_tree()` models,
  and pure spanning-tree `count()`, `prob()`, and `marginals()` queries
  automatically dispatch to an exact $O(|V|^3)$ Bareiss integer determinant /
  effective-resistance fastpath (computing the exact 103-digit spanning-tree
  count of a $15 \times 15$ grid in ~0.16 s).

### Execution Engine, NTT/WHT, Forest BP & CRT (`engine.py`, `compiler.py`, `ntt.py`, `forest.py`, `queries.py`)
- **Verified ~256-bit Proth NTT primes & tiered selection (`WIDE_NTT_PRIMES`, `select_ntt_primes`):**
  Added 8 pre-cooked, deterministically verified ~256-bit Proth primes
  ($p = k \cdot 2^m + 1$, $m \ge 256$, covering counts up to ~$2^{2118}$) as
  `WIDE_NTT_PRIMES` (exported in `twofoil.__all__`) while keeping `NTT_PRIMES`
  32-bit clean. Updated `select_ntt_primes()` to use 1–4 30-bit primes up to
  ~115 bits and switch to ~256-bit Proth primes for larger bounds, with cached
  deterministic Proth primality testing and factor-only primitive-root search
  beyond ~2,118 bits (~4×–5.6× faster large-count NTT convolutions and single-prime
  zero-CRT evaluation up to 262 bits, with no regression on small counts).
- **Smart `int`-vs-CRT dispatch (`run_crt_count`, `count`):** Defaulted
  `use_crt="auto"` via `should_use_crt()`, choosing single-pass
  `ExactIntSemiring` in pure Python (2×–1,000× faster than multi-prime Python
  dict sweeps across 50–65,536 bits) while retaining explicit `use_crt=True`
  for multi-prime CRT reconstruction.
- **Generalized sub-DAG NTT/WHT folding (`NttSubdagFold`):** Added
  `_collapse_ntt_subdags()` in `compiler.py` and lazy `eval_ntt_fold()` in
  `engine.py` to collapse independent `ADD` / `XOR` sub-DAGs (with unary
  `require`/`weight` filters, negative/shifted additive domains, constant
  offsets, and residual operands) inside constrained models across `count`,
  `prob`, `dist`, `gf`, and `sample`.
- **Generalized treewidth-1 forest belief propagation (`forest.py`):** Extended
  `plan_forest()` and sum-product tree contraction to weighted/rational/signed
  models, arbitrary hashable domains, and division-free two-pass belief
  propagation + ancestral sampling across `count()`, `prob()`, `dist()`,
  `marginals()`, and `sample()`.
- **Engine hot-loop & deferred integer-mass optimizations:** Added compiled
  step evaluators (`_compile_op_eval`), specialized key projectors, fused pure
  `OP`+`REQUIRE` chains (`_FusedDetChain`), exact scaled integer masses with
  deferred normalization (`_prepare_scaled_int_masses`), semiring-specialized
  loops, and lazily cached `bisect_right` integer-ticket sampling in
  `run_sample()`.
- **Domain-product `repeated_blocks` threshold:** Replaced the hardcoded
  `len(step.live_in) <= 4` cap in `_count_sweep()` with transition-table size
  eligibility (`_repeated_blocks_eligible()`) and guarded `block.limit >= 1`.

### Planner, Cost Model & Graph Ordering (`geometry.py`, `compiler.py`, `graph.py`, `engine.py`, `queries.py`)
- **Work-aware schedule cost objective & candidate-planner diagnostics (`v0.2`):**
  Upgraded `_simulate_peak_live()`, `_compute_liveness_and_bypass()`, and
  `_cut_profile()` / `geometric_sweep_order()` to minimize
  $(\max_t B_t,\; \log_2 \sum_t 2^{B_t},\; \sum_t B_t)$ via numerically stable
  `log2_sum_exp2()`. Added `PlannerCandidate`, `CompiledPlan.total_work_bits`,
  `CompiledPlan.total_bit_rent`, `CompiledPlan.planning_time_s`,
  `CompiledPlan.selected_planner`, `CompiledPlan.candidate_plans`, and
  candidate-planner comparison output in `tw.plan()` / `tw.explain()`.
- **Optional runtime execution statistics (`ExecutionStats`):** Added
  `ExecutionStats` and optional `return_stats=True` across `count`, `prob`,
  `dist`, `joint`, `marginals`, `sample`, `gf`, `best`, `minimize`, `maximize`,
  and `run_forward`, reporting planning time, execution time, peak *actual*
  frontier states, total expanded states, and total merged states with zero
  overhead when disabled.
- **Pre-trace automatic graph edge ordering (`tw.graph.order_edges`, `v0.3`):**
  Added `tw.graph.order_edges(edges, terminals=..., planner="auto", trials=64, seed=0)`
  and exact active-vertex frontier scorer `tw.graph.score_edge_order()`
  (`EdgeOrderScore` with active frontier vertex counts, Bell-number state-space
  bounds $B_k$, and log-sum-exp work), combining multi-start greedy
  active-frontier ordering, 2D spectral sweeps, correlated neighborhood
  `gaussian_sweep_orders()`, and $O(m)$ adjacent-swap + bottleneck-relocation
  local refinement. Updated `require_connected()` to pin terminals only once
  touched (matching the exact scorer and avoiding unnecessary singleton
  carry). Updated `examples/06_grid_network_reliability.py` to demonstrate
  automatic ordering from scrambled grid edges.

## [0.1.0] - 2026-12-29

Initial pure-Python 3.10+, zero-dependency release of `twofoil` — an exact
tensor-network and frontier-DP compiler for querying every possible execution
of a symbolic Python program.

### Core Modeling & Query Engine
- Symbolic program tracing (`choose`, `flip`, `decide`, `require`, `weight`,
  `symbol`, `observe`, `where`, `when`, `table`, `pack`, `trace`) and domain
  submodules (`grid`, `bits`, `regex`, `graph`).
- Exact semiring execution (`ExactIntSemiring`, `FractionSemiring`, `ModPSemiring`,
  `PolySemiring`, `DualSemiring`, `ModDualSemiring`, `FloatSemiring`), NTT/WHT
  fastpaths, and treewidth-1 forest contraction.
- Full query layer: `count`, `prob`, `dist`, `joint`, `marginals`, `expect`,
  `variance`, `cdf`, `quantile`, `entropy`, `solve`, `solutions`, `minimize`,
  `maximize`, `sample`, `gf`, `moments`, `best`, `leakage`, `plan`, and
  `explain`.

### Execution Engine & Safety Guards
- **Bypass-wire phase decomposition (`engine.py`):** Wired
  `CompiledPlan.bypass_wires` into `run_forward()` as nested `_BypassPhase`
  operators ($I_B \otimes M_P$), stripping untouched bypass variables from inner
  steps and memoizing identical/proportional active boundaries (with automatic
  basis decomposition when $|A_{\text{in}}| < |\text{norm\_groups}|$).
  `run_crt_count()` compiles phase ops once across primes.
- **Pre-flight frontier guards & bit-weighted cut bounds (`compiler.py`, `queries.py`):**
  Hooked `perimeter_lower_bound` and `peak_cut_bits` into backend selection and
  pre-flight guards. Added `FrontierTooWideError`, `DEFAULT_MAX_FRONTIER_STATES`,
  `CompiledPlan.unconstrained_cut_bits`, `CompiledPlan.peak_bottleneck_vars()`,
  and `max_frontier_states` / `memory_budget_mb` / `max_cut_bits` guards across
  all frontier-DP queries (`solve()`/`solutions()` bound their DFS `dead` cache
  without building a frontier). `explain()` surfaces `perimeter_lower_bound`
  and pre-flight warnings; `_simulate_peak_live()` and `_count_sweep()` use
  bit-weighted cut width (`peak_cut_bits`).

### Abelian Coset Elimination (`abelian.py`, `compiler.py`)
- **Composite moduli & packed arithmetic:** Extended `successive_digits()` to
  composite moduli by checking each prime-power system for consistency and
  combining forced affine rules via CRT. Retained residual constraints when a
  digit has only a subset of its possible values, preserved carries in packed
  sums modulo $2^k$, and solved equal-width word XOR bit by bit.
- **Prior-preserving elimination in `prob()`:** Enabled Abelian elimination in
  `prob()` by recording normalization factors in
  `CompiledPlan.eliminated_uniform_domain_sizes`. For weighted choices, the
  engine applies the decoded value's original weight once and prunes
  zero-weight paths before evaluating consumers. `tw.explain(model, query="prob")`
  reports how many choices were eliminated.
- **Expanded $\mathbb{F}_2$ equations & guarded constraints:** Converted binary
  `==`, `!=`, XOR, and `bits.to_int()` equalities into equations over
  $\mathbb{F}_2$. After each elimination round, rechecked `when()` guards until
  a fixed point—promoting true guards, dropping false guards, and deferring
  unresolved guards to runtime.

### Planner, Cost Model & Graph Ordering (`geometry.py`, `compiler.py`, `graph.py`)
- **Removed `len(branch_nodes) <= 120` planner cap:** Replaced the $O(n^2)$
  pairwise repulsion loop in `embed_hypergraph_2d()` with an
  $O(n + \sum |e|)$ orthogonalized star-expansion spectral/centroid layout, made
  `_cut_profile()` $O(n + \sum |e|)$ with a difference array, and added
  `greedy_frontier_order()` and `min_fill_order()` (with Min-Degree fallback
  for large $n$). Removed the `<= 120` cap in `compiler.py` and
  `queries.py:_count_sweep()`.
- **DAG-driven multi-start ordering:** Added `_build_dag_hypergraph()` to
  extract $O(|V| + |E|)$ bit-weighted hyperedges and sequential streaming-chain
  edges across wide automata and reduction trees (without quadratic transitive
  closure sets or dropping wide chains). `compile_program()` evaluates
  bidirectional multi-start candidates (trace, reverse trace, spectral geometric
  sweep, greedy min-frontier-increase from peripheral and spectral starts, and
  min-fill/min-degree) and selects the lowest simulated
  `(peak_cut_bits, peak_live_vars, total_bit_rent)`.
- **CSE & derived-op frontier reduction:** Added hash-consing CSE for pure
  built-in ops in `ProgramBuilder` (preserving `CHOOSE`/`DECIDE`/`CALL`
  identity), upgraded `_build_eager_schedule()` to defer non-compressing derived
  ops until their inputs die or a `PRIOR`/`REQUIRE`/`WEIGHT` cone needs them,
  and added `_rematerialize_cheap_ops()` so cheap 1-input derived ops (e.g.,
  `1 - x`, shifts, masks) are computed just-in-time instead of bloating the
  frontier. On `hard/02_random_3sat_100.py`, `peak_live_vars` dropped from 305
  (575.0 bits) to 86 (89.9 bits).
- **Accurate bit-width bounds for `OP` / `CALL` / `table()` nodes:** Added
  `_estimate_all_node_bits()` to propagate integer range and domain-cardinality
  bit bounds across all `OP` nodes, added optional `domain_bits` / `domain_size`
  keyword arguments to `table()` (`Node.domain_bits`), and annotated
  `graph.require_connected` (Bell-number partition bounds), `grid.require_runs`,
  `regex.*`, and `bits.sbox`. `hard/04_grid_reliability_15x15.py` now reports
  realistic partition-state cut width (73.5 bits with pre-flight warning)
  instead of 5.0 bits.
