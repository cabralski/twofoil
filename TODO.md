# Twofoil Engineering TODO & Roadmap

This document tracks concrete, fixable engineering gaps in the current `twofoil`
codebase, ways to actually hook the standalone ATG primitives into the compiler
and solver, and the roadmap required to make `twofoil` genuinely fast and useful on hard bounded-treewidth problems.

---

## 1. Immediate Fixable Issues in the Current Codebase

### 1.1 Unused & Disconnected Compiler Outputs
- [x] **Wire `CompiledPlan.bypass_wires` into `engine.py` (currently dead metadata).**
  - *Done:* `run_forward()` now decomposes `CompiledPlan.bypass_wires` into
    nested `_BypassPhase` operators (`I_B ⊗ M_P`), stripping untouched bypass
    variables from inner steps and memoizing identical/proportional active
    boundaries (with automatic basis decomposition when `|A_in| < |norm_groups|`).
    `run_crt_count()` compiles phase ops once across primes.

- [x] **Hook `perimeter_lower_bound` and `peak_cut_bits` into backend selection & pre-flight guards.**
  - *Done:* Added `FrontierTooWideError`, `DEFAULT_MAX_FRONTIER_STATES`,
    `CompiledPlan.unconstrained_cut_bits`, `CompiledPlan.peak_bottleneck_vars()`,
    and `max_frontier_states` / `memory_budget_mb` / `max_cut_bits` guards across
    all frontier-DP queries (`solve()`/`solutions()` bound their DFS `dead` cache
    without building a frontier). `explain()` surfaces `perimeter_lower_bound`
    and pre-flight warnings; `_simulate_peak_live()` and `_count_sweep()` now
    use bit-weighted cut width (`peak_cut_bits`). (Full automatic index slicing
    remains in Section 3 Phase 1.)

### 1.2 Abelian Coset Pass (`abelian.py` & `compiler.py`)
- [x] **Extended `successive_digits()` to composite moduli and added packed arithmetic.**
  - *Done:* The solver checks each prime-power system for consistency and combines
    forced affine rules using CRT. The compiler keeps residual constraints
    when a digit has only some of its possible values. It preserves carries
    in packed sums modulo $2^k$ and solves equal-width word XOR bit by bit.

- [x] **Enabled Abelian elimination in `prob()` while preserving prior weights.**
  - *Done:* `CompiledPlan.eliminated_uniform_domain_sizes` records the factors needed to normalize eliminated uniform choices. For weighted choices, the engine applies the decoded value's original weight once and prunes zero-weight paths before evaluating consumers. `tw.explain(model, query="prob")` shows how many choices the pass eliminated.

- [x] **Recognized more binary equations and simplified guarded constraints.**
  - *Done:* The compiler converts binary `==`, `!=`, XOR, and `bits.to_int()` equalities into equations over $\mathbb{F}_2$. After each elimination round, it rechecks `when()` guards until no more choices can be eliminated. It promotes constraints with true guards, drops those with false guards, and leaves unresolved guards for runtime.

### 1.3 Planner & Scheduling Limitations (`geometry.py` & `compiler.py`)
- [x] **Remove the hard `len(branch_nodes) <= 120` shutoff on the planner.**
  - *Done:* Replaced the $O(n^2)$ pairwise repulsion loop in
    `embed_hypergraph_2d()` with an $O(n + \sum |e|)$ orthogonalized
    star-expansion spectral/centroid layout, made `_cut_profile()` $O(n + \sum |e|)$
    with a difference array, and added `greedy_frontier_order()` and
    `min_fill_order()` (with Min-Degree fallback for large $n$). Removed the
    `<= 120` cap in `compiler.py` and `queries.py:_count_sweep()`.
- [x] **Allow non-branch constraints & deterministic sub-DAGs to drive ordering.**
  - *Done:* Added `_build_dag_hypergraph()` to extract $O(|V| + |E|)$
    bit-weighted hyperedges and sequential streaming-chain edges across wide
    automata and reduction trees (without quadratic transitive closure sets or
    dropping wide chains). `compile_program()` evaluates bidirectional
    multi-start candidates (trace, reverse trace, spectral geometric sweep,
    greedy min-frontier-increase from peripheral and spectral starts, and
    min-fill/min-degree) and selects the lowest simulated
    `(peak_cut_bits, peak_live_vars, total_bit_rent)`.
- [x] **Add Common Subexpression Elimination (CSE) & prevent eager derived-op frontier bloat.**
  - *Done:* Added hash-consing CSE for pure built-in ops in `ProgramBuilder`
    (preserving `CHOOSE`/`DECIDE`/`CALL` identity), upgraded
    `_build_eager_schedule()` to defer non-compressing derived ops until their
    inputs die or a `PRIOR`/`REQUIRE`/`WEIGHT` cone needs them, and added
    `_rematerialize_cheap_ops()` so cheap 1-input derived ops (e.g., `1 - x`,
    shifts, masks) are computed just-in-time instead of bloating the frontier.
    On `hard/02_random_3sat_100.py`, `peak_live_vars` drops from **305**
    (575.0 bits) to **86** (89.9 bits).
- [x] **Fix `_estimate_node_bits()` for `OP` / `CALL` / `table()` nodes.**
  - *Done:* Added `_estimate_all_node_bits()` to propagate integer range and
    domain-cardinality bit bounds across all `OP` nodes, added optional
    `domain_bits` / `domain_size` keyword arguments to `table()` (`Node.domain_bits`),
    and annotated `graph.require_connected` (Bell-number partition bounds),
    `grid.require_runs`, `regex.*`, and `bits.sbox`. `hard/04_grid_reliability_15x15.py`
    now reports realistic partition-state cut width (`73.5 bits` with pre-flight
    warning) instead of `5.0 bits`.

### 1.4 Execution Engine, NTT/WHT & CRT Bottlenecks (`engine.py`, `ntt.py`, `forest.py`)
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
    treewidth-1 forests to general bounded-treewidth clique trees / junction
    trees (see Section 3).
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
  - *Current state:* `_count_sweep()` in `queries.py` only enables the
    reusable-transition optimization when `len(step.live_in) <= 4` and
    `len(branch_nodes) <= 120`.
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
    current abelian pass picks an arbitrary elimination order (reverse variable
    index). Instead, use `abelian_cut_rank(H, prefix, mod)` as an exact
    trellis-width objective to order variables (greedy min-cut-rank or local
    swap search) *before* running `successive_digits()`, minimizing the exact
    state-space size across every cut of the linear sub-network.
  - *Bonus:* Use `abelian_cut_rank` to detect zero-cut-rank (decoupled) blocks
    and split the linear system into independent connected components.

- [ ] **Hook `half_perimeter` & `shared_index_cost` (ATG §1–2) into contraction planning & index slicing.**
  - *How:* Instead of merely printing `perimeter_lower_bound` in `plan.summary()`,
    use per-hyperedge `half_perimeter(pts) * log2(d)` as:
    1. A **local-search / refinement objective** when optimizing node placements
       and contraction trees (comparing candidate hypergraph partitions and
       variable orders).
    2. A **slicing variable selector** (for future index slicing / outer-loop
       conditioning): variables whose removal yields the largest drop in
       `half_perimeter * log2(d)` across high-perimeter hyperedges are the best
       candidates to slice/condition on when a frontier exceeds RAM.
    3. A **pre-flight intractability / cost estimator** inside `explain()` and
       solver dispatch, warning when geometric cut cost already proves a linear
       sweep cannot fit in memory.

- [ ] **Hook `rank_lower_bound` (ATG Theorem 2.1) into an approximate / low-rank / modular solver mode.**
  - *How:* Today `twofoil` is 100% exact, so Theorem 2.1 has nowhere to act.
    Once approximate tensor-network contraction (SVD / MPS bond-dimension
    truncation or quantized fixed-point contraction) is added:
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
       instead of exponential frontier DP!

---

## 3. Long Term Solid Engineering Roadmap

To move `twofoil` from a charming Python prototype to a genuinely capable,
production-grade exact discrete inference & bounded-treewidth solver (and see
how far we can push the `hard/` brickwall benchmarks), the real leverage comes
from proven systems & algorithms engineering:

### Phase 1 (Month 1–2): Algorithmic Core — From Pathwidth to Treewidth & Decomposition
- [ ] **General tree-decomposition / junction-tree contraction engine** (replacing
  the linear-only sweep in `engine.py` and the treewidth-1-only `forest.py`).
  - Contract arbitrary hypergraphs along a **contraction tree** (treewidth, not
    pathwidth), which gives an exponential speedup on trees, planar-ish graphs,
    hierarchical Bayesian networks, and modular circuits.
- [ ] **Replace the 2D spring heuristic with real treewidth / contraction-order algorithms:**
  - Implement **Min-Fill**, **Min-Degree**, and **Greedy Contraction** in
    zero-dependency code (fast up to thousands of variables).
  - Add optional pluggable adapters for **FlowCutter**, **KaHyPar**, and
    **`cotengra`-style hypergraph partitioning + simulated annealing**.
- [ ] **Index slicing (dynamic outer-loop conditioning):**
  - When peak treewidth exceeds a memory budget (e.g., 2 GB RAM), automatically
    slice $k$ high-impact variables so the solver runs $2^k$ smaller contractions
    in bounded RAM (and embarrassingly in parallel across CPU cores).
- [ ] **Component caching + CDCL/unit-propagation preprocessing:**
  - Before contraction, run unit propagation, pure-literal/domain-arc consistency
    (AC-3 / GAC), equivalence merging, and dynamic connected-component splitting
    (core ideas from `SharpSAT-TD`, `Ganak`, and `d4`).

### Phase 2 (Month 2–4): Native Execution Engine (Rust / C++ Backend)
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

### Phase 3 (Month 4–6): Compilation Targets, Approximate Modes & Honest Benchmarking
- [ ] **Knowledge-compilation backend (BDD / SDD / d-DNNF):**
  - Follow the `Dice` / `d4` architecture: compile discrete probabilistic
    programs into canonical decision diagrams (BDD/SDD) or d-DNNF circuits so
    repeated queries (`marginals`, `sample`, `leakage`, sensitivity analysis)
    run in linear time in circuit size without re-running DP from scratch.
- [ ] **Approximate contraction & hybrid inference for high-treewidth models:**
  - Add **MPS / tensor-train SVD truncation** (gated by ATG Theorem 2.1
    `rank_lower_bound`) for continuous/probability queries where controlled
    approximation error is acceptable.
  - Add **importance sampling / SMC / collapsed Gibbs** guided by exact
    elimination of low-treewidth sub-components (Rao–Blackwellized inference).
- [ ] **Continuous benchmark suite against `hard/` and mature external solvers:**
  - Track wall time, peak RSS, and solved scale on `hard/` (`01_nonogram_25x25`,
    `02_random_3sat_100`, `03_cipher_64bit`, `04_grid_reliability_15x15`)
    alongside baselines from **OR-Tools CP-SAT**, **SharpSAT-TD / d4**,
    **cotengra**, and **Dice**.
  - Never claim speedups against naive brute-force enumeration alone; measure
    against real solvers and publish exact treewidth/memory limits honestly.
