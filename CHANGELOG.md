# Changelog

All notable engineering and user-facing changes to `twofoil` are documented in
this file. Open roadmap items live in [`TODO.md`](TODO.md).

## [Unreleased]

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
