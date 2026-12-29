# twofoil

> In Liu Cixin’s *Death’s End*, the dual-vector foil is a weapon of mass destruction that flattens space from three dimensions to two. `twofoil` settles for flattening tensors.

**`twofoil`** is a zero-dependency Python library for counting, sampling, and inference. It compiles Python programs into frontier dynamic programs over tensor networks, inspired by Dan Piponi's [`dice-nine`](https://github.com/dpiponi/dice-nine) and OpenAI's [*Arithmetic Tensor Geometry*](https://github.com/openai/math/tree/main/preprints/Arithmetic-tensor-geometry-December-11-2026).

Describe choices and constraints in Python. When paths agree on every value the remaining computation needs, `twofoil` can merge them and add their weights. For example, if only the sum of two six-sided dice matters, all six ways to roll a 7 can share one state.

| Problem | Possibilities before constraints |
| :--- | ---: |
| 10×6 Nonogram | $2^{60} \approx 1.15 \times 10^{18}$ |
| 48-base DNA sequence | $4^{48} \approx 7.92 \times 10^{28}$ |
| 100 rolls of a six-sided die | $6^{100} \approx 6.53 \times 10^{77}$ |
| 200 rolls of a d6 and a d4 together | $24^{200} \approx 1.10 \times 10^{276}$ |

See the [worked examples](examples/README.md) for runnable models, including network reliability, generating functions, and decision problems.

---

## Install

```bash
pip install -e .
```

Requires Python 3.10+ and **zero runtime dependencies**.

### Optional Rust engine

From a source checkout with Rust and Cargo installed, build the separate
PyO3 extension in the same Python environment. The build uses maturin.

```sh
python -m pip install ./rust
python -c "import twofoil as tw; print(tw.native_info())"
```

`count()`, `prob()` and `dist()` can run eligible frontier sweeps in Rust.
The default planner still considers specialized algorithms such as forest
contraction. Use `return_stats=True` to see which engine ran.

```python
import twofoil as tw

def dice():
    a = tw.choose(range(1, 7))
    b = tw.choose(range(1, 7))
    tw.require(a + b == 7)
    return a

with tw.use_native(False):
    expected = tw.count(dice, backend="frontier")

if tw.native_available():
    result, stats = tw.count(dice, backend="native", return_stats=True)
    assert result == expected == 6
    print(stats.execution_engine)

assert tw.count(dice, backend="dense") == 6
```

- `backend="frontier"` allows automatic Python fallback. `backend="native"`
  requires the extension and raises an error for unsupported models. Use
  integer or Boolean domains, supported arithmetic or lookup tables, and
  scalar outputs for distributions. General Python callbacks, nested outputs
  and oversized register values can require fallback.
- Rust uses checked integer arithmetic and parallel CRT for large bounded
  counts. `use_crt=False` allows a single arbitrary-precision pass.
  `prob()` and `dist()` can scale rational weights to integers. Pass
  `exact=True` for fractions. For parallel count slices, use
  `slice_vars=["name"]` or `slicing="auto"` with `workers=...`.
- `backend="dense"` contracts flat tensors for small, densely connected
  factors. It supports exact counts and fractions, with a Python fallback.
  Floating-point queries can use Rust's faer matrix multiplication.
  Dense contraction is opt-in and does not support slicing. Inspect
  `tw.compile_dense_plan(dice, keep_output=True)` before materializing large factors.

Run [the frontier benchmark](examples/09_native_frontier.py) with
`python examples/09_native_frontier.py`. It checks equal counts, reports
median end-to-end times, and measures peak process RSS separately on Linux.

## Solve a Nonogram

Which of the $2^{60}$ possible boards fits all the clues? Each clue lists the lengths of consecutive runs of filled cells, so `[2, 2]` means two pairs separated by at least one empty cell.

```python
import twofoil as tw

def rocket():
    grid = tw.grid.make_grid(10, 6, (0, 1))
    rows = [[2], [4], [4], [2, 2], [6], [6], [4], [1, 1], [2, 2], [1, 1]]
    cols = [[3, 2], [8], [3, 3], [3, 3], [8], [3, 2]]
    for r, clue in enumerate(rows):
        tw.grid.require_runs(tw.grid.row(grid, r), clue)
    for c, clue in enumerate(cols):
        tw.grid.require_runs(tw.grid.col(grid, c), clue)
    return grid

print(tw.count(rocket))  # 1
for row in tw.sample(rocket, n=1, seed=42)[0]:
    print("".join("██" if cell else "··" for cell in row))
```

```text
1
····████····
··████████··
··████████··
████····████
████████████
████████████
··████████··
··██····██··
████····████
██········██
```

## When does it slow down?

Time and memory depend on how many distinct states survive at each step. If every choice must stay in memory, the number of states can grow exponentially. For 100 six-sided dice, the sum has just 501 possible values. Asking for the full joint distribution of all rolls requires $6^{100}$ entries.

Use `tw.explain(model)` to inspect the plan. Its frontier width is an estimate. Frontier-DP queries guard against runaway memory with `max_frontier_states` (default `tw.DEFAULT_MAX_FRONTIER_STATES = 2_000_000`), optional `memory_budget_mb`, and optional pre-flight `max_cut_bits`, raising `tw.FrontierTooWideError` with the bottleneck variables when exceeded (pass `max_frontier_states=None` to disable the cap, or use `tw.solve()` / `tw.solutions()` for DFS search without building a frontier). Measure runtime and memory on your model.

### Nested paths and decisions

`when()` guards constraints and weights. Every `choose()` still creates a variable. To count only active paths through a tree, give each inactive choice one legal value. For example, a routing mask can be zero when inactive and select left, right, or both when active.

- For integer counts with unary and pairwise constraints forming a forest, Twofoil can contract leaves first. Each child sends its parent one count per parent value. This handles treewidth one. Cyclic graphs and wider constraints still use a frontier sweep.
- For repeated integer rounds, `count()` and `best()` can reuse the transitions from a live state to the next branch. The cache belongs to one query. Decisions still see earlier chance outcomes in trace order. Callbacks and explicit weight factors use the general engine.

Use `tw.explain(model, query="count")` or `tw.explain(model, query="best")` to see which strategy applies. `tw.plan()` describes the linear sweep.

The [nested-path benchmark](examples/08_nested_paths.py) checks every answer against a separate recurrence. Runtime includes tracing, planning and execution. The memory pass measures peak Python allocations separately.

```sh
python examples/08_nested_paths.py              # median of five runs
python examples/08_nested_paths.py --memory
python examples/08_nested_paths.py --large      # 2,047 junctions, 1,000 steps, 256 decisions
```

---

## The Unified API

### 5 Modeling Primitives
| Primitive | Role |
| :--- | :--- |
| `choose(domain, weights=...)` | Fork execution over all values in `domain` (or `flip(p)` for Bernoulli) |
| `decide(domain, mode="max"\|"min")` | Player / adversary decision node optimized by `best()` |
| `require(cond)` | Prune every path where `cond` is false |
| `weight(val)` | Multiply the path weight (number, formal `symbol("u")`, or `Expr`) |
| `where(cond, a, b)` / `with when(cond):` | Conditional values, guarded `require`, and guarded `weight` |

### Queries
| Verb | Backend / Technique |
| :--- | :--- |
| `count(prog, mod=None, backend="auto", ...)` | Sum of path weights. Automatically selects Kirchhoff Matrix-Tree (spanning trees), forest contraction, general junction-tree contraction (`backend="tree"`), dynamic factored frontier (`backend="factored"`), reusable transitions, or frontier DP; also supports `backend="native"`, `"dense"`, `"circuit"`, and exact index slicing (`slicing="auto"`, `workers=...`) |
| `prob(prog, exact=False, backend="auto", ...)` | Probability of satisfying all constraints (including explicit weight factors); supports `backend="auto"\|"frontier"\|"tree"\|"factored"\|"native"\|"dense"\|"circuit"`, Matrix-Tree, forest contraction, and `slicing="auto"` |
| `dist(prog, exact=False, backend="auto", ...)` | Conditional distribution of the return value, with NTT/WHT acceleration, junction-tree BP (`backend="tree"`), dynamic factored frontiers (`backend="factored"`), knowledge-compiled circuits (`backend="circuit"`), and `slicing="auto"` |
| `expect(prog)`, `variance(prog)` | Exact mean and population variance as fractions |
| `cdf(prog, exact=False)` | Ordered mapping from each output to its cumulative probability |
| `quantile(prog, q)` | First supported output whose cumulative probability reaches $q$, for $0 \le q \le 1$ |
| `entropy(prog)` | Shannon entropy of the output in bits, as a float |
| `marginals(prog, exact=False, backend="auto")` | Posterior distribution of each choice by name via shared forward-backward, two-pass junction-tree BP (`backend="tree"`), or compiled circuits (`backend="circuit"`) |
| `joint(prog, names=None, exact=False)` | Posterior over tuples of choice values in requested order, defaulting to trace order |
| `solve(prog)`, `solutions(prog, limit=None)` | One feasible assignment or a lazy iterator over distinct feasible assignments |
| `minimize(prog)`, `maximize(prog)` | Optimize the numeric return over all choices and decisions, returning an `Optimum` with `.value` and `.assignment` |
| `sample(prog, n=1, seed=None, backend="auto")` | Exact independent sampling via forward-backward partition DP, ancestral junction-tree sampling (`backend="tree"`), or compiled circuits (`backend="circuit"`) |
| `gf(prog, backend="auto", ...)` | Exact multivariate generating function over the polynomial semiring (supports `backend="tree"\|"factored"` and `slicing="auto"`) |
| `moments(prog, order=2)` | Exact raw moments, mean and variance. Standard deviation, skewness and excess kurtosis use floats |
| `best(prog)` | Expectimax over chance outcomes and decisions, with one example trajectory |
| `leakage(prog, backend="auto")` | Floating-point information metrics from an exact joint distribution (supports `backend="circuit"` and `CompiledCircuit.leakage()` parameter sweeps) |
| `compile_circuit(prog, keep_output=True, ...)` | Compile once into a canonical smooth d-DNNF / BDD `CompiledCircuit` so repeated `count`, `prob`, `dist`, `marginals`, `sample`, `leakage`, `condition`, `sensitivity`, and `what_if` queries run in linear $O(\|C\|)$ time |
| `plan(prog, backend="auto", planner="auto", ...)` | Inspect unified backend selection (`backend="auto"\|"frontier"\|"tree"\|"factored"\|"native"\|"dense"\|"circuit"`), candidate planners (`planner="auto"\|"light"\|"heavy"\|"gaussian"\|"geometric"\|"greedy"\|"min_fill"\|"trace"`), preprocessing summary, estimated RAM, bypass wires, abelian trellis cut rank, and ATG bounds |
| `explain(prog, query=None, backend="auto", ...)` | Print-friendly description of the planned strategy, side-by-side candidate backends and planners, preprocessing reductions, ATG geometric/matroid/Theorem-2.1 bounds (`eps=...`), and model size |
| `approx_count` / `approx_prob` / `approx_dist` | Opt-in approximate modes (`method="svd"\|"mps"\|"rb_is"\|"rb_smc"`): SVD-truncated frontier, bond-bounded MPS (`mps_count`/`mps_prob`/`mps_dist`, gated by ATG Theorem 2.1), and Rao–Blackwellized IS / SMC / collapsed Gibbs (`rb_importance_sample`, `rb_smc`, `rb_collapsed_gibbs`, `select_exact_cutset`) |

### Inference and search

```python
import twofoil as tw

def budget():
    x = tw.choose(range(3), name="x")
    y = tw.choose(range(3), name="y")
    tw.require(x + y <= 2)
    return 2 * x + y

model = tw.trace(budget)
print(tw.explain(model))
print(tw.marginals(model, exact=True)["x"])  # 0, 1, 2 with probabilities 1/2, 1/3, 1/6
print(tw.joint(model, ["y", "x"], exact=True)[0, 2])  # 1/6
print(tw.expect(model), tw.variance(model))  # 2 5/3
print(tw.quantile(model, 0.5))  # 2
print(tw.maximize(model).assignment)  # {'x': 2, 'y': 0}
print(list(tw.solutions(model, limit=2)))
```

- Unnamed variables use `choice_0`, `choice_1`, … by position among all choices and decisions. Names must be unique for queries that use them. Search works even when the model returns nothing.
- Use `exact=True` for rational probabilities. Numeric choice weights must be finite and nonnegative with positive total. Explicit `weight()` factors multiply path mass, so `prob()` can exceed one. With fractional weights, `count()` can return a `Fraction`. Modular evaluation requires invertible denominators.
- Search and optimization consider positive-mass assignments. Weights do not scale the objective. Both optimizers control every variable regardless of `decide(mode=...)`. Use `best()` to average chance outcomes and respect decision modes.
- An infeasible model gives `None` from `solve()`, an empty iterator from `solutions()`, and empty distributions. Optimizers, scalar statistics and positive-size sampling raise `ValueError`.
- Distribution keys use tuples for nested lists. Samples preserve lists. A full joint distribution can grow exponentially. Pass selected names to `joint()` or use `marginals()` for individual probabilities.
- `explain()` traces and plans without running the model's table functions. It defaults to `best` for decisions, `dist` for a return value, and `count` otherwise. Set `query` to one of those names or `prob`, `sample`, `marginals`, `solve`, `minimize`, `maximize`. Frontier width is a heuristic estimate. The path count precedes pruning. Pass `return_stats=True` to execution queries (`count`, `prob`, `dist`, `joint`, `marginals`, `sample`, `gf`, `best`, `minimize`, `maximize`) to receive `(result, ExecutionStats)` with planning/execution time, peak actual frontier states, expanded states, and merged states.
- For graph reliability (`twofoil.graph`), call `tw.graph.order_edges(edges, terminals=(src, dst))` before `edge_choices()` and `require_connected()` to optimize streaming edge order under the exact active-vertex Bell-number frontier scorer (`tw.graph.score_edge_order()`). Use `tw.graph.require_spanning_tree(edges, active_edges)` for exact spanning-tree constraints, which automatically dispatches pure `count()`, `prob()`, and `marginals()` queries to an $O(|V|^3)$ Kirchhoff Matrix-Tree determinant fastpath while `explain()` reports ATG Appendix B `matroid_capacity` bounds.

Run `python -m pytest` with the `dev` extra installed. The differential tests compare optimized queries with an independent interpreter on 1,000 small models. Reproduce an individual seed with `python -m pytest 'tests/test_reference.py::test_model[42]'`.

Run the [continuous benchmark suite](benchmarks/README.md) with `python -m benchmarks.suite --group all --repeats 5 --measure-rss` to reproduce timing, peak actual frontier entries, separate-subprocess RSS, knowledge-compilation amortization, approximate errors, `hard/` brickwall cut-width limits, and optional external solver comparisons (OR-Tools CP-SAT, SharpSAT-TD / d4, cotengra, Dice).

---

## Quick Examples

### 1. Dice Moments ($6^{100}$ paths)
```python
import twofoil as tw

def hundred_d6():
    total = 0
    for _ in range(100):
        total = total + tw.choose(range(1, 7))
    return total

m = tw.moments(hundred_d6, order=4)
print(m.mean, m.variance, m.kurtosis)   # 350 875/3 -0.012685714285714855
```

### 2. Exact Generating Functions (Catalan Numbers via Dyck Paths)
```python
import twofoil as tw

def dyck_paths():
    u = tw.symbol("u")
    h = 0
    for _ in range(10):
        step = tw.choose((-1, 1))
        h = h + step
        tw.require(h >= 0)
        with tw.when(step == 1):
            tw.weight(u)
    tw.require(h == 0)

print(tw.gf(dyck_paths))   # 42*u^5  (C_5 = 42)
```

### 3. Abelian Coset Elimination & Exact Linear-Code Counting
```python
import twofoil as tw

def hamming_7_4():
    x = tw.bits.bits(7)
    H = [
        [1, 0, 1, 0, 1, 0, 1],
        [0, 1, 1, 0, 0, 1, 1],
        [0, 0, 0, 1, 1, 1, 1],
    ]
    tw.bits.require_parity_checks(x, H)
    return x

print(tw.plan(hamming_7_4))   # eliminates 3 parity bits into deterministic rules (Lemma A.4)
print(tw.count(hamming_7_4))  # 16
print(tw.sample(hamming_7_4, n=3, seed=0))
```

For fixed-width sums, pack independent bits to avoid materializing a large choice domain. Twofoil keeps the carries when decoding the forced bits.

```python
import twofoil as tw

def byte_sum():
    x = tw.bits.to_int(tw.bits.bits(8, prefix="x"))
    y = tw.bits.to_int(tw.bits.bits(8, prefix="y"))
    tw.require((x + y) % 256 == 3)
    return x, y

print(tw.explain(byte_sum, query="prob"))  # 8 forced bits
print(tw.prob(byte_sum, exact=True))       # 1/256
```

`prob()` includes the original prior of every forced choice. The plan records eliminated uniform domain sizes in `eliminated_uniform_domain_sizes`. For numeric weighted choices, the decoded value selects its original weight. A `when()` constraint becomes unconditional only once the guard is proven true.

`tw.successive_digits(H, rhs, order, modulus)` also accepts composite moduli. A digit size of one gives an affine decoding rule. For example, `2*x == 2 (mod 4)` still permits two values, so the compiler keeps a residual check. An impossible system has `code_size == 0`.

### 4. Information Leakage with 4-Bit Wraparound
```python
import twofoil as tw

def noisy_nibble():
    secret = tw.choose(range(16))
    noise = tw.choose((-1, 0, 1), weights=(1, 2, 1))
    public = (secret + noise) & 0xF
    return (secret, public)

rep = tw.leakage(noisy_nibble)
print(f"Leaked {rep.shannon_leakage:.3f} / {rep.prior_entropy:.3f} bits")
```

### 5. Standalone Arithmetic Tensor Geometry Primitives
```python
import twofoil as tw

# Half-perimeter of unit equilateral triangle = 3/2 (ATG Section 1.1)
tri = [(0, 0), (1, 0), (0.5, 3**0.5 / 2)]
assert abs(tw.half_perimeter(tri) - 1.5) < 1e-12

# Theorem 2.1: two-error flattening rank lower bound (Frobenius eps + 2^q wrap-around)
print(tw.rank_lower_bound(cut_rank=1024, eps=0.1, frac_bits=4, mod_bits=64))

# Theorem A.1: exact Forney-Trott cut rank of an abelian code
H = [[1, 1, 1]]  # parity code {a ^ b ^ c == 0}
print(tw.abelian_cut_rank(H, subset=[0], modulus=2))  # 2

# Appendix B, Theorem B.1: logistic-matroid capacity of two parallel columns at distance 1 (= 1 bit)
print(tw.matroid_capacity([[1.0], [1.0]], [[0.0], [1.0]], trials=4000, seed=0))
```

---

## Compiler Architecture (ATG Passes)

1. **Abelian Coset / Successive-Digit Pass** (*ATG Appendix A, Lemma A.4*) — detects binary equality and inequality, packed bit equalities, XOR, and modular linear constraints. It decodes forced choices and revisits guards after each round of elimination.
2. **Multi-Start, Gaussian Sweep & Time-Budgeted Linear-Order Planner** (*ATG §2, Gaspers Gaussian Sweeps, ArcTN*) — builds a linear-time bit-weighted hypergraph (capturing both small-support constraints and streaming automaton chains), evaluates trace, reverse-trace, 2D spectral/half-perimeter sweep, greedy min-frontier-increase, min-fill/min-degree, correlated primal-shell Gaussian sweeps (`twofoil.gaussian`), and time-budgeted linear-order optimization (`twofoil.optimizer`: randomized greedy, $O(\text{deg})$ adjacent swaps, bottleneck relocation, block reversals, exact two-pass Held-Karp window DP, simulated annealing, and parallel tempering with adaptive stopping), selectable via `planner="auto" | "light" | "heavy" | "gaussian" | "geometric" | "greedy" | "min_fill" | "trace"` and `planning_budget_ms=...`, scored by work-aware schedule cost $(\max_t B_t,\; \log_2 \sum_t 2^{B_t},\; \sum_t B_t)$ on the full DAG simulator. For graph streaming, `tw.graph.order_edges()` optimizes edge order pre-trace via greedy, 2D spectral, Gaussian sweeps, and local refinement scored by exact active-vertex Bell-number frontier bounds.
3. **CSE, Demand-Driven Pruning, Liveness & Bypass-Wire Factoring** (*ATG §17*) — deduplicates pure built-in ops during tracing, fires `require`/`weight` cones as early as possible while deferring or rematerializing cheap derived ops just-in-time so they do not bloat the frontier, immediately projects out dead variables to merge identical states, and factors untouched bypass wires out of inner forward phases while memoizing identical active boundaries.
4. **NTT / WHT Local Diagonalization + CRT** (*ATG Appendix A, p. 93*) — evaluates exact counts over NTT-friendly primes (`998244353`, `469762049`, `167772161`, ...) and accelerates independent additive/XOR folds via exact Number Theoretic / Walsh–Hadamard transforms.

---

## License

MIT
