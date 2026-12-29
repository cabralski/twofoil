# twofoil

> In Liu Cixin’s *Death’s End*, the dual-vector foil flattens 3D space into 2D. `twofoil` settles for flattening dynamic programs.

**Exact counting, distributions, sampling, Markov chains, and optimal policies for finite discrete Python programs.**

Write ordinary Python with discrete choices, weights, loops, and conditions. Whenever execution paths agree on everything the rest of the program still needs, `twofoil` merges them and adds their exact weights—turning spaces like $4^{48}$ DNA sequences, $6^{100}$ dice rolls, or $10^9$-step Markov chains into fast, exact computations.

Python 3.10+, **pure Python, zero runtime dependencies**. Inspired by Dan Piponi's [`dice-nine`](https://github.com/dpiponi/dice-nine) and OpenAI's [*Arithmetic Tensor Geometry*](https://github.com/openai/math/tree/main/preprints/Arithmetic-tensor-geometry-December-11-2026).

---

## This is not OR-Tools (and it's not meant to "solve")

`twofoil` is **not** a constraint solver, SAT/SMT solver, or MILP optimizer—and it is **not** meant to search for one feasible or optimal assignment to a large combinatorial puzzle, routing problem, or schedule.

- **Constraint / MILP solvers (OR-Tools CP-SAT, Gurobi, Z3)** search for *one* feasible or optimal solution using branch-and-bound, conflict-driven clause learning, or simplex. They intentionally prune away the rest of the search space.
- **`twofoil`** aggregates *every* valid execution path at once via exact dynamic programming. It shines when you need exact totals, distributions, tail probabilities, moments, generating functions, exact uniform sampling without rejection, posterior marginals, parameter sensitivities, information leakage, or exact finite-horizon expectimax policies.
- **Approximate inference engines (PyMC, NumPyro, Stan)** use MCMC, SMC, or variational inference for continuous or high-treewidth models. `twofoil` does **no** sampling-based approximation or truncation—every query is exact.

| What you need | Right tool |
| :--- | :--- |
| Exact distributions, rare tail probabilities, exact counts/masses, single-pass moments & covariance, generating functions, zero-rejection uniform/weighted sampling, combinatorial `rank`/`unrank`, posterior marginals, exact parameter sensitivity (`what_if`), Markov chain $M^n$ evolution, QIF leakage, or callable finite-horizon optimal policies | **`twofoil`** |
| Finding *one* feasible or optimal solution to scheduling, routing, packing, large SAT/CSP, or MILP | **OR-Tools CP-SAT / Gurobi / Z3** |
| Continuous or high-treewidth approximate Bayesian inference | **PyMC / NumPyro / Stan** |

---

## Install

```bash
pip install -e .
```

---

## Quick start

```python
import twofoil as tw

@tw.model
def budget(limit=2):
    x = tw.randint(0, 2, name="x")
    y = tw.randint(0, 2, name="y")
    tw.require(x + y <= limit)
    tw.mark("weighted_sum", 2 * x + y)
    return 2 * x + y

m = budget(2)
m.count()                          # 6 (unweighted satisfying assignments)
m.prob()                           # Fraction(2, 3) (exact by default on Model)
m.mean()                           # Fraction(2, 1) (single-pass dual numbers)
m.chance(lambda v: v >= 3)         # Fraction(1, 3)
d = m.dist()                       # Mapping-compatible Distribution
d.at_least(3)                      # Fraction(1, 3)
m.marginals()["x"]                 # Distribution({0: Fraction(1, 2), 1: Fraction(1, 3), 2: Fraction(1, 6)})
m.sample(3, replace=False, seed=0) # exact distinct samples, zero rejection
m.nth(0)                           # canonical lexicographic 0-th valid outcome
```

Every query also exists in functional form (`tw.count(fn)`, `tw.prob(fn)`, `tw.dist(fn)`, ...) and works on plain zero-argument functions, `TracedProgram`s, and `Model` instances alike.

See **[EXAMPLES.md](EXAMPLES.md)** for full code walkthroughs (48-bp DNA constructs, $6^{100}$ dice moments, `tw.mark()` & sensitivity, $10^9$-step Markov chains & absorbing processes, and callable optimal `Policy` objects) and **[examples/README.md](examples/README.md)** for all 12 runnable benchmark scripts.

---

## API Overview

### Modeling primitives

| Primitive | Role |
| :--- | :--- |
| `@tw.model` | Composable, lazily-traced `Model` with cached plans and exact-by-default fluent queries; inlines cleanly when called inside another `@tw.model` |
| `choose(domain, weights=...)` / `flip(p)` / `flip(a, b)` | Discrete choice (rational shorthand `flip(1, 3)` for `Fraction(1, 3)`) |
| `die(sides)` / `randint(lo, hi)` / `categorical(mapping)` / `iid(n, fn)` | Exact-by-default random-variable helpers |
| `decide(domain, mode="max"\|"min", name=..., state=...)` | Decision node optimized by `best()` (optional `state={...}` names state keys in `result.policy`) |
| `scan(step, init, steps)` / `until(step, init, stop, max_steps)` / `fold(fn, init, xs)` | Explicit state-evolution loops; stationary finite-state `scan()` / `until()` compile to exact transfer-matrix exponentiation ($M^n$) |
| `require(cond)` | Keep only execution paths where `cond` is truthy |
| `weight(val)` | Multiply path weight (number, expression, or formal `symbol("u")`) |
| `mark(name, expr=1)` | Query-independent additive statistic: zero frontier overhead in `count()`/`prob()`, lowered to `Poly` in `gf()` and `Dual` in single-pass `moments()`/`covariance()` |
| `where(cond, a, b)` / `case(...)` / `switch(...)` / `with when(cond):` | Symbolic conditionals and guarded `require` / `weight` / `mark` blocks |
| `abs`, `minimum`, `maximum`, `clip`, `all`, `any`, `isin`, `between`, `implies` | Everyday symbolic/concrete operations (plus matching `Expr` methods) |
| `@tw.lift` / `table(fn, *args, domain_size=...)` | Lift pure Python functions into concrete calls or symbolic `CALL` nodes |

Domain submodules: `tw.grid`, `tw.bits`, `tw.graph`, and `tw.regex`.

### Exact queries

| Query | What it computes |
| :--- | :--- |
| `count(prog, mod=None)` / `mass(prog)` | Exact sum of path weights (on `Model`: `count()` = unweighted satisfying assignments, `mass()` = weighted sum) |
| `prob(prog, exact=False)` / `chance(prog, pred)` | Constraint satisfaction probability $P(\text{constraints})$ vs. conditional event probability $P(\text{pred}(\text{out}) \mid \text{constraints})$ |
| `dist(prog, exact=False)` | Conditional `Distribution` (`Mapping`-compatible with `.mean()`, `.variance()`, `.at_least()`, `.at_most()`, `.between()`, `.given()`, `.map()`, ASCII/SVG views, and `FrozenDict` support for structured `dict` outputs) |
| `Model.given(pred)` / `Model.select(fn)` | Symbolic IR conditioning and output projection without materializing joint distributions |
| `moments(prog, order=2, mark=...)` / `expect` / `mean` / `variance` / `covariance` | Single-pass dual-number moments & covariance over outputs or `tw.mark()` statistics without materializing `dist()` |
| `cdf` / `quantile` / `entropy` | Exact cumulative probabilities, quantiles/medians, and Shannon entropy in bits |
| `marginals(prog, of="choices"\|"output"\|fn, value=...)` / `joint(prog, names)` | Single forward-backward pass posteriors over choices or structured derived outputs (`dict`, `tuple`, nested grids) |
| `sensitivity(prog)` / `report.what_if(name=new_p)` | Single-pass exact partial derivatives $\partial P(E)/\partial p_i$, elasticities, and $O(1)$ multilinear `what_if()` perturbations |
| `sample(prog, n=1, replace=True, seed=None)` | Exact zero-rejection sampling with (`replace=True`) or without (`replace=False`) replacement |
| `rank(prog, target)` / `unrank(prog, k)` / `nth(prog, k)` | Exact canonical trace-order combinatorial ranking and $O(\text{steps}\cdot|\mathcal{D}|)$ indexed lookup |
| `best(prog)` | Exact finite-horizon expectimax returning `BestResult(value, decisions, output, policy)` where `policy` is callable: `policy.action(name, **state)`, `policy.table()`, `policy.dist()`, and `policy.sample(n)` |
| `gf(prog, marks=None)` | Exact multivariate generating function over `tw.mark()` and/or `weight(tw.symbol(...))` |
| `leakage(prog)` | Exact Quantitative Information Flow (Shannon & min-entropy leakage) for `(secret, public)` models |
| `explain(prog)` / `plan(prog)` | Inspect the chosen algebraic strategy, schedule, and estimated frontier width without executing |

---

## How it works & limits

- **Strictly exact.** All arithmetic uses exact Python `int` and `Fraction` until a query explicitly asks for floats. Pass `return_stats=True` to inspect the chosen backend, runtime, and peak actual frontier states.
- **Automatic algebraic fastpaths.** Depending on model structure, `twofoil` dispatches to frontier DP (with bypass wires and reusable transitions), transfer-matrix exponentiation ($M^n$) for stationary `scan()` / `until()` loops, treewidth-1 forest belief propagation, abelian/linear coset elimination, NTT/WHT + CRT convolution, or Kirchhoff Matrix-Tree determinants for spanning trees.
- **Bounded by cut width.** Runtime and memory depend on how much information must stay live across a cut. Asking for the full joint distribution of 100 dependent variables is still exponential—use `.select()`, `tw.mark()`, or `marginals()` instead of returning entire histories.
- **Memory guardrails.** Call `tw.explain(model)` before running large models. Frontier sweeps cap live states at `max_frontier_states` (default `2_000_000`) and raise `FrontierTooWideError` rather than OOMing.

---

## Examples, Benchmarks & Tests

- **Examples:** [EXAMPLES.md](EXAMPLES.md) and [examples/README.md](examples/README.md)
- **Benchmarks:** [benchmarks/README.md](benchmarks/README.md) (`python -m benchmarks.suite --repeats 5`)
- **Changelog & Roadmap:** [CHANGELOG.md](CHANGELOG.md) and [TODO.md](TODO.md)
- **Tests:** install dev dependencies (`pip install -e ".[dev]"`) and run `pytest`. Differential tests check queries against an independent exhaustive interpreter (`pytest 'tests/test_reference.py::test_model[42]'`).

## License

MIT
