# twofoil

> In Liu Cixin’s *Death’s End*, the dual-vector foil flattens 3D space into 2D. `twofoil` settles for flattening dynamic programs.

**Exact counting, distributions, sampling, and expectimax for discrete Python programs.**

Write ordinary Python with discrete choices, weights, and conditions. Whenever execution paths agree on everything the rest of the program still needs, `twofoil` merges them and adds their exact weights—so spaces like $4^{48}$ DNA sequences or $6^{100}$ dice rolls stay exact and tractable.

Python 3.10+, **pure Python, zero runtime dependencies**. Inspired by Dan Piponi's [`dice-nine`](https://github.com/dpiponi/dice-nine) and OpenAI's [*Arithmetic Tensor Geometry*](https://github.com/openai/math/tree/main/preprints/Arithmetic-tensor-geometry-December-11-2026).

## When to use `twofoil` (and when not to)

| Problem | Right tool |
| :--- | :--- |
| Exact distributions, tail probabilities, moments, entropy, generating functions, exact uniform sampling without rejection, posterior marginals, side-channel leakage, or finite-horizon expectimax over discrete programs | **`twofoil`** |
| Finding *one* feasible or optimal assignment for scheduling, routing, large SAT/CSP, or MILP | **OR-Tools CP-SAT / Gurobi / Z3** |
| Continuous or high-treewidth approximate Bayesian inference (MCMC / VI / HMC) | **PyMC / NumPyro / Stan** |

`twofoil` is **not** a constraint solver or an approximate inference engine. It is an exact frontier dynamic-programming compiler for discrete generative programs.

## Install

```bash
pip install -e .
```

## Quick start

```python
import twofoil as tw

@tw.model
def budget(limit=2):
    x = tw.randint(0, 2, name="x")
    y = tw.randint(0, 2, name="y")
    tw.require(x + y <= limit)
    return 2 * x + y

m = budget(2)
m.count()                     # 6 (unweighted satisfying assignments)
m.prob()                      # Fraction(2, 3) (exact by default on Model)
m.mean()                      # Fraction(2, 1)
m.chance(lambda v: v >= 3)    # Fraction(1, 3)
d = m.dist()                  # Mapping-compatible Distribution
d.at_least(3)                 # Fraction(1, 3)
m.marginals()["x"]            # Distribution({0: Fraction(1, 2), 1: Fraction(1, 3), 2: Fraction(1, 6)})
m.sample(3, seed=0)           # [3, 2, 3]
```

The functional API (`tw.count(fn)`, `tw.prob(fn)`, `tw.dist(fn)`, ...) works on both plain functions and `Model` instances.

## Examples

### Design a 48-base DNA construct ($4^{48} \approx 7.9 \times 10^{28}$ sequences)

Count and uniformly sample 48-bp DNA sequences that start with `ATG`, end with a stop codon, avoid restriction sites and 4-base homopolymers, and have exact 50% GC content:

```python
import twofoil as tw

ALPHABET = ("A", "C", "G", "T")
FORBIDDEN = ("GAATTC", "GGATCC", "AAGCTT", "AAAA", "TTTT", "CCCC", "GGGG")

def dna_construct():
    seq = [tw.choose(ALPHABET, name=f"nt_{i}") for i in range(48)]
    tw.regex.require_matches(seq, "ATG[ACGT]+(TAA|TAG|TGA)", ALPHABET)
    tw.regex.require_forbid_any(seq, FORBIDDEN, ALPHABET)
    gc = 0
    for i, base in enumerate(seq):
        gc = gc + tw.where((base == "G") | (base == "C"), 1, 0)
        tw.require(gc <= 24)
        tw.require(gc + (47 - i) >= 24)
    tw.require(gc == 24)
    return seq

print(f"{tw.count(dna_construct):,}")
for s in tw.sample(dna_construct, n=2, seed=2026):
    print("".join(s))
```

```text
3,998,997,089,064,606,781,656,616
ATGGTAGGTGAATGTTTACTAGGGTACGACGTCCGTGTGTCGGTCTAG
ATGTTTCCAGTCCGGCAAGCGGGTACGGCGAGTTTAGGCAATATATAG
```

### Exact moments of 100 dice ($6^{100}$ paths)

```python
import twofoil as tw

@tw.model
def dice(n, sides=6):
    return sum(tw.iid(n, lambda: tw.die(sides)))

m = dice(100).moments(order=4)
print(m.mean, m.variance, round(m.kurtosis, 6))  # 350 875/3 -0.012686
```

See [examples/](examples/README.md) for more models: composable `@tw.model` pipelines, generating functions, DNA motif design, error-correcting codes, network reliability, decision problems, and side-channel leakage.

## API

### Modeling primitives

| Primitive | Role |
| :--- | :--- |
| `@tw.model` | Composable, lazily-traced `Model` with cached plans and exact-by-default fluent queries |
| `choose(domain, weights=...)` / `flip(p)` / `flip(a, b)` | Branch over discrete values (rational shorthand `flip(1, 3)`) |
| `die(sides)` / `randint(lo, hi)` / `categorical(mapping)` / `iid(n, fn)` | Exact-by-default random-variable helpers |
| `decide(domain, mode="max"\|"min")` | Decision node optimized by `best()` |
| `require(cond)` | Keep only paths where `cond` is true |
| `weight(val)` | Multiply path weight (number, expression, or `symbol("u")`) |
| `where(cond, a, b)` / `case(...)` / `switch(...)` / `with when(cond):` | Conditional values and guarded constraints/weights |
| `abs`, `minimum`, `maximum`, `clip`, `all`, `any`, `isin`, `between`, `implies` | Everyday symbolic ops (and matching `Expr` methods) |
| `@tw.lift` / `table(fn, *args, domain_size=...)` | Lift pure Python functions into concrete calls or symbolic `CALL` nodes |

Domain helpers live in `tw.grid`, `tw.bits`, `tw.graph`, and `tw.regex`.

### Queries

| Query | What it computes |
| :--- | :--- |
| `count(prog, mod=None)` / `mass(prog)` | Exact sum of path weights (on `Model`: `count()` = unweighted solutions, `mass()` = weighted sum) |
| `prob(prog, exact=False)` / `chance(prog, pred)` | Constraint satisfaction probability vs. conditional event probability $P(\text{pred}(\text{out}) \mid \text{constraints})$ |
| `dist(prog, exact=False)` | Conditional `Distribution` (`Mapping`-compatible, supports `.mean()`, `.at_least()`, `.given()`, `.map()`, ASCII/HTML views, structured `dict` outputs) |
| `Model.given(pred)` / `Model.select(fn)` | Symbolic IR conditioning and projection without materializing joint distributions |
| `expect`, `variance`, `moments`, `cdf`, `quantile`, `entropy` | Output summary statistics (`expect(prog, fn)` projects symbolically) |
| `marginals(prog)` / `joint(prog, names)` | Posterior distributions over choices |
| `sample(prog, n=1, seed=None)` | Exact independent samples |
| `best(prog)` | Exact expectimax over chance outcomes and `decide()` nodes |
| `gf(prog)` | Exact multivariate generating function over `symbol(...)` |
| `leakage(prog)` | Exact Shannon and min-entropy leakage for `(secret, public)` models |
| `explain(prog)` / `plan(prog)` | Inspect the chosen strategy and estimated frontier width |

## How it works & limits

- **Strictly exact.** Arithmetic uses exact integers and `Fraction` until a query asks for floats. Pass `return_stats=True` to see the chosen strategy, runtime, and peak actual frontier size.
- **Automatic algebraic acceleration.** Depending on model structure, `twofoil` uses frontier DP (with bypass wires and reusable transitions), treewidth-1 forest belief propagation, abelian/linear elimination, NTT/WHT + CRT convolution, or Kirchhoff Matrix-Tree determinants (spanning trees).
- **Bounded by cut width.** Runtime and memory depend on how much information must stay live across a cut. Asking for the full joint distribution of 100 rolls is still exponential.
- **Memory guardrails.** Call `tw.explain(model)` before running large models. Frontier sweeps cap state counts at `max_frontier_states` (default `2_000_000`) and raise `FrontierTooWideError` rather than OOMing.

## Benchmarks & tests

- **Benchmarks:** see [benchmarks/README.md](benchmarks/README.md) (`python -m benchmarks.suite --repeats 5`).
- **Tests:** install dev dependencies (`pip install -e ".[dev]"`) and run `pytest`. Differential tests check queries against an independent exhaustive interpreter (`pytest 'tests/test_reference.py::test_model[42]'`).

## License

MIT
