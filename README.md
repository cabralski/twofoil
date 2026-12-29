# twofoil

> In Liu Cixin’s *Death’s End*, the dual-vector foil flattens 3D space into 2D. `twofoil` settles for flattening tensors.

**Exact counting, sampling, and inference for Python programs.**

Write ordinary Python with choices and constraints. Whenever paths agree on everything the rest of the program still needs, `twofoil` merges them and adds their weights—so spaces like $4^{48}$ DNA sequences or $6^{100}$ dice rolls stay exact and tractable.

Python 3.10+, **zero runtime dependencies**. Inspired by Dan Piponi's [`dice-nine`](https://github.com/dpiponi/dice-nine) and OpenAI's [*Arithmetic Tensor Geometry*](https://github.com/openai/math/tree/main/preprints/Arithmetic-tensor-geometry-December-11-2026).

## Install

```bash
pip install -e .
```

Optional Rust engine (requires Cargo/maturin) for faster eligible frontier sweeps and dense contractions:

```bash
pip install ./rust
```

## Quick start

```python
import twofoil as tw

def budget():
    x = tw.choose(range(3), name="x")
    y = tw.choose(range(3), name="y")
    tw.require(x + y <= 2)
    return 2 * x + y

tw.count(budget)                       # 6
tw.prob(budget, exact=True)            # Fraction(2, 3)
tw.expect(budget)                      # Fraction(2, 1)
tw.marginals(budget, exact=True)["x"]  # {0: 1/2, 1: 1/3, 2: 1/6}
tw.maximize(budget).assignment         # {'x': 2, 'y': 0}
tw.sample(budget, n=3, seed=0)         # [3, 2, 3]
```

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

print(f"{tw.count(dna_construct, use_crt=True):,}")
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

def hundred_d6():
    total = 0
    for _ in range(100):
        total = total + tw.choose(range(1, 7))
    return total

m = tw.moments(hundred_d6, order=4)
print(m.mean, m.variance, round(m.kurtosis, 6))  # 350 875/3 -0.012686
```

See [examples/](examples/README.md) for more models: generating functions, DNA motif design, error-correcting codes, network reliability, decision problems, side-channel leakage, and Rust benchmarks.

## API

### Modeling primitives

| Primitive | Role |
| :--- | :--- |
| `choose(domain, weights=...)` / `flip(p)` | Branch over discrete values |
| `decide(domain, mode="max"\|"min")` | Decision node optimized by `best()` |
| `require(cond)` | Keep only paths where `cond` is true |
| `weight(val)` | Multiply path weight (number, expression, or `symbol("u")`) |
| `where(cond, a, b)` / `with when(cond):` | Conditional values and guarded constraints/weights |

Domain helpers live in `tw.grid`, `tw.bits`, `tw.graph`, and `tw.regex`.

### Queries

| Query | What it computes |
| :--- | :--- |
| `count(prog, mod=None)` | Exact sum of path weights (optionally modulo `mod`) |
| `prob(prog, exact=False)` | Probability of satisfying all constraints |
| `dist(prog, exact=False)` | Conditional distribution of the return value |
| `expect`, `variance`, `moments`, `cdf`, `quantile`, `entropy` | Output summary statistics |
| `marginals(prog)` / `joint(prog, names)` | Posterior distributions over choices |
| `sample(prog, n=1, seed=None)` | Exact independent samples |
| `solve(prog)` / `solutions(prog, limit=None)` | Feasible assignments via DFS (no frontier table) |
| `minimize(prog)` / `maximize(prog)` | Global optimum and assignment over all variables |
| `best(prog)` | Expectimax over chance outcomes and `decide()` nodes |
| `gf(prog)` | Exact multivariate generating function over `symbol(...)` |
| `leakage(prog)` | Information-leakage metrics for `(secret, public)` models |
| `compile_circuit(prog)` | Compile once to a d-DNNF/BDD for fast repeated queries (`marginals`, `sensitivity`, `what_if`, ...) |
| `explain(prog)` / `plan(prog)` | Inspect the chosen strategy, backends, and estimated frontier width |
| `approx_count`, `approx_prob`, `approx_dist` | Opt-in SVD, MPS, and Rao–Blackwellized approximations |

## How it works & limits

- **Exact by default.** Arithmetic uses exact integers and `Fraction` until a query asks for floats. Pass `return_stats=True` to see the chosen backend, runtime, and peak frontier size.
- **Automatic strategy selection.** Depending on model structure, `twofoil` picks among frontier DP, tree/junction-tree contraction, linear/abelian elimination, NTT/WHT + CRT, Kirchhoff Matrix-Tree (spanning trees), or the optional Rust engine.
- **Bounded by cut width.** Runtime and memory depend on how much information must stay live across a cut (pathwidth/treewidth). Asking for the full joint distribution of 100 rolls is still exponential.
- **Memory guardrails.** Call `tw.explain(model)` before running large models. Frontier sweeps cap state counts at `max_frontier_states` (default `2_000_000`) and raise `FrontierTooWideError` rather than OOMing; use `tw.solve()` or `approx_*` when exact width is too large.

## Benchmarks & tests

- **Benchmarks:** see [benchmarks/README.md](benchmarks/README.md) (`python -m benchmarks.suite --group all --repeats 5 --measure-rss`).
- **Tests:** install dev dependencies (`pip install -e ".[dev]"`) and run `pytest`. Differential tests check queries against an independent exhaustive interpreter (`pytest 'tests/test_reference.py::test_model[42]'`).

## License

MIT
