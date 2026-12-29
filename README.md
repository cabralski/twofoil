# twofoil

> In Liu Cixin’s *Death’s End*, the dual-vector foil is a weapon of mass destruction that flattens space from three dimensions to two. `twofoil` settles for flattening tensors.

**`twofoil`** is a zero-dependency Python library that compiles ordinary imperative Python programs into **exact frontier-DP tensor networks** over pluggable semirings, inspired by Dan Piponi's [`dice-nine`](https://github.com/dpiponi/dice-nine) and OpenAI's [*Arithmetic Tensor Geometry*](https://github.com/openai/math).

Write short Python code with branches and `require(...)` constraints — `twofoil` flattens astronomical path spaces ($10^{50}+$) into exact answers in milliseconds:

* **Probabilistic programs & dice** (`dist`, `moments`)
* **2D puzzles & grids** — Nonograms, Minesweeper, Lights Out (`count`, `sample`, `twofoil.grid`)
* **Ciphers, codes & `#SAT`** — differential trails, Hamming codes, GF(2) parity (`count(mod=2)`, `twofoil.bits`)
* **Generating functions** — Dyck paths, partitions, lattice walks (`gf`, `symbol`)
* **Constrained strings & DNA** — regex DFAs, forbidden motifs, GC-content (`twofoil.regex`)
* **Network reliability & graph invariants** — exact $s$-$t$ connectivity (`twofoil.graph`)
* **Imperfect-information games & optimization** — exact Expectimax / Tropical DP (`decide`, `best`)
* **Quantitative information flow** — exact Shannon & min-entropy leakage (`leakage`)

---

## Install

```bash
pip install -e .
```

Requires Python 3.10+ and **zero runtime dependencies**.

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

### 9 Query Verbs
| Verb | Backend / Technique |
| :--- | :--- |
| `count(prog, mod=None)` | Exact path count via CRT over NTT-friendly primes (or fast mod-$p$ evaluation) |
| `prob(prog, exact=False)` | Exact probability that all `require(...)` constraints hold |
| `dist(prog, exact=False)` | Exact probability distribution (with NTT/WHT fastpath for independent folds) |
| `sample(prog, n=1, seed=None)` | Exact independent sampling via forward-backward partition DP |
| `gf(prog)` | Exact multivariate generating function over the polynomial semiring |
| `moments(prog, order=2)` | Exact mean, variance, skewness, kurtosis in one pass via dual numbers $\mathbb{Q}[\epsilon]/(\epsilon^{k+1})$ |
| `best(prog)` | Exact optimal value & strategy via Expectimax / Tropical Bellman DP |
| `leakage(prog)` | Exact Shannon leakage $I(S; O)$, min-entropy leakage, and Bayes vulnerability |
| `plan(prog)` | Inspect geometric sweep order, cut-width, bypass wires, and ATG perimeter bound |

---

## Quick Examples

### 1. Exact Dice Distribution & 4th Moments ($6^{100}$ paths)
```python
import twofoil as tw

def hundred_d6():
    total = 0
    for _ in range(100):
        total = total + tw.choose(range(1, 7))
    return total

m = tw.moments(hundred_d6, order=4)
print(m.mean, m.variance, m.kurtosis)   # Fraction(350, 1), Fraction(1750, 6), -0.01268...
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

### 4. Exact Nonogram Counting & Uniform Sampling
```python
import twofoil as tw

def mini_nonogram():
    g = tw.grid.make_grid(4, 4, (0, 1))
    row_clues = [[2], [1, 1], [4], [2]]
    col_clues = [[2], [1, 2], [1, 2], [2]]
    for r, clue in enumerate(row_clues):
        tw.grid.require_runs(tw.grid.row(g, r), clue)
    for c, clue in enumerate(col_clues):
        tw.grid.require_runs(tw.grid.col(g, c), clue)
    return g

print("Solutions:", tw.count(mini_nonogram))
print("Uniform sample:", tw.sample(mini_nonogram, n=1, seed=42)[0])
```

### 5. Exact Quantitative Information Flow (Wrapped `uint8` Noise)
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

### 6. Standalone Arithmetic Tensor Geometry Primitives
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

1. **Abelian Coset / Successive-Digit Pass** (*ATG Appendix A, Lemma A.4*) — automatically detects XOR and mod-$p$ linear `require` systems and rewrites forced choices into deterministic affine expressions (eliminating forks before they happen).
2. **Planar Geometric Sweep Planner** (*ATG §2, Integrating the Cut Bounds*) — embeds the factor hypergraph in $\mathbb{R}^2$, sweeps directions to minimize peak frontier width, and reports the convex-hull half-perimeter lower bound.
3. **Eager Pruning, Liveness & Bypass-Wire Analysis** (*ATG §17*) — fires `require` as early as possible, immediately projects out dead variables to merge identical states, and tracks untouched bypass wires across phases.
4. **NTT / WHT Local Diagonalization + CRT** (*ATG Appendix A, p. 93*) — evaluates exact counts over NTT-friendly primes (`998244353`, `469762049`, `167772161`, ...) and accelerates independent additive/XOR folds via exact Number Theoretic / Walsh–Hadamard transforms.

---

## License

MIT

---

## More Hard-Case Examples

See [`examples/README.md`](examples/README.md) for 7 standalone hard-case scripts solving $10^{11}$ to $10^{276}$-path problems exactly in pure Python (Extended Binary Golay $[24,12,8]$ weight enumerator, $10\times 6$ Nonogram, 48-bp constrained DNA design, $4\times 6$ grid network reliability, Narayana/Motzkin generating functions, and exact `uint8` DP/side-channel auditing).
