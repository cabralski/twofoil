# `twofoil` Examples

Walkthroughs of `twofoil`'s core workflows using the current API. Every snippet below is pure Python with zero runtime dependencies and computes **exact** answers without brute-force enumeration or rejection sampling.

For full benchmark scripts (Nonograms, Minesweeper, Golay codes, Dyck/Motzkin generating functions, grid reliability, side-channel leakage, and more), see [examples/README.md](examples/README.md).

---

## 1. Design a 48-base DNA construct ($4^{48} \approx 7.9 \times 10^{28}$ sequences)

Count, combinatorially index (`nth` / `rank`), and uniformly sample **without replacement** from all 48-bp DNA sequences that start with `ATG`, end with a stop codon, avoid restriction sites and 4-base homopolymers, and have exact 50% GC content:

```python
import twofoil as tw

ALPHABET = ("A", "C", "G", "T")
FORBIDDEN = ("GAATTC", "GGATCC", "AAGCTT", "AAAA", "TTTT", "CCCC", "GGGG")

@tw.model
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

m = dna_construct()
print(f"Valid constructs: {m.count():,}")

# Direct O(steps * |alphabet|) combinatorial indexing at k = 10^24
seq_k = m.nth(10**24)
assert m.rank(seq_k) == 10**24
print(f"Construct #10^24: {''.join(seq_k)}")

# Exact distinct samples without replacement (zero rejection)
for s in m.sample(2, replace=False, seed=2026):
    print("Sample:", "".join(s))
```

```text
Valid constructs: 3,998,997,089,064,606,781,656,616
Construct #10^24: ATGCAATGGTGGGAACGGTCTAGAAGCTCATGTGGAAGCGTTCGTTAG
Sample: ATGTACGATACGCCTGTAGGCGACTCCTACGTGCACCACATAAGATGA
Sample: ATGGCGAAGCAATCTTCGGTCGTCTGAGGGTACAACAACCCAGTGTAA
```

---

## 2. Exact 4th-order moments of 100 dice ($6^{100}$ paths)

Compute exact mean, variance, skewness, and excess kurtosis in a **single forward pass** via the dual-number semiring $\mathbb{Q}[\epsilon]/(\epsilon^5)$ without materializing `dist()`:

```python
import twofoil as tw

@tw.model
def dice(n, sides=6):
    return sum(tw.iid(n, lambda: tw.die(sides)))

m = dice(100).moments(order=4)
print(m.mean, m.variance, round(m.kurtosis, 6))  # 350 875/3 -0.012686
```

---

## 3. Query-independent `tw.mark()`, covariance & generating functions

`tw.mark(name, expr=1)` records additive statistics with **zero frontier overhead** during `count()` and `prob()`, lowers to `DualSemiring` / `BivariateDualSemiring` in `moments()` and `covariance()`, and lowers to `PolySemiring` in `gf()`:

```python
import twofoil as tw

@tw.model
def no_repeat_dna(length=16):
    prev = -1
    for i in range(length):
        base = tw.choose((0, 1, 2, 3), name=f"b{i}")  # A=0, T=1, G=2, C=3
        if i > 0:
            tw.require(base != prev)
        tw.mark("gc", base >= 2)
        with tw.when(base == 0):
            tw.mark("a_count")
        prev = base

m = no_repeat_dna(16)
print("Count:", m.count())                       # 57,395,628
print("E[gc]:", m.mean(mark="gc"))               # 8
print("Cov(gc, A):", m.covariance("gc", "a_count"))
print("GF coeff at gc=8:", m.gf(marks="gc").coeff(gc=8))
```

---

## 4. Single-pass parameter sensitivity (`what_if`) & structured output marginals

Compute exact partial derivatives $\partial P(E)/\partial p_i$ for every independent Bernoulli parameter in a single forward-backward pass, then evaluate $O(1)$ exact multilinear counterfactuals with `what_if()`:

```python
from fractions import Fraction
import twofoil as tw

@tw.model
def series_parallel():
    a = tw.flip(Fraction(9, 10), name="a")
    b = tw.flip(Fraction(4, 5), name="b")
    c = tw.flip(Fraction(4, 5), name="c")
    ok = (a == 1) & ((b == 1) | (c == 1))
    tw.require(ok)
    return {"a": a, "backup_used": (b == 0) & (c == 1)}

m = series_parallel()
rep = m.sensitivity(exact=True)
print("Baseline reliability:", rep.prob)               # 216/250 = 108/125
print("Most critical link:", rep.top(1)[0].name)       # 'a'
print("If a -> 99/100:", rep.what_if(a=Fraction(99, 100)))

# Structured marginals over derived outputs in one shared pass
out_m = m.marginals(of="output")
print("P(backup_used | ok):", out_m["backup_used"][True])
```

---

## 5. Long-horizon Markov chains & absorbing processes (`tw.scan` / `tw.until` + $M^n$)

Stationary finite-state `tw.scan()` and `tw.until()` loops compile into a compact `SCAN` transfer operator executed via **exact repeated squaring ($M^n$)**—supporting horizons like $n = 10^9$ in milliseconds:

```python
from fractions import Fraction
import twofoil as tw

# 1. Exact modular count of length-10^9 binary strings with no "11" (Fibonacci F_{10^9+2})
def no_consec_ones(n):
    def step(prev):
        bit = tw.choose((0, 1))
        tw.require(~((prev == 1) & (bit == 1)))
        return bit
    tw.scan(step, 0, steps=n)

print("n=10^9 count mod 10^9+7:", tw.count(lambda: no_consec_ones(10**9), mod=10**9 + 7))

# 2. 3-state ergodic Markov chain at n = 10^9 -> stationary distribution
@tw.model
def weather(n):
    def step(s):
        return tw.switch(
            s,
            {
                "sun": tw.categorical({"sun": Fraction(7, 10), "cloud": Fraction(2, 10), "rain": Fraction(1, 10)}),
                "cloud": tw.categorical({"sun": Fraction(3, 10), "cloud": Fraction(4, 10), "rain": Fraction(3, 10)}),
            },
            default=tw.categorical({"sun": Fraction(2, 10), "cloud": Fraction(3, 10), "rain": Fraction(5, 10)}),
        )
    return tw.scan(step, "sun", steps=n)

print("Stationary at n=10^9:", dict(weather(10**9).dist(exact=False)))

# 3. Absorbing Gambler's Ruin: hitting probability & exact expected stopping time
def gamblers_ruin(start=3, goal=10, max_steps=10**9):
    def step(wealth):
        tw.mark("turns", 1)
        return wealth + tw.choose((-1, 1))
    return tw.until(step, initial=start, stop=lambda w: (w == 0) | (w == goal), max_steps=max_steps)

print("P(reach 10):", tw.dist(gamblers_ruin, exact=False)[10])                 # 0.3000000000
print("E[turns] (horizon=300):", float(tw.mean(lambda: gamblers_ruin(max_steps=300), mark="turns")))  # ~21.0
```

---

## 6. Callable optimal `Policy` from `tw.best()`

Tag `tw.decide(..., state={...})` with human-readable state variables to obtain a callable `result.policy` with `.action()`, `.table()`, exact optimal-policy `.dist()`, and zero-rejection optimal `.sample(n)`:

```python
import twofoil as tw

@tw.model
def push_your_luck(rounds=5):
    bank = 0
    alive = 1
    for rnd in range(rounds):
        act = tw.decide(
            (0, 1),
            mode="max",
            name=f"roll_r{rnd}",
            state={"bank": bank, "alive": alive},
        )
        die = tw.die(6, name=f"die_r{rnd}")
        rolling = (alive == 1) & (act == 1)
        bank = tw.where(rolling & (die == 1), 0, tw.where(rolling & (die > 1), bank + die, bank))
        alive = tw.where(rolling & (die > 1), 1, 0)
    return bank

res = push_your_luck(5).best()
pol = res.policy

print("Optimal EV:", res.value)                           # 5213/648 ~= 8.044753
print("Round 4 at bank=18:", pol("roll_r4", bank=18, alive=1))  # 1 (ROLL)
print("Round 4 at bank=20:", pol("roll_r4", bank=20, alive=1))  # 0 (STOP)

d_opt = pol.dist(exact=True)
assert d_opt.mean() == res.value
print("P(score >= 15 under optimal policy):", float(d_opt.at_least(15)))

for tr in pol.sample(3, seed=2026):
    print("Trajectory:", tr.decisions, "->", tr.output)
```

---

## Runnable Scripts

All full scripts live under [`examples/`](examples/README.md):

| Script | Topic |
| :--- | :--- |
| [examples/showcase.py](examples/showcase.py) | Quick tour across all core query modes |
| [examples/01_astronomical_dice_and_expectimax.py](examples/01_astronomical_dice_and_expectimax.py) | $200\times(\text{d6}+\text{d4})$ NTT+CRT tails, 4th moments, push-your-luck expectimax |
| [examples/02_hard_nonogram_and_minesweeper.py](examples/02_hard_nonogram_and_minesweeper.py) | $10\times 6$ Nonogram uniqueness & sampling + Minesweeper endgame oracle |
| [examples/03_golay_code_and_spn_crypto.py](examples/03_golay_code_and_spn_crypto.py) | Extended Binary Golay $[24, 12, 8]$ weight enumerator + SPN differential spectrum |
| [examples/04_catalan_motzkin_and_partitions.py](examples/04_catalan_motzkin_and_partitions.py) | Dyck/Narayana GF, Motzkin numbers, coin-change GF |
| [examples/05_dna_construct_design.py](examples/05_dna_construct_design.py) | 48-bp DNA construct design via Aho-Corasick DFA + CRT + exact uniform sampling |
| [examples/06_grid_network_reliability.py](examples/06_grid_network_reliability.py) | $4\times 6$ grid reliability, link sensitivity & $10\times 10$ Kirchhoff Matrix-Tree spanning trees |
| [examples/07_dp_and_side_channel_audit.py](examples/07_dp_and_side_channel_audit.py) | `uint8` DP audit & masked side-channel QIF leakage |
| [examples/08_nested_paths.py](examples/08_nested_paths.py) | Tree contraction, reusable transitions & adaptive expectimax |
| [examples/10_composable_models_and_algebra.py](examples/10_composable_models_and_algebra.py) | `@tw.model`, `Distribution`, `@tw.lift`, and symbolic `.given()` / `.select()` / `.chance()` / `.expect()` |
| [examples/11_exact_probabilistic_analysis.py](examples/11_exact_probabilistic_analysis.py) | `tw.mark()` moments/covariance/GF, single-pass sensitivity, structured marginals, `nth(10^25)` & `sample(replace=False)` |
| [examples/12_markov_chains_and_policies.py](examples/12_markov_chains_and_policies.py) | Length-$10^9$ `tw.scan()` / `tw.until()` $M^n$ transfer matrices & callable `Policy` |
