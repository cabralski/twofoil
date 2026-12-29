"""Example 11: Exact Probabilistic & Combinatorial Analysis (Roadmap §1).

Demonstrates:
1. Query-independent additive statistics (`tw.mark()`) with zero overhead in `count()`,
   automatic `PolySemiring` lowering in `gf()`, and single-pass `DualSemiring` /
   `BivariateDualSemiring` moments & covariance without materializing `dist()`.
2. Single-pass exact parameter sensitivity (`sensitivity()`) and O(1) multilinear
   `what_if()` across all 38 links of a 4x6 grid network (2^38 failure states).
3. Structured `marginals(of="output", value=1)` over derived model outputs and 2D grids.
4. Exact combinatorial `nth(k)` / `unrank(k)` / `rank()` at k = 10^25 and
   zero-rejection without-replacement sampling (`sample(n, replace=False)`) on 4^48 DNA.
"""

from __future__ import annotations

import time
from fractions import Fraction

import twofoil as tw


def demo_marks_and_single_pass_moments() -> None:
    print("=== 11A. tw.mark() & Single-Pass Moments / Covariance / GF ===")

    @tw.model
    def random_walk_dna(length: int = 16):
        prev = -1
        for i in range(length):
            base = tw.choose((0, 1, 2, 3), name=f"b{i}")  # A=0, T=1, G=2, C=3
            if i > 0:
                tw.require(base != prev)
            tw.mark("gc", base >= 2)
            with tw.when(base == 0):
                tw.mark("a_count")
            prev = base

    m = random_walk_dna(16)
    total = m.count()
    mom = m.moments(mark="gc", order=4)
    cov = m.covariance("gc", "a_count")
    g_gc = m.gf(marks="gc")
    print(f"  Valid 16-bp no-repeat sequences: {total:,}")
    print(f"  E[gc] = {mom.mean}, Var[gc] = {mom.variance}, kurtosis = {mom.kurtosis:.6f}")
    print(f"  Cov(gc, a_count) = {cov} (exact single-pass bivariate dual)")
    print(f"  GF coeff at gc=8: {g_gc.coeff(gc=8):,}")

    # Huge output domain: sum of 50 uniform integers in 0..999 (1000^50 paths)
    @tw.model
    def huge_sum():
        return sum(tw.iid(50, lambda: tw.randint(0, 999)))

    t0 = time.perf_counter()
    hm = huge_sum().moments(order=2)
    dt = (time.perf_counter() - t0) * 1000
    print(f"  50x Uniform(0..999) single-pass mean={hm.mean}, var={hm.variance} ({dt:.1f} ms)")


def demo_single_pass_sensitivity() -> None:
    print("\n=== 11B. Single-Pass Parameter Sensitivity & what_if() (4x6 Grid, 2^38 states) ===")
    rows, cols = 4, 6
    edges: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for c in range(cols):
        for r in range(rows - 1):
            edges.append(((r, c), (r + 1, c)))
        if c + 1 < cols:
            for r in range(rows):
                edges.append(((r, c), (r, c + 1)))

    probs = {}
    for e in edges:
        (r1, c1), (r2, c2) = e
        is_border = (r1 == r2 and r1 in (0, rows - 1)) or (c1 == c2 and c1 in (0, cols - 1))
        probs[e] = Fraction(9, 10) if is_border else Fraction(4, 5)

    @tw.model
    def grid_net():
        active = {e: tw.flip(probs[e], name=f"e_{e[0][0]}{e[0][1]}_{e[1][0]}{e[1][1]}") for e in edges}
        tw.graph.require_connected(edges, active, (0, 0), (rows - 1, cols - 1))

    m = grid_net()
    t0 = time.perf_counter()
    rep = m.sensitivity(exact=True)
    dt = (time.perf_counter() - t0) * 1000
    top_edge = rep.top(1)[0]
    upgraded = rep.what_if(top_edge.name, Fraction(99, 100))
    print(f"  Computed all {len(rep)} link sensitivities in ONE pass ({dt:.1f} ms)")
    print(f"  Baseline reliability:  {float(rep.prob):.8f}")
    print(f"  Most critical link:    {top_edge.name} (dP/dp = {float(top_edge.derivative):+.6f})")
    print(f"  what_if({top_edge.name}=0.99): {float(upgraded):.8f} (+{float(upgraded - rep.prob)*100:.4f}%)")


def demo_structured_marginals() -> None:
    print("\n=== 11C. Structured Output Marginals (Minesweeper Grid + Row Sums) ===")

    @tw.model
    def mini_minesweeper():
        grid = [[tw.flip(Fraction(1, 4), name=f"c{r}{c}") for c in range(3)] for r in range(3)]
        tw.require(grid[0][0] == 0)
        tw.require(grid[1][1] == 0)
        tw.require(grid[0][1] + grid[1][0] == 1)
        tw.require(sum(grid[r][c] for r in range(3) for c in range(3)) == 2)
        return {"grid": grid, "row_mines": [sum(row) for row in grid]}

    m = mini_minesweeper()
    mine_grid = m.marginals(of=lambda o: o["grid"], value=1, exact=False)
    row_dists = m.marginals(of="output")["row_mines"]
    print("  Exact per-cell P(mine):")
    for row in mine_grid:
        print("   ", " ".join(f"{p:6.3f}" for p in row))
    print(f"  Row 0 mine-count distribution: {dict(row_dists[0])}")


def demo_rank_unrank_and_without_replacement() -> None:
    print("\n=== 11D. Exact Combinatorial nth(10^25), rank(), & sample(replace=False) ===")
    bases = ("A", "C", "G", "T")

    @tw.model
    def dna_no_4run(length: int = 48):
        seq = []
        prev = None
        run = 0
        for i in range(length):
            b = tw.choose(bases, name=f"nt_{i}")
            if prev is not None:
                run = tw.where(b == prev, run + 1, 1)
                tw.require(run <= 3)
            else:
                run = 1
            prev = b
            seq.append(b)
        return tuple(seq)

    m = dna_no_4run(48)
    total = m.count()
    idx = 10**25
    seq = m.nth(idx)
    recovered = m.rank(seq)
    assert recovered == idx
    draws = m.sample(5, replace=False, seed=2026)
    assert len(set(draws)) == 5
    print(f"  Valid 48-bp constructs: {total:,}")
    print(f"  nth(10^25):             {''.join(seq)}")
    print(f"  rank(nth(10^25)):       {recovered:,} (exact match!)")
    print(f"  5 distinct draws (replace=False): {''.join(draws[0])}, ...")


if __name__ == "__main__":
    demo_marks_and_single_pass_moments()
    demo_single_pass_sensitivity()
    demo_structured_marginals()
    demo_rank_unrank_and_without_replacement()
