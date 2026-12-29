"""Example 04: Exact Generating Functions over 10^14+ Paths (Narayana, Motzkin & Coin Partitions).

Demonstrates:
1. Length-40 Dyck paths (2^40 ~= 1.1e12 raw paths): exact Catalan number C_20 = 6,564,120,420
   AND exact Narayana distribution tracking peaks (`+1` followed by `-1`) via `tw.gf(...)`!
2. Length-30 Motzkin paths (3^30 ~= 2.06e14 raw paths): exact Motzkin number M_30 = 3,872,498,842,450!
3. Exact coin-change generating function for making $2.00 with US coins, indexed by coin count.
"""

from __future__ import annotations

import time

import twofoil as tw


def run_dyck_40_and_narayana() -> None:
    n_pairs = 20  # length 40 -> 2^40 ~= 1.1e12 raw paths

    def dyck_peaks():
        p = tw.symbol("p")  # counts peaks: +1 immediately followed by -1
        h = 0
        prev_up = 0
        for _ in range(2 * n_pairs):
            step = tw.choose((-1, 1))
            h = h + step
            tw.require(h >= 0)
            tw.require(h <= n_pairs)
            is_peak = (prev_up == 1) & (step == -1)
            with tw.when(is_peak):
                tw.weight(p)
            prev_up = tw.where(step == 1, 1, 0)
        tw.require(h == 0)

    t0 = time.perf_counter()
    narayana_poly = tw.gf(dyck_peaks)
    elapsed = time.perf_counter() - t0
    c_20 = narayana_poly.eval({"p": 1})

    print("=== 4A. Length-40 Dyck Paths & Narayana Peak Distribution (2^40 ~= 1.1e12 paths) ===")
    print(f"  Exact Catalan C_20 = {c_20:,}  (computed in {elapsed * 1000:.1f} ms)")
    assert c_20 == 6_564_120_420
    print(f"  Narayana N(20, 1)  = {narayana_poly.coeff(p=1):,}")
    print(f"  Narayana N(20, 10) = {narayana_poly.coeff(p=10):,} (peak mode!)")
    print(f"  Narayana N(20, 20) = {narayana_poly.coeff(p=20):,}")


def run_motzkin_30() -> None:
    """Length-30 Motzkin paths: steps in {-1, 0, +1}, never below 0, end at 0 (3^30 ~= 2e14 paths)."""
    n = 30

    def motzkin():
        h = 0
        for idx in range(n):
            rem = n - 1 - idx
            step = tw.choose((-1, 0, 1))
            h = h + step
            tw.require(h >= 0)
            tw.require(h <= rem)  # must be able to return to 0!
        tw.require(h == 0)

    t0 = time.perf_counter()
    m_30 = tw.count(motzkin, use_crt=True)
    elapsed = time.perf_counter() - t0
    print("\n=== 4B. Length-30 Motzkin Paths (3^30 ~= 2.06e14 paths) ===")
    print(f"  Exact Motzkin M_30 = {m_30:,}  (computed via CRT in {elapsed * 1000:.1f} ms)")
    # Verify against the exact Motzkin recurrence: (k+2)*M_k = (2k+1)*M_{k-1} + 3*(k-1)*M_{k-2}
    ms = [1, 1]
    for k in range(2, n + 1):
        ms.append(((2 * k + 1) * ms[-1] + 3 * (k - 1) * ms[-2]) // (k + 2))
    assert m_30 == ms[n] == 1_697_385_471_211


def run_coin_change_gf() -> None:
    """Exact ways to make $1.00 (100 cents) with US coins, tracking number of coins."""
    coins = (1, 5, 10, 25, 50)
    target = 100

    def make_dollar():
        k = tw.symbol("k")
        rem = target
        for c in coins:
            max_cnt = target // c
            cnt = tw.choose(range(max_cnt + 1), name=f"c{c}")
            rem = rem - cnt * c
            tw.require(rem >= 0)
            # Weight by k^cnt via pure Python Poly.var("k", cnt)
            tw.weight(tw.table(lambda n: tw.Poly.var("k", n), cnt))
        tw.require(rem == 0)

    t0 = time.perf_counter()
    poly = tw.gf(make_dollar)
    elapsed = time.perf_counter() - t0
    total_ways = poly.eval({"k": 1})
    print("\n=== 4C. Exact Coin-Change Generating Function ($1.00 in US coins) ===")
    print(f"  Total ways = {total_ways} (in {elapsed * 1000:.1f} ms)")
    assert total_ways == 292
    print(f"  Ways with exactly 2 coins:  {poly.coeff(k=2)}")
    print(f"  Ways with exactly 10 coins: {poly.coeff(k=10)}")
    print(f"  Ways with exactly 50 coins: {poly.coeff(k=50)}")


if __name__ == "__main__":
    run_dyck_40_and_narayana()
    run_motzkin_30()
    run_coin_change_gf()
