"""Example 01: Astronomical Dice (24^200 ~= 10^276 paths) & Multi-Stage Expectimax.

Demonstrates:
1. Exact distribution & rare-tail probabilities of 200 rolls of (d6 + d4) using
   NTT diagonalization + multi-prime CRT over >270-digit integer counts.
2. Exact 4th-order moments (mean, variance, skewness, excess kurtosis) in a single
   pass via the dual-number semiring Q[eps]/(eps^5).
3. Exact multi-round push-your-luck optimal strategy via Expectimax Bellman DP.
"""

from __future__ import annotations

import math
import time
from fractions import Fraction

import twofoil as tw


def run_200_d6_plus_d4() -> None:
    def roll_200():
        total = 0
        for _ in range(200):
            total = total + tw.choose(range(1, 7)) + tw.choose(range(1, 5))
        return total

    t0 = time.perf_counter()
    p = tw.plan(roll_200, keep_output=True)
    d = tw.dist(roll_200, exact=True)
    t_dist = time.perf_counter() - t0

    t1 = time.perf_counter()
    m = tw.moments(roll_200, order=4)
    t_mom = time.perf_counter() - t1

    # Exact tail probability: P(total >= 1350)  (mean = 1200, ~4.5 sigma event!)
    tail_prob = sum((prob for s, prob in d.items() if s >= 1350), Fraction(0))

    print("=== 1A. 200x (d6 + d4): 24^200 ~= 10^276 execution paths ===")
    print(f"  Raw paths:       24^200 ~= 10^{200 * math.log10(24):.1f}")
    print(f"  Fastpath:        {p.ntt_fastpath[0]} via NTT + multi-prime CRT")
    print(f"  Exact dist time: {t_dist * 1000:.1f} ms ({len(d)} outcomes, 400..2000)")
    print(f"  P(sum == 1200):  {float(d[1200]):.6f}")
    print(f"  P(sum >= 1350):  {float(tail_prob):.3e}  (exact rational with {len(str(tail_prob.denominator))} denominator digits!)")
    print(f"  Dual moments:    mean={m.mean}, var={m.variance}, kurt={m.kurtosis:.6f} ({t_mom * 1000:.1f} ms)")


def run_push_your_luck_ladder() -> None:
    """4-round push-your-luck dice ladder (Expectimax).

    Start with bank = 0. In each of 4 rounds, if still active, you choose:
      - STOP (0): lock in your current bank
      - ROLL (1): roll a d6; on a 1 you BUST (bank drops to 0, game ends),
                  on 2..6 you add the roll to your bank!
    What is the exact optimal expected score?
    """
    def ladder():
        bank = 0
        alive = 1
        for rnd in range(4):
            act = tw.decide((0, 1), mode="max", name=f"roll_r{rnd}")
            die = tw.choose(range(1, 7), name=f"die_r{rnd}")
            rolling = (alive == 1) & (act == 1)
            busted = rolling & (die == 1)
            gained = rolling & (die > 1)
            bank = tw.where(busted, 0, tw.where(gained, bank + die, bank))
            alive = tw.where((alive == 1) & (act == 1) & (die > 1), 1, 0)
        return bank

    t0 = time.perf_counter()
    res = tw.best(ladder)
    elapsed = time.perf_counter() - t0
    print("\n=== 1B. 4-Round Push-Your-Luck Dice Ladder (Exact Expectimax) ===")
    print(f"  Optimal EV:      {res.value} = {float(res.value):.6f}")
    print(f"  Solved in:       {elapsed * 1000:.1f} ms")


if __name__ == "__main__":
    run_200_d6_plus_d4()
    run_push_your_luck_ladder()
