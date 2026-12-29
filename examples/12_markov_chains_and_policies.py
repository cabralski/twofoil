"""Example 12: Sequential Processes, Transfer-Matrix M^n, and Optimal Policies (Roadmap §2).

Demonstrates:
1. `tw.scan()` compiled to exact transfer-matrix exponentiation (`M^n` via repeated squaring):
   - Length-10^9 Fibonacci/automaton exact modular counts (`mod=10^9+7`) and 209-digit
     exact integer counts (`n=1,000`) in milliseconds.
   - 3-state ergodic Markov chain exact distributions (`n=200`) and `n=10^9` stationary
     distribution via `M^(10^9)`.
2. `tw.until()` for absorbing Markov chains (Gambler's Ruin):
   - Exact hitting probabilities over `max_steps=10^9` matching analytical formulas.
   - Single-pass exact expected absorption time via `tw.mark("turns", 1)` inside `tw.until()`.
3. Callable `Policy` object from `tw.best()` with `tw.decide(..., state={...})`:
   - Full Bellman optimal state-action table (`policy.table()`), direct state queries
     (`policy.action()` / `policy(...)`), exact optimal-policy outcome distribution
     (`policy.dist()`), and zero-rejection optimal trajectories (`policy.sample(n)`).
"""

from __future__ import annotations

import time
from fractions import Fraction

import twofoil as tw


def demo_transfer_matrix_scan() -> None:
    print("=== 12A. tw.scan() & Exact Transfer-Matrix Exponentiation (M^n up to n = 10^9) ===")
    mod = 10**9 + 7
    horizon = 10**9

    def no_consec_ones(n: int):
        def model():
            def step(prev):
                bit = tw.choose((0, 1))
                tw.require(~((prev == 1) & (bit == 1)))
                return bit
            tw.scan(step, 0, steps=n)
        return model

    t0 = time.perf_counter()
    cnt_mod = tw.count(no_consec_ones(horizon), mod=mod)
    dt_mod = (time.perf_counter() - t0) * 1000
    cnt_1000 = tw.count(no_consec_ones(1000))
    print(f"  Binary strings (n=10^9, no '11') mod 10^9+7: {cnt_mod:,} ({dt_mod:.2f} ms)")
    print(f"  Exact unreduced count at n=1,000: {len(str(cnt_1000))} digits (starts with {str(cnt_1000)[:24]}...)")

    @tw.model
    def weather(n: int):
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

    t1 = time.perf_counter()
    stat = weather(horizon).dist(exact=False)
    dt_stat = (time.perf_counter() - t1) * 1000
    print(f"  3-state weather chain at n=10^9 ({dt_stat:.2f} ms):")
    print(f"    P(sun)={stat['sun']:.10f} (exact stationary 21/46 = {21/46:.10f})")
    print(f"    P(cloud)={stat['cloud']:.10f} (exact stationary 13/46 = {13/46:.10f})")
    print(f"    P(rain)={stat['rain']:.10f} (exact stationary  6/23 = {6/23:.10f})")


def demo_absorbing_until() -> None:
    print("\n=== 12B. tw.until() Absorbing Markov Chain (Gambler's Ruin) ===")

    def gamblers_ruin(start: int, goal: int, max_steps: int, p_win: Fraction = Fraction(1, 2)):
        def model():
            def step(wealth):
                tw.mark("turns", 1)
                win = tw.flip(p_win)
                return wealth + tw.where(win, 1, -1)
            return tw.until(
                step,
                initial=start,
                stop=lambda w: (w == 0) | (w == goal),
                max_steps=max_steps,
            )
        return model

    t0 = time.perf_counter()
    d_fair = tw.dist(gamblers_ruin(3, 10, 10**9), exact=False)
    dt = (time.perf_counter() - t0) * 1000
    e_turns = tw.mean(gamblers_ruin(3, 10, 300), mark="turns", exact=True)
    d_biased = tw.dist(gamblers_ruin(2, 5, 10**9, p_win=Fraction(2, 5)), exact=False)
    print(f"  Fair walk (start=3, goal=10, max_steps=10^9, {dt:.2f} ms):")
    print(f"    P(reach 10) = {d_fair[10]:.10f} (exact 3/10 = 0.3000000000)")
    print(f"    E[turns to absorb] (horizon=300) = {float(e_turns):.6f} (exact limit 3*7 = 21)")
    print(f"  Biased walk (p=2/5, start=2, goal=5): P(reach 5) = {d_biased[5]:.10f} (exact 40/211 = {40/211:.10f})")


def demo_callable_policy() -> None:
    print("\n=== 12C. Callable Policy Object from tw.best() (5-Round Push-Your-Luck) ===")

    @tw.model
    def push_your_luck(rounds: int = 5):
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

    t0 = time.perf_counter()
    res = push_your_luck(5).best()
    dt = (time.perf_counter() - t0) * 1000
    pol = res.policy
    assert pol is not None

    d_opt = pol.dist(exact=True)
    r4_tbl = pol.table("roll_r4")
    stop_thresholds = sorted(st["bank"] for st, act in r4_tbl.items() if st["alive"] == 1 and act == 0)
    print(f"  Optimal EV: {res.value} = {float(res.value):.6f} ({dt:.2f} ms)")
    print(f"  policy.dist().mean() == res.value: {d_opt.mean() == res.value}")
    print(f"  P(bust / score=0 under optimal policy): {d_opt[0]} = {float(d_opt[0]):.4f}")
    print(f"  P(score >= 15 under optimal policy):    {float(d_opt.at_least(15)):.4f}")
    print(f"  Round 4 (final round) stop bank thresholds (alive=1): {stop_thresholds}")
    print(f"  Direct query policy('roll_r4', bank=18, alive=1) -> {pol('roll_r4', bank=18, alive=1)} (ROLL)")
    print(f"  Direct query policy('roll_r4', bank=20, alive=1) -> {pol('roll_r4', bank=20, alive=1)} (STOP)")

    trajs = pol.sample(3, seed=2026)
    print("  Sampled exact optimal trajectories:")
    for i, tr in enumerate(trajs):
        rolls = [tr.choices[f"die_r{r}"] for r in range(5)]
        acts = [tr.decisions[f"roll_r{r}"] for r in range(5)]
        print(f"    #{i + 1}: actions={acts}, dice={rolls} -> final bank={tr.output}")


if __name__ == "__main__":
    demo_transfer_matrix_scan()
    demo_absorbing_until()
    demo_callable_policy()
