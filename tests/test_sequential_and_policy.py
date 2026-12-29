"""Comprehensive tests for Roadmap §2: tw.scan / tw.fold / tw.until, M^n transfer matrices, and Policy."""

from __future__ import annotations

import math
from collections import Counter
from fractions import Fraction

import pytest

import twofoil as tw


# ---------------------------------------------------------------------------
# Helpers: independent reference computations (no Twofoil internals)
# ---------------------------------------------------------------------------

def _fib_mod(n: int, mod: int) -> int:
    """Independent 2x2 matrix exponentiation for Fibonacci F_n mod m (F_0=0, F_1=1)."""
    def mm(a, b):
        return (
            ((a[0][0] * b[0][0] + a[0][1] * b[1][0]) % mod, (a[0][0] * b[0][1] + a[0][1] * b[1][1]) % mod),
            ((a[1][0] * b[0][0] + a[1][1] * b[1][0]) % mod, (a[1][0] * b[0][1] + a[1][1] * b[1][1]) % mod),
        )
    res = ((1, 0), (0, 1))
    base = ((1, 1), (1, 0))
    e = n
    while e > 0:
        if e & 1:
            res = mm(res, base)
        e >>= 1
        if e:
            base = mm(base, base)
    return res[0][1]


def _fib_exact(n: int) -> int:
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


# ---------------------------------------------------------------------------
# 1. tw.fold()
# ---------------------------------------------------------------------------

def test_fold_basic_and_structured():
    def with_fold():
        xs = [tw.choose((0, 1, 2)) for _ in range(5)]
        return tw.fold(lambda acc, x: (acc + x) % 4, 0, xs)

    def manual():
        acc = 0
        for _ in range(5):
            acc = (acc + tw.choose((0, 1, 2))) % 4
        return acc

    assert tw.dist(with_fold, exact=True) == tw.dist(manual, exact=True)
    assert tw.count(with_fold) == 3**5

    # Empty iterable returns initial unchanged
    assert tw.dist(lambda: tw.fold(lambda a, x: a + x, 42, []), exact=True) == {42: Fraction(1)}

    # Structured dict state + generator input
    def dict_fold():
        def step(st, w):
            bit = tw.flip(Fraction(1, 3))
            return {"sum": st["sum"] + bit * w, "cnt": st["cnt"] + bit}
        return tw.fold(step, {"sum": 0, "cnt": 0}, (i + 1 for i in range(4)))

    d = tw.dist(dict_fold, exact=True)
    assert sum(d.values()) == Fraction(1)
    assert d[{"sum": 10, "cnt": 4}] == Fraction(1, 81)
    assert d[{"sum": 0, "cnt": 0}] == Fraction(16, 81)


# ---------------------------------------------------------------------------
# 2. tw.scan() vs unrolled exact equivalence across all queries
# ---------------------------------------------------------------------------

def test_scan_matches_unrolled_across_queries():
    def make_model(unroll: bool):
        def model():
            def step(s):
                mv = tw.choose((-1, 0, 1), weights=(1, 2, 3))
                nxt = tw.clip(s + mv, 0, 4)
                tw.require(nxt != 2)
                tw.mark("hi", nxt >= 3)
                tw.mark("step_cost", nxt)
                return nxt
            return tw.scan(step, 0, steps=8, unroll=unroll)
        return model

    m_scan = make_model(False)
    m_unroll = make_model(True)

    assert "transfer-matrix" in tw.explain(m_scan, query="dist").lower()
    assert tw.count(m_scan) == tw.count(m_unroll)
    assert tw.count(m_scan, mod=1009) == tw.count(m_unroll, mod=1009)
    assert tw.mass(m_scan) == tw.mass(m_unroll)
    assert tw.prob(m_scan, exact=True) == tw.prob(m_unroll, exact=True)
    assert tw.prob(m_scan, exact=False) == pytest.approx(tw.prob(m_unroll, exact=False))
    assert tw.dist(m_scan, exact=True) == tw.dist(m_unroll, exact=True)
    assert tw.chance(m_scan, lambda x: x >= 3, exact=True) == tw.chance(m_unroll, lambda x: x >= 3, exact=True)
    assert tw.moments(m_scan, order=4) == tw.moments(m_unroll, order=4)
    assert tw.moments(m_scan, mark="hi", order=3) == tw.moments(m_unroll, mark="hi", order=3)
    assert tw.covariance(m_scan, "hi", "step_cost", exact=True) == tw.covariance(
        m_unroll, "hi", "step_cost", exact=True
    )
    assert tw.gf(m_scan, marks="hi") == tw.gf(m_unroll, marks="hi")
    assert tw.marginals(m_scan, of="output", exact=True) == tw.marginals(m_unroll, of="output", exact=True)

    # Exact sampling produces values in exact support with matching empirical frequencies
    exact_d = tw.dist(m_scan, exact=True)
    samples = tw.sample(m_scan, n=400, seed=123)
    assert len(samples) == 400
    assert set(samples).issubset(set(exact_d.keys()))
    emp_hi = sum(1 for x in samples if x >= 3) / len(samples)
    assert abs(emp_hi - float(tw.chance(m_scan, lambda x: x >= 3, exact=True))) < 0.08


def test_scan_structured_states_and_bypass():
    # Tuple state (pos, streak)
    def tuple_scan(unroll: bool):
        def model():
            def step(st):
                pos, streak = st
                b = tw.choose((0, 1))
                nxt_pos = (pos + b) % 3
                nxt_streak = tw.where(b == 1, streak + 1, 0)
                tw.require(nxt_streak <= 2)
                return (nxt_pos, nxt_streak)
            p, s = tw.scan(step, (0, 0), steps=10, unroll=unroll)
            return {"pos": p, "streak": s}
        return model

    assert tw.dist(tuple_scan(False), exact=True) == tw.dist(tuple_scan(True), exact=True)
    assert tw.count(tuple_scan(False)) == tw.count(tuple_scan(True))

    # Dict state with symbolic initial state carried as bypass wire!
    def symbolic_init(unroll: bool):
        def model():
            start = tw.choose((0, 1, 2), weights=(1, 2, 3), name="start")
            def step(st):
                c = tw.flip(Fraction(1, 4))
                return {"x": (st["x"] + c) % 3, "seen0": st["seen0"] | (st["x"] == 0)}
            end = tw.scan(step, {"x": start, "seen0": False}, steps=6, unroll=unroll)
            return (start, end["x"], end["seen0"])
        return model

    assert tw.dist(symbolic_init(False), exact=True) == tw.dist(symbolic_init(True), exact=True)
    assert tw.marginals(symbolic_init(False), exact=True)["start"] == tw.marginals(symbolic_init(True), exact=True)["start"]
    assert tw.marginals(symbolic_init(False), of="output", exact=True) == tw.marginals(symbolic_init(True), of="output", exact=True)


def test_scan_sequential_and_nested():
    # Two sequential scans (regime switch)
    def two_regimes(unroll: bool):
        def model():
            s1 = tw.scan(lambda s: (s + tw.choose((0, 1))) % 5, 0, steps=6, unroll=unroll)
            s2 = tw.scan(lambda s: (s + tw.choose((1, 2))) % 5, s1, steps=5, unroll=unroll)
            return s2
        return model

    assert tw.dist(two_regimes(False), exact=True) == tw.dist(two_regimes(True), exact=True)
    assert tw.count(two_regimes(False)) == tw.count(two_regimes(True))

    # Nested scan inside scan
    def nested(unroll: bool):
        def model():
            def outer_step(s):
                return tw.scan(lambda x: (x + tw.choose((0, 1))) % 4, s, steps=3, unroll=unroll)
            return tw.scan(outer_step, 0, steps=4, unroll=unroll)
        return model

    assert tw.dist(nested(False), exact=True) == tw.dist(nested(True), exact=True)
    assert tw.count(nested(False)) == 2**12


def test_scan_huge_horizon_1e9_counts_and_distributions():
    MOD = 10**9 + 7
    N = 10**9

    # 1. Exact modular count of binary strings of length 10^9 with no consecutive 1s = F_{N+2} mod MOD
    def no_consec_ones(n: int):
        def model():
            def step(prev):
                bit = tw.choose((0, 1))
                tw.require(~((prev == 1) & (bit == 1)))
                return bit
            tw.scan(step, 0, steps=n)
        return model

    assert tw.count(no_consec_ones(N), mod=MOD) == _fib_mod(N + 2, MOD)
    # Exact unreduced 209-digit integer count at n = 1000
    assert tw.count(no_consec_ones(1000)) == _fib_exact(1002)

    # Explain & plan handle n = 10^9 instantaneously without blowing up int exponents
    exp_text = tw.explain(no_consec_ones(N), query="count")
    assert "transfer-matrix" in exp_text.lower()
    assert "10^" in exp_text

    # 2. Exact periodic deterministic chain at n = 10^9 (exact Fraction!)
    def cyclic_7():
        return tw.scan(lambda s: (s + 1) % 7, 0, steps=N)

    assert tw.dist(cyclic_7, exact=True) == {N % 7: Fraction(1)}
    assert tw.count(cyclic_7) == 1

    # 3. 3-state ergodic Markov chain at n = 10^9 -> exact stationary distribution!
    # Transition matrix:
    #   0 -> 0 (7/10), 1 (2/10), 2 (1/10)
    #   1 -> 0 (3/10), 1 (4/10), 2 (3/10)
    #   2 -> 0 (2/10), 1 (3/10), 2 (5/10)
    # Stationary pi satisfies pi M = pi:
    #   pi_0 = 23/52, pi_1 = 15/52, pi_2 = 14/52? Let's solve exactly:
    #   -0.3 a + 0.3 b + 0.2 c = 0 => 3a - 3b - 2c = 0
    #    0.2 a - 0.6 b + 0.3 c = 0 => 2a - 6b + 3c = 0
    #   From eq1 & eq2: a=21/47, b=13/47, c=13/47 -> check:
    #   0.7*21 + 0.3*13 + 0.2*13 = 14.7 + 3.9 + 2.6 = 21.2? Wait: 3*21-3*13-2*13=63-39-26=-2 !=0.
    #   Exact solution:
    #   3a - 3b = 2c and 2a - 6b = -3c => multiply 1st by 2: 6a - 6b = 4c, subtract 2nd: 4a = 7c => a = 7c/4
    #   3(7c/4) - 2c = 3b => 13c/4 = 3b => b = 13c/12
    #   a + b + c = (21 + 13 + 12)/12 * c = 46c/12 = 23c/6 = 1 => c = 6/23, b = 13/46, a = 21/46!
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

    # At n = 200: exact Fraction distribution
    d200 = weather(200).dist(exact=True)
    assert sum(d200.values()) == Fraction(1)
    assert abs(float(d200["sun"]) - 21 / 46) < 1e-12
    assert abs(float(d200["cloud"]) - 13 / 46) < 1e-12
    assert abs(float(d200["rain"]) - 6 / 23) < 1e-12

    # At n = 10^9: IEEE-754 float M^(10^9) via exact=False
    d_inf = weather(N).dist(exact=False)
    assert d_inf["sun"] == pytest.approx(21 / 46, abs=1e-12)
    assert d_inf["cloud"] == pytest.approx(13 / 46, abs=1e-12)
    assert d_inf["rain"] == pytest.approx(6 / 23, abs=1e-12)
    assert weather(N).given(lambda w: w == "sun").prob(exact=False) == pytest.approx(21 / 46, abs=1e-12)

    # Exact huge unreduced integer guard raises ValueError cleanly instead of hanging
    with pytest.raises(ValueError, match="mod="):
        tw.count(no_consec_ones(N))


def test_scan_boundaries_weights_and_fallbacks():
    # steps = 0
    assert tw.dist(lambda: tw.scan(lambda s: s + tw.choose((1, 2)), 7, steps=0), exact=True) == {7: Fraction(1)}

    # steps = 1
    assert tw.dist(lambda: tw.scan(lambda s: s + tw.choose((1, 2)), 7, steps=1), exact=True) == {
        8: Fraction(1, 2), 9: Fraction(1, 2)
    }

    # Constant & identity step functions
    assert tw.dist(lambda: tw.scan(lambda s: 5, 0, steps=100), exact=True) == {5: Fraction(1)}
    assert tw.dist(lambda: tw.scan(lambda s: s, 3, steps=100), exact=True) == {3: Fraction(1)}

    # Impossible constraint inside scan
    def unsat_scan():
        def step(s):
            x = tw.choose((0, 1))
            tw.require(x == 2)
            return s + x
        return tw.scan(step, 0, steps=10)

    assert tw.count(unsat_scan) == 0
    assert tw.prob(unsat_scan, exact=True) == Fraction(0)
    assert tw.dist(unsat_scan, exact=True) == {}

    # Explicit weight() inside scan
    def weighted_scan(unroll: bool):
        def model():
            def step(s):
                b = tw.choose((0, 1))
                tw.weight(tw.where(b == 1, 2, 1))
                return (s + b) % 3
            return tw.scan(step, 0, steps=6, unroll=unroll)
        return model

    assert tw.mass(weighted_scan(False)) == tw.mass(weighted_scan(True))
    assert tw.dist(weighted_scan(False), exact=True) == tw.dist(weighted_scan(True), exact=True)

    # Non-stationary step(s, t) fallback
    def time_varying():
        return tw.scan(lambda s, t: (s + tw.choose((0, t + 1))) % 7, 0, steps=5)

    def time_varying_ref():
        s = 0
        for t in range(5):
            s = (s + tw.choose((0, t + 1))) % 7
        return s

    assert tw.dist(time_varying, exact=True) == tw.dist(time_varying_ref, exact=True)

    # Closure-capturing outer Expr fallback
    def captured():
        bias = tw.choose((1, 2))
        return tw.scan(lambda s: (s + bias + tw.choose((0, 1))) % 5, 0, steps=4)

    def captured_ref():
        bias = tw.choose((1, 2))
        s = 0
        for _ in range(4):
            s = (s + bias + tw.choose((0, 1))) % 5
        return s

    assert tw.dist(captured, exact=True) == tw.dist(captured_ref, exact=True)

    # Inside when() guard fallback
    def guarded():
        g = tw.choose((0, 1))
        with tw.when(g == 1):
            res = tw.scan(lambda s: (s + tw.choose((0, 1))) % 3, 0, steps=3)
            tw.require(res == 0)
        return g

    assert tw.count(guarded) == 10
    # Verify against explicit loop!
    def guarded_ref():
        g = tw.choose((0, 1))
        with tw.when(g == 1):
            s = 0
            for _ in range(3):
                s = (s + tw.choose((0, 1))) % 3
            tw.require(s == 0)
        return g

    assert tw.count(guarded) == tw.count(guarded_ref)

    # Unbounded walk: small n works via layer-bounded BFS, huge n raises FrontierTooWideError
    def unbounded(n: int):
        return tw.scan(lambda s: s + tw.choose((-1, 1)), 0, steps=n)

    assert tw.dist(lambda: unbounded(6), exact=True)[0] == Fraction(20, 64)
    with pytest.raises(tw.FrontierTooWideError):
        tw.dist(lambda: unbounded(10**9), max_frontier_states=200)

    # Validation errors
    with pytest.raises(ValueError, match="nonnegative integer"):
        tw.trace(lambda: tw.scan(lambda s: s, 0, steps=-1))
    with pytest.raises(ValueError, match="unroll limit"):
        tw.trace(lambda: tw.scan(lambda s, t: s + t, 0, steps=20_000))


def test_scan_composable_model_unweighted_and_inline():
    @tw.model
    def biased_walk(n: int):
        def step(s):
            return (s + tw.flip(Fraction(1, 4))) % 3
        return tw.scan(step, 0, steps=n)

    m = biased_walk(8)
    # Model.count() strips weights -> unweighted count is 2^8
    assert m.count() == 2**8
    # Model.mass() keeps weights -> sum of probabilities is 1
    assert m.mass() == Fraction(1)
    assert m.given(lambda s: s == 0).prob(exact=True) == m.dist(exact=True)[0]

    # Inline a @tw.model containing scan inside another @tw.model
    @tw.model
    def composed():
        a = biased_walk(5)
        b = biased_walk(5)
        return (a + b) % 3

    d1 = biased_walk(5).dist(exact=True)
    expected = Counter()
    for x, px in d1.items():
        for y, py in d1.items():
            expected[(x + y) % 3] += px * py
    assert composed().dist(exact=True) == dict(expected)


# ---------------------------------------------------------------------------
# 3. tw.until() & absorbing Markov chains
# ---------------------------------------------------------------------------

def test_until_gamblers_ruin_exact_and_moments():
    def ruin(start: int, goal: int, max_steps: int, *, p_win=Fraction(1, 2), require_stop: bool = False, unroll: bool = False):
        def model():
            def step(w):
                tw.mark("turns", 1)
                up = tw.flip(p_win)
                return w + tw.where(up, 1, -1)
            return tw.until(
                step,
                initial=start,
                stop=lambda w: (w == 0) | (w == goal),
                max_steps=max_steps,
                require_stop=require_stop,
                unroll=unroll,
            )
        return model

    # Exact match vs unrolled across every query (including mark="turns" expected stopping time!)
    m_tm = ruin(2, 5, 12, p_win=Fraction(2, 5), unroll=False)
    m_un = ruin(2, 5, 12, p_win=Fraction(2, 5), unroll=True)
    assert tw.dist(m_tm, exact=True) == tw.dist(m_un, exact=True)
    assert tw.prob(m_tm, exact=True) == Fraction(1)
    assert tw.count(m_tm) == tw.count(m_un)
    assert tw.moments(m_tm, mark="turns", order=3) == tw.moments(m_un, mark="turns", order=3)
    assert tw.gf(m_tm, marks="turns") == tw.gf(m_un, marks="turns")

    # require_stop=True exact match vs unrolled
    m_req_tm = ruin(2, 5, 6, require_stop=True, unroll=False)
    m_req_un = ruin(2, 5, 6, require_stop=True, unroll=True)
    assert tw.prob(m_req_tm, exact=True) == tw.prob(m_req_un, exact=True)
    assert tw.dist(m_req_tm, exact=True) == tw.dist(m_req_un, exact=True)
    assert set(tw.dist(m_req_tm, exact=True).keys()) == {0, 5}

    # Long horizon: exact analytical hitting prob & expected absorption time!
    # Fair walk starting at i=3, goal N=10: P(hit 10) = 3/10, E[T] = 3 * 7 = 21
    d_long = tw.dist(ruin(3, 10, 10**9), exact=False)
    assert d_long[10] == pytest.approx(0.3, abs=1e-12)
    assert d_long[0] == pytest.approx(0.7, abs=1e-12)

    # Biased walk p = 2/5, q = 3/5, i = 2, N = 5:
    # P(hit N) = (1 - (q/p)^i) / (1 - (q/p)^N) = (1 - (3/2)^2) / (1 - (3/2)^5) = 40 / 211
    d_bias = tw.dist(ruin(2, 5, 10**9, p_win=Fraction(2, 5)), exact=False)
    assert d_bias[5] == pytest.approx(40 / 211, abs=1e-12)

    # Exact expected stopping time at max_steps=300 converges to exact analytical 3 * 7 = 21
    e_turns = tw.mean(ruin(3, 10, 300), mark="turns", exact=True)
    assert abs(float(e_turns) - 21.0) < 1e-4


def test_until_absorbing_skips_step_and_boundaries():
    # Step divides by s (would ZeroDivisionError if evaluated on absorbing state s == 0!)
    def safe_absorb():
        def step(s):
            drop = tw.choose((0, 1))
            return tw.where(drop == 1, s - 1, s - (1 // s))
        return tw.until(step, initial=3, stop=lambda s: s == 0, max_steps=50)

    d_safe = tw.dist(safe_absorb, exact=True)
    # At s=3 and s=2, 1//s == 0 (only drops w.p. 1/2); at s=1, 1//1 == 1 (always hits 0 on next step).
    # Surviving at s>0 after 50 steps requires at most 2 drops in 50 flips (Wait: 2 drops from 3 reaches 1,
    # and on the very next step 1 ALWAYS drops to 0! So surviving requires <= 1 drop in first 49 flips,
    # or 2nd drop on flip 50): check exact closed form!
    assert sum(d_safe.values()) == Fraction(1)
    assert d_safe[0] > Fraction(999_999, 1_000_000)
    assert d_safe[3] == Fraction(1, 2**50)

    # max_steps = 0
    assert tw.dist(lambda: tw.until(lambda s: s + 1, 5, stop=lambda s: s == 10, max_steps=0), exact=True) == {
        5: Fraction(1)
    }
    assert tw.prob(
        lambda: tw.until(lambda s: s + 1, 5, stop=lambda s: s == 10, max_steps=0, require_stop=True),
        exact=True,
    ) == Fraction(0)

    # Already stopped at initial state
    assert tw.dist(lambda: tw.until(lambda s: s + tw.choose((1, 2)), 0, stop=lambda s: s == 0, max_steps=100), exact=True) == {
        0: Fraction(1)
    }

    # Non-stationary until fallback
    def nonstat_until():
        return tw.until(
            lambda s, t: s + tw.choose((0, t + 1)),
            initial=0,
            stop=lambda s: s >= 3,
            max_steps=4,
        )

    d = tw.dist(nonstat_until, exact=True)
    assert sum(d.values()) == Fraction(1)
    assert all(k >= 0 for k in d)


# ---------------------------------------------------------------------------
# 4. Callable Policy object from tw.best() & decide(..., state=...)
# ---------------------------------------------------------------------------

def test_policy_push_your_luck_ladder():
    def ladder():
        bank = 0
        alive = 1
        for rnd in range(4):
            act = tw.decide(
                (0, 1),
                mode="max",
                name=f"roll_r{rnd}",
                state={"bank": bank, "alive": alive},
            )
            die = tw.choose(range(1, 7), name=f"die_r{rnd}")
            rolling = (alive == 1) & (act == 1)
            busted = rolling & (die == 1)
            gained = rolling & (die > 1)
            bank = tw.where(busted, 0, tw.where(gained, bank + die, bank))
            alive = tw.where((alive == 1) & (act == 1) & (die > 1), 1, 0)
        return bank

    # Independent reference solver returning (value, policy_tables, exact_dist)
    memo_val: dict[tuple[int, int, int], Fraction] = {}
    memo_act: dict[tuple[int, int, int], int] = {}

    def solve(rnd: int, bank: int, alive: int) -> Fraction:
        key = (rnd, bank, alive)
        if key in memo_val:
            return memo_val[key]
        if rnd == 4:
            return Fraction(bank)
        best_v = None
        best_a = 0
        for act in (0, 1):
            ev = Fraction(0)
            for die in range(1, 7):
                if alive == 1 and act == 1:
                    if die == 1:
                        nb, na = 0, 0
                    else:
                        nb, na = bank + die, 1
                else:
                    nb, na = bank, 0
                ev += solve(rnd + 1, nb, na)
            ev /= 6
            if best_v is None or ev > best_v:
                best_v = ev
                best_a = act
        assert best_v is not None
        memo_val[key] = best_v
        memo_act[key] = best_a
        return best_v

    ref_ev = solve(0, 0, 1)

    # Exact outcome distribution under reference policy
    dist_cur: dict[tuple[int, int], Fraction] = {(0, 1): Fraction(1)}
    for rnd in range(4):
        dist_nxt: dict[tuple[int, int], Fraction] = {}
        for (bank, alive), p in dist_cur.items():
            act = memo_act[(rnd, bank, alive)]
            for die in range(1, 7):
                if alive == 1 and act == 1:
                    nb, na = (0, 0) if die == 1 else (bank + die, 1)
                else:
                    nb, na = bank, 0
                dist_nxt[(nb, na)] = dist_nxt.get((nb, na), Fraction(0)) + p / 6
        dist_cur = dist_nxt
    ref_dist: dict[int, Fraction] = {}
    for (bank, _), p in dist_cur.items():
        ref_dist[bank] = ref_dist.get(bank, Fraction(0)) + p

    res = tw.best(ladder)
    assert res.value == ref_ev
    pol = res.policy
    assert pol is not None
    assert pol.names == ("roll_r0", "roll_r1", "roll_r2", "roll_r3")
    assert pol.state_keys("roll_r2") == ("bank", "alive")

    # Round 0: always roll (EV = 20/6 > 0); test .action(), callable(), and dict argument
    assert pol.action("roll_r0", bank=0, alive=1) == 1
    assert pol("roll_r0", bank=0, alive=1) == 1
    assert pol.action("roll_r0", {"bank": 0, "alive": 1}) == 1

    # Round 3 (last round): roll iff (5/6)*(bank + 4) > bank <=> bank < 20!
    r3_table = pol.table("roll_r3")
    assert r3_table[{"bank": 15, "alive": 1}] == 1
    assert r3_table[{"bank": 18, "alive": 1}] == 1
    # Note: max bank entering round 3 is 6*3 = 18, so always roll when alive=1 in round 3!
    # Wait: let's verify against memo_act for EVERY entry in every round's table!
    all_tables = pol.table()
    assert set(all_tables.keys()) == {"roll_r0", "roll_r1", "roll_r2", "roll_r3"}
    for rnd in range(4):
        name = f"roll_r{rnd}"
        for st, act in all_tables[name].items():
            # When alive == 0, both actions give identical EV (tie), otherwise unique optimum
            if st["alive"] == 1:
                assert act == memo_act[(rnd, st["bank"], st["alive"])]
                assert pol.action(name, **dict(st)) == act

    # Exact outcome distribution under optimal policy
    pol_dist = pol.dist(exact=True)
    assert isinstance(pol_dist, tw.Distribution)
    assert pol_dist == ref_dist
    assert sum(pol_dist.values()) == Fraction(1)
    assert pol_dist.mean() == res.value
    assert pol.dist(exact=False).mean() == pytest.approx(float(res.value))

    # Zero-rejection exact trajectories following the optimal policy
    trajs = pol.sample(500, seed=7)
    assert len(trajs) == 500
    for tr in trajs:
        assert isinstance(tr, tw.PolicyTrajectory)
        assert tr.output in pol_dist
        # Re-simulate trajectory to verify every decision matches policy.action() AND output matches!
        bank, alive = 0, 1
        for rnd in range(4):
            dname = f"roll_r{rnd}"
            cname = f"die_r{rnd}"
            assert tr.states[dname] == {"bank": bank, "alive": alive}
            act = tr.decisions[dname]
            assert act == pol.action(dname, bank=bank, alive=alive)
            die = tr.choices[cname]
            if alive == 1 and act == 1:
                bank, alive = (0, 0) if die == 1 else (bank + die, 1)
            else:
                alive = 0
        assert tr.output == bank

    emp_mean = sum(tr.output for tr in trajs) / len(trajs)
    assert abs(emp_mean - float(res.value)) < 0.8


@pytest.mark.parametrize("mode", ["max", "min"])
def test_policy_constrained_conditional_chance_and_min_mode(mode: str):
    def model():
        bank = 1
        for i in range(4):
            fee = tw.decide((1, 0), mode=mode, name=f"fee{i}", state={"bank": bank})
            roll = tw.choose((0, 1, 1, 3), weights=(0, 1, 2, 2), name=f"roll{i}")
            tw.require(roll <= bank + fee)
            bank = bank + roll - fee
        return bank

    res = tw.best(model)
    pol = res.policy
    assert pol is not None
    d = pol.dist(exact=True)
    assert sum(d.values()) == Fraction(1)
    assert d.mean() == res.value

    trajs = pol.sample(200, seed=99)
    for tr in trajs:
        bank = 1
        for i in range(4):
            fee = tr.decisions[f"fee{i}"]
            roll = tr.choices[f"roll{i}"]
            assert fee == pol(f"fee{i}", bank=bank)
            assert roll <= bank + fee
            bank = bank + roll - fee
        assert tr.output == bank
        assert tr.output in d


def test_policy_auto_state_names_ambiguity_and_edge_cases():
    # 1. Without explicit state={...}: auto-names from live frontier choices
    def simple_game():
        roll = tw.choose((1, 2, 3, 4), name="roll")
        play = tw.decide((0, 1), mode="max", name="play")
        return tw.where(play == 1, roll, 2)

    res = tw.best(simple_game)
    pol = res.policy
    assert pol is not None
    assert pol.state_keys("play") == ("roll",)
    assert pol("play", roll=1) == 0
    assert pol("play", roll=3) == 1
    assert pol("play", roll=4) == 1
    assert pol.dist(exact=True) == {2: Fraction(1, 2), 3: Fraction(1, 4), 4: Fraction(1, 4)}
    assert pol.dist(exact=True).mean() == res.value

    # 2. Under-specified state={...} -> ambiguous .action() raises ValueError, but .dist()/.sample() stay exact!
    def ambiguous_state():
        x = tw.choose((0, 1), name="x")
        y = tw.choose((0, 1), name="y")
        # Optimal action is act == x, but user only tagged state={"y": y}
        act = tw.decide((0, 1), mode="max", name="pick", state={"y": y})
        return tw.where(act == x, 10, 0)

    res_amb = tw.best(ambiguous_state)
    assert res_amb.value == Fraction(10)
    assert res_amb.policy is not None
    with pytest.raises(ValueError, match="ambiguous"):
        res_amb.policy.action("pick", y=0)
    # Internal frontier policy still produces the 100% exact distribution & samples!
    assert res_amb.policy.dist(exact=True) == {10: Fraction(1)}
    assert all(tr.output == 10 for tr in res_amb.policy.sample(20, seed=1))

    # 3. Error handling for unknown decision, missing/extra keys, unreachable state
    with pytest.raises(KeyError, match="Unknown decision"):
        pol.action("nope", roll=1)
    with pytest.raises(KeyError, match="missing state keys"):
        pol.action("play")
    with pytest.raises(KeyError, match="unexpected state keys"):
        pol.action("play", roll=1, extra=2)
    with pytest.raises(KeyError, match="Unreachable state"):
        pol.action("play", roll=99)
    with pytest.raises(ValueError, match="nonnegative integer"):
        pol.sample(-1)
    assert pol.sample(0) == []

    # 4. No-decision and constant programs still expose a valid Policy
    r_const = tw.best(lambda: 7)
    assert r_const.policy is not None
    assert r_const.policy.names == ()
    assert r_const.policy.table() == {}
    assert r_const.policy.dist(exact=True) == {7: Fraction(1)}
    assert r_const.policy.sample(3, seed=0)[0].output == 7

    # 5. Combining decide() with tw.scan()!
    def pick_then_markov():
        # Decide between starting at state 0 or state 2 of a 3-state biased chain for 10 steps
        start = tw.decide((0, 2), mode="max", name="start")
        def step(s):
            return tw.switch(
                s,
                {
                    0: tw.choose((0, 1), weights=(3, 1)),
                    1: tw.choose((0, 1, 2), weights=(1, 2, 1)),
                },
                default=tw.choose((1, 2), weights=(1, 3)),
            )
        final = tw.scan(step, start, steps=10)
        return final * 10

    r_comb = tw.best(pick_then_markov)
    assert r_comb.decisions == {"start": 2}
    assert r_comb.policy is not None
    assert r_comb.policy("start") == 2
    assert r_comb.policy.dist(exact=True).mean() == r_comb.value
    assert len(r_comb.policy.sample(20, seed=5)) == 20

    # 6. decide() inside tw.scan() falls back to unrolling and solves with Policy
    def scan_with_decide():
        def step(bank):
            act = tw.decide((0, 1), mode="max", name="bet", state={"bank": bank})
            coin = tw.flip(Fraction(2, 3))
            return tw.where(act == 1, tw.where(coin, bank + 2, bank - 1), bank)
        return tw.scan(step, 0, steps=3)

    r_sd = tw.best(scan_with_decide)
    # Each step has E[+2 w.p. 2/3, -1 w.p. 1/3] = +1 > 0 -> always bet -> EV = 3
    assert r_sd.value == Fraction(3)
    assert r_sd.policy is not None
    assert r_sd.policy.dist(exact=True).mean() == Fraction(3)
    assert len(r_sd.policy.names) == 3  # bet, bet#2, bet#3
