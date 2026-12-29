"""Core query tests: count, dist, sample, gf, moments, best, leakage."""

from __future__ import annotations

import math
from collections import Counter
from fractions import Fraction

import pytest

import twofoil as tf


def test_count_2d6_sum_7_and_crt_equivalence():
    def prog():
        a = tf.choose(range(1, 7))
        b = tf.choose(range(1, 7))
        tf.require(a + b == 7)

    assert tf.count(prog, use_crt=True) == 6
    assert tf.count(prog, use_crt=False) == 6
    assert tf.count(prog, mod=5) == 1
    assert tf.count(prog, mod=2) == 0


def test_large_exact_count_over_100_rolls():
    # 60 rolls of d6 with no constraints = 6^60 (~4.88e46, requires >150 bits -> multi-prime CRT!)
    def sixty_d6():
        total = 0
        for _ in range(60):
            total = total + tf.choose(range(1, 7))
        return total

    assert tf.count(sixty_d6, use_crt=True) == 6**60
    assert tf.count(sixty_d6, mod=998_244_353) == pow(6, 60, 998_244_353)


def test_dist_and_ntt_fastpath_exact():
    def ten_d6():
        total = 0
        for _ in range(10):
            total = total + tf.choose(range(1, 7))
        return total

    p = tf.plan(ten_d6, keep_output=True)
    assert p.ntt_fastpath is not None
    assert p.ntt_fastpath[0] == "ADD"

    exact_d = tf.dist(ten_d6, exact=True)
    assert exact_d[10] == Fraction(1, 6**10)
    assert exact_d[60] == Fraction(1, 6**10)
    assert sum(exact_d.values()) == Fraction(1)
    # Symmetry around 35
    for k in range(10, 36):
        assert exact_d[k] == exact_d[70 - k]


def test_dist_xor_wht_fastpath():
    def ten_xor():
        acc = 0
        for _ in range(10):
            acc = acc ^ tf.choose((0, 1, 2, 3), weights=(1, 2, 3, 4))
        return acc

    p = tf.plan(ten_xor, keep_output=True)
    assert p.ntt_fastpath is not None
    assert p.ntt_fastpath[0] == "XOR"

    d_fast = tf.dist(ten_xor, exact=True)
    assert sum(d_fast.values()) == Fraction(1)
    # Cross-check against brute force via direct 1-step multiplication
    dist_one = [Fraction(1, 10), Fraction(2, 10), Fraction(3, 10), Fraction(4, 10)]
    cur = [Fraction(1), Fraction(0), Fraction(0), Fraction(0)]
    for _ in range(10):
        nxt = [Fraction(0)] * 4
        for i in range(4):
            for j in range(4):
                nxt[i ^ j] += cur[i] * dist_one[j]
        cur = nxt
    for k in range(4):
        assert d_fast[k] == cur[k]


def test_moments_dual_number_exact():
    def fifty_d6():
        total = 0
        for _ in range(50):
            total = total + tf.choose(range(1, 7))
        return total

    m = tf.moments(fifty_d6, order=4)
    # Exact d6: mean = 7/2, var = 35/12, excess kurtosis of 1d6 = -1.2685714... (-444/350)
    assert m.mean == Fraction(50 * 7, 2)
    assert m.variance == Fraction(50 * 35, 12)
    assert abs(m.skewness) < 1e-12
    # Excess kurtosis scales as 1/n for iid sums: (-126/100 ... exact: -444/350 / 50)
    # Exact 1d6 fourth central moment = 707/48, var^2 = 1225/144 -> kurt_1 = (707/48)/(1225/144) - 3 = -1.26857142857
    expected_kurt_50 = ((Fraction(707, 48) / (Fraction(35, 12) ** 2)) - 3) / 50
    assert abs(m.kurtosis - float(expected_kurt_50)) < 1e-9


def test_gf_dyck_paths_catalan():
    def dyck(n_pairs: int):
        def prog():
            u = tf.symbol("u")
            h = 0
            for _ in range(2 * n_pairs):
                step = tf.choose((-1, 1))
                h = h + step
                tf.require(h >= 0)
                with tf.when(step == 1):
                    tf.weight(u)
            tf.require(h == 0)
        return prog

    catalans = [1, 1, 2, 5, 14, 42]
    for n, cn in enumerate(catalans[1:], start=1):
        poly = tf.gf(dyck(n))
        assert poly.coeff(u=n) == cn


def test_gf_multivariate():
    def prog():
        x = tf.symbol("x")
        y = tf.symbol("y")
        for _ in range(3):
            c = tf.choose((0, 1))
            with tf.when(c == 0):
                tf.weight(x)
            with tf.when(c == 1):
                tf.weight(y)

    poly = tf.gf(prog)
    # (x + y)^3 = x^3 + 3 x^2 y + 3 x y^2 + y^3
    assert poly.coeff(x=3) == 1
    assert poly.coeff(x=2, y=1) == 3
    assert poly.coeff(x=1, y=2) == 3
    assert poly.coeff(y=3) == 1
    assert poly.eval({"x": 2, "y": 3}) == 125


def test_sample_exact_distribution_and_constraints():
    def parity_triple():
        a = tf.choose((0, 1), name="a")
        b = tf.choose((0, 1), name="b")
        c = tf.choose((0, 1), name="c")
        tf.require((a ^ b ^ c) == 0)
        return (a, b, c)

    samples = tf.sample(parity_triple, n=800, seed=123)
    assert len(samples) == 800
    valid_set = {(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)}
    assert set(samples).issubset(valid_set)
    counts = Counter(samples)
    # Each of the 4 valid triples should appear roughly ~200 times
    for triple in valid_set:
        assert 150 <= counts[triple] <= 250


def test_best_tropical_and_expectimax():
    # Pure tropical optimization: maximize 2*x + 3*y subject to x + y <= 4
    def pure_opt():
        x = tf.decide(range(5), mode="max", name="x")
        y = tf.decide(range(5), mode="max", name="y")
        tf.require(x + y <= 4)
        return 2 * x + 3 * y

    res = tf.best(pure_opt)
    assert res.value == Fraction(12)
    assert res.decisions == {"x": 0, "y": 4}

    # Expectimax: roll d6, decide whether to keep or reroll once -> EV = (4+5+6)/6 + (3/6)*3.5 = 17/4 = 4.25
    def one_reroll():
        first = tf.choose(range(1, 7), name="first")
        reroll = tf.decide((0, 1), mode="max", name="reroll")
        second = tf.choose(range(1, 7), name="second")
        return tf.where(reroll == 1, second, first)

    ev = tf.best(one_reroll)
    assert ev.value == Fraction(17, 4)


def test_leakage_exact_information_flow():
    # Perfect secrecy (one-time pad): 0 bits leaked!
    def otp():
        s = tf.choose(range(8))
        k = tf.choose(range(8))
        return (s, s ^ k)

    rep_otp = tf.leakage(otp)
    assert abs(rep_otp.prior_entropy - 3.0) < 1e-12
    assert abs(rep_otp.shannon_leakage) < 1e-12
    assert abs(rep_otp.min_entropy_leakage) < 1e-12
    assert abs(rep_otp.bayes_vulnerability - 1 / 8) < 1e-12

    # Leaking only the parity bit of a 3-bit secret: leaks exactly 1.0 bit!
    def parity_leak():
        s = tf.choose(range(8))
        return (s, s & 1)

    rep_par = tf.leakage(parity_leak)
    assert abs(rep_par.shannon_leakage - 1.0) < 1e-12
    assert abs(rep_par.min_entropy_leakage - 1.0) < 1e-12
    assert abs(rep_par.bayes_vulnerability - 1 / 4) < 1e-12


def test_bool_expr_raises_helpful_error():
    def bad():
        x = tf.choose((0, 1))
        if x == 1:
            return 1
        return 0

    with pytest.raises(TypeError, match="where"):
        tf.count(bad)
