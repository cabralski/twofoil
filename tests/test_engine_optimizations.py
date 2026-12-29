"""Tests for Section 1.2: CRT dispatch, sub-DAG NTT/WHT, generalized forest BP,
engine hot-loop/int-mass optimizations, and repeated_blocks table-size threshold.
"""

from __future__ import annotations

import random
from collections import Counter
from fractions import Fraction

import pytest

import twofoil as tw
from tests.test_reference import _check_queries, _enumerate, _normalize
from twofoil.compiler import compile_program
from twofoil.engine import (
    _NonNegIntSemiring,
    _prepare_scaled_int_masses,
    run_forward,
    should_use_crt,
)
from twofoil.forest import plan_forest
from twofoil.queries import _count_sweep, _repeated_blocks_eligible
from twofoil.semirings import ExactIntSemiring, ProbabilitySemiring


# ---------------------------------------------------------------------------
# 1. run_crt_count() Python int vs CRT selection
# ---------------------------------------------------------------------------


def test_crt_auto_uses_single_pass_int_and_explicit_crt_still_works():
    def mod_sum():
        s = 0
        for _ in range(40):
            s = (s + tw.choose(range(6))) % 7
        tw.require(s == 0)

    c_auto, st_auto = tw.count(mod_sum, return_stats=True)
    c_false, st_false = tw.count(mod_sum, use_crt=False, return_stats=True)
    c_true, st_true = tw.count(mod_sum, use_crt=True, return_stats=True)

    assert c_auto == c_false == c_true
    assert st_auto.backend == "exact_int_dp"
    assert st_false.backend == "exact_int_dp"
    assert st_true.backend.startswith("crt_dp(")
    assert should_use_crt(10**50, "auto") is False
    assert should_use_crt(10**50, True) is True
    assert should_use_crt(10**50, False) is False
    assert should_use_crt(None, True) is False

    with pytest.raises(ValueError, match="use_crt"):
        tw.count(mod_sum, use_crt="bogus")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Sub-DAG NTT / WHT collapse (constrained, weighted, unary-filtered, shifted)
# ---------------------------------------------------------------------------


def test_ntt_subdag_collapse_constrained_sum_and_unary_filters():
    def constrained_dice():
        xs = []
        for i in range(12):
            x = tw.choose(range(1, 7), name=f"d{i}")
            tw.require(x != 1)
            if i % 3 == 0:
                tw.weight(x)
            xs.append(x)
        total = sum(xs)
        tw.require(total >= 50)
        return total

    traced = tw.trace(constrained_dice)
    p_folded = tw.plan(traced, keep_output=True)
    assert len(p_folded.ntt_folds) == 1
    assert p_folded.ntt_fastpath is None  # downstream require(total >= 50) remains
    assert "Collapsed 1 independent NTT/WHT sub-DAG" in tw.explain(traced, query="dist")

    # Cross-check against unfolded exact DP (keep_assignments=True disables folding)
    p_unfolded_cnt = compile_program(traced, keep_output=False, keep_assignments=True)
    assert not p_unfolded_cnt.ntt_folds
    exact_cnt = run_forward(p_unfolded_cnt, ExactIntSemiring()).get((), 0)

    p_unfolded_dist = compile_program(traced, keep_output=True, keep_assignments=True)
    raw_dist = run_forward(p_unfolded_dist, ProbabilitySemiring())
    tot = sum(raw_dist.values(), Fraction(0))
    exact_dist = {k[0]: v / tot for k, v in raw_dist.items()}

    assert tw.count(traced) == exact_cnt
    assert tw.count(traced, use_crt=True) == exact_cnt
    assert tw.count(traced, mod=1009) == exact_cnt % 1009
    assert tw.prob(traced, exact=True) == Fraction(exact_cnt, 6**12)
    assert tw.dist(traced, exact=True) == exact_dist

    samps = tw.sample(traced, 50, seed=7)
    assert all(v in exact_dist for v in samps)


def test_ntt_subdag_two_sums_negative_domains_and_residual_operand():
    def coupled_model():
        a = tw.choose((0, 1, 2), name="a")
        b = tw.choose((0, 1, 2), name="b")
        tw.require(a != b)
        s1 = a + sum(tw.choose((-1, 0, 1), weights=(1, 2, 1)) for _ in range(8))
        s2 = sum(tw.choose((0, 2, 4)) for _ in range(8))
        tw.require(s1 + s2 >= 20)
        return s1

    traced = tw.trace(coupled_model)
    p = tw.plan(traced, keep_output=True)
    assert len(p.ntt_folds) == 2

    # Cross-check against unfolded DP
    p_cnt = compile_program(traced, keep_output=False, keep_assignments=True)
    exact_cnt = run_forward(p_cnt, ExactIntSemiring()).get((), 0)
    p_dist = compile_program(traced, keep_output=True, keep_assignments=True)
    raw = run_forward(p_dist, ProbabilitySemiring())
    tot = sum(raw.values(), Fraction(0))
    exact_dist = {k[0]: v / tot for k, v in raw.items()}

    assert tw.count(traced) == exact_cnt
    assert tw.dist(traced, exact=True) == exact_dist
    assert tw.prob(traced, exact=True) == Fraction(exact_cnt, 3 * 3 * (4**8) * (3**8))


def test_ntt_subdag_xor_with_unary_weights_and_downstream_constraint():
    def xor_constrained():
        acc = 1  # nonzero constant XOR offset
        for i in range(9):
            x = tw.choose(range(8), name=f"x{i}")
            tw.require(x != 7)
            if i == 0:
                tw.weight(x + 1)
            acc = acc ^ x
        tw.require((acc & 1) == 0)
        return acc

    traced = tw.trace(xor_constrained)
    assert len(tw.plan(traced).ntt_folds) == 1

    p_cnt = compile_program(traced, keep_output=False, keep_assignments=True)
    exact_cnt = run_forward(p_cnt, ExactIntSemiring()).get((), 0)
    p_dist = compile_program(traced, keep_output=True, keep_assignments=True)
    raw = run_forward(p_dist, ProbabilitySemiring())
    tot = sum(raw.values(), Fraction(0))
    exact_dist = {k[0]: v / tot for k, v in raw.items()}

    assert tw.count(traced) == exact_cnt
    assert tw.dist(traced, exact=True) == exact_dist
    assert tw.prob(traced, exact=True) == Fraction(exact_cnt, 8**9)


def test_ntt_subdag_impossible_unary_and_duplicate_unary_weight():
    def impossible_unary():
        xs = []
        for i in range(8):
            x = tw.choose(range(3))
            if i == 3:
                tw.require(x > 10)
            xs.append(x)
        return sum(xs)

    assert tw.count(impossible_unary) == 0
    assert tw.prob(impossible_unary, exact=True) == Fraction(0)
    assert tw.dist(impossible_unary, exact=True) == {}

    def dup_weight():
        xs = []
        for i in range(8):
            x = tw.choose((1, 2))
            if i == 0:
                tw.weight(x)
                tw.weight(x)  # duplicate weight must square!
            xs.append(x)
        return sum(xs)

    traced = tw.trace(dup_weight)
    p_unfolded = compile_program(traced, keep_output=False, keep_assignments=True)
    exact_cnt = run_forward(p_unfolded, ExactIntSemiring()).get((), 0)
    assert tw.count(traced) == exact_cnt
    assert tw.prob(traced, exact=True) == Fraction(exact_cnt, 2**8)


def test_ntt_sample_preserves_output_dependencies():
    def ret_first_and_sum():
        xs = [tw.choose((0, 1), name=f"x{i}") for i in range(10)]
        s = sum(xs)
        tw.require(s == 5)
        return (xs[0], s)

    samps = tw.sample(ret_first_and_sum, 30, seed=11)
    assert all(x0 in (0, 1) and s == 5 for x0, s in samps)


# ---------------------------------------------------------------------------
# 3. Generalized forest.py: weighted, rational, non-int, prob/dist/marginals/sample
# ---------------------------------------------------------------------------


def test_forest_binary_tree_marginals_prob_dist_sample_exact():
    # Complete binary tree of 31 nodes (pathwidth = 5, treewidth = 1)
    n = 31

    def binary_tree():
        xs = [tw.flip(Fraction(2, 5), name=f"n{i}") for i in range(n)]
        for i in range(n):
            left, right = 2 * i + 1, 2 * i + 2
            if left < n:
                tw.require(xs[i] + xs[left] <= 1)
            if right < n:
                tw.require(xs[i] + xs[right] <= 1)
        return (xs[0], xs[1])

    traced = tw.trace(binary_tree)
    assert plan_forest(traced) is not None
    assert plan_forest(traced, for_dist=True) is not None

    p_val, p_st = tw.prob(traced, exact=True, return_stats=True)
    assert p_st.backend == "forest"
    assert 0 < p_val < 1

    d_val, d_st = tw.dist(traced, exact=True, return_stats=True)
    assert d_st.backend == "forest"
    assert sum(d_val.values()) == Fraction(1)
    assert (1, 1) not in d_val  # root and left child cannot both be 1

    m_val, m_st = tw.marginals(traced, exact=True, return_stats=True)
    assert m_st.backend == "forest"
    assert len(m_val) == n
    # Root marginal must match sum of (xs[0], xs[1]) distribution!
    assert m_val["n0"][0] == d_val[(0, 0)] + d_val[(0, 1)]
    assert m_val["n0"][1] == d_val[(1, 0)]
    # Symmetry between left and right subtrees of root
    assert m_val["n1"] == m_val["n2"]

    s_val, s_st = tw.sample(traced, n=200, seed=3, return_stats=True)
    assert s_st.backend == "forest"
    assert len(s_val) == 200
    assert all(pair in d_val for pair in s_val)

    for q in ("count", "prob", "dist", "marginals", "sample"):
        assert "treewidth 1" in tw.explain(traced, query=q)


def test_forest_non_integer_string_domains_and_pairwise_weights():
    colors = ("R", "G", "B")

    def coloring_tree():
        c0 = tw.choose(colors, name="c0")
        c1 = tw.choose(colors, name="c1")
        c2 = tw.choose(colors, name="c2")
        tw.require(c0 != c1)
        tw.require(c1 != c2)
        tw.weight(tw.where(c0 == "R", 2, 1))
        tw.weight(tw.where(c1 == c2, 1, 3))
        return c0

    traced = tw.trace(coloring_tree)
    assert plan_forest(traced) is not None
    assert plan_forest(traced, for_dist=True) is not None

    # Exact brute force: c0 in R,G,B (weight 2 for R, 1 for G/B), c1 != c0 (2 choices),
    # c2 != c1 (2 choices), pairwise weight 3 for all valid (c1 != c2).
    # Total mass = (2 + 1 + 1) * 2 * 2 * 3 = 48.
    assert tw.count(traced) == 48
    assert tw.prob(traced, exact=True) == Fraction(48, 27)
    assert tw.dist(traced, exact=True) == {"R": Fraction(1, 2), "G": Fraction(1, 4), "B": Fraction(1, 4)}
    m = tw.marginals(traced, exact=True)
    assert m["c0"] == {"R": Fraction(1, 2), "G": Fraction(1, 4), "B": Fraction(1, 4)}
    assert sum(m["c1"].values()) == Fraction(1)
    assert all(v in colors for v in tw.sample(traced, 30, seed=5))


@pytest.mark.parametrize("seed", range(40))
def test_random_weighted_forests_match_exhaustive_reference(seed):
    rng = random.Random(seed)
    n = rng.randint(2, 5)

    def model():
        xs = []
        for i in range(n):
            dom = [0, 1, 2]
            wts = [rng.randint(1, 3), rng.randint(0, 3), rng.randint(1, 3)]
            xs.append(tw.choose(dom, weights=wts, name=f"x{i}"))
        # Build a random spanning forest (edges connect i to some parent < i)
        for i in range(1, n):
            if rng.randrange(4) != 0:
                p = rng.randrange(i)
                if rng.randrange(2):
                    tw.require(xs[p] + xs[i] <= rng.randint(2, 3))
                else:
                    tw.require(xs[p] != xs[i])
                if rng.randrange(2):
                    tw.weight(1 + xs[p] + xs[i])
        if rng.randrange(3) == 0:
            tw.weight(2 + xs[0])
        if rng.randrange(3) == 0:
            tw.weight(3)
        mode = rng.randrange(4)
        if mode == 0:
            return xs[0]
        if mode == 1:
            return xs[-1] + 1
        if mode == 2:
            return (xs[0], xs[1])
        return 7

    traced = tw.trace(model)
    _check_queries(traced)


def test_forest_negative_weights_allowed_in_count_rejected_in_prob():
    def signed_tree():
        a = tw.choose((0, 1), name="a")
        b = tw.choose((0, 1), name="b")
        tw.require(a + b <= 1)
        tw.weight(tw.where(a == 0, -2, 3))
        return a

    traced = tw.trace(signed_tree)
    assert plan_forest(traced) is not None
    # (0,0): -2, (0,1): -2, (1,0): 3 -> sum = -1
    assert tw.count(traced) == -1
    assert tw.count(traced, mod=7) == 6
    for q in (tw.prob, tw.dist, tw.marginals, tw.sample):
        with pytest.raises(ValueError, match="nonnegative"):
            q(traced)


def test_forest_zero_arity_impossible_and_rational_weights():
    def rat_tree():
        a = tw.flip(Fraction(1, 3), name="a")
        b = tw.flip(Fraction(3, 5), name="b")
        tw.require(a + b <= 1)
        tw.weight(Fraction(1, 2))
        return a

    traced = tw.trace(rat_tree)
    assert plan_forest(traced) is not None
    # Surv: (0,0): 2/3*2/5 = 4/15; (0,1): 2/3*3/5 = 6/15; (1,0): 1/3*2/5 = 2/15. Total = 12/15 = 4/5; * 1/2 = 2/5.
    assert tw.count(traced) == Fraction(2, 5)
    assert tw.prob(traced, exact=True) == Fraction(2, 5)
    assert tw.dist(traced, exact=True) == {0: Fraction(5, 6), 1: Fraction(1, 6)}
    assert tw.marginals(traced, exact=True) == {
        "a": {0: Fraction(5, 6), 1: Fraction(1, 6)},
        "b": {0: Fraction(1, 2), 1: Fraction(1, 2)},
    }
    samps = tw.sample(traced, 100, seed=0)
    assert set(samps).issubset({0, 1})


# ---------------------------------------------------------------------------
# 4. Scaled integer masses, fused det chains & compiled evaluators
# ---------------------------------------------------------------------------


def test_scaled_int_masses_exact_on_rational_choices_prior_and_const_weights():
    def model():
        x = tw.flip(Fraction(1, 3), name="x")
        y = tw.flip(Fraction(2, 7), name="y")
        z = tw.flip(0.4, name="z")
        tw.require((x ^ y ^ z) == 1)  # triggers Abelian elimination + PRIOR!
        tw.weight(Fraction(3, 5))
        return (x, y)

    traced = tw.trace(model)
    compiled = compile_program(traced, keep_output=False)
    assert _prepare_scaled_int_masses(compiled) is not None

    # Exhaustive check
    expected_p = Fraction(0)
    joint_expected: dict[tuple[int, int], Fraction] = {}
    px = (Fraction(2, 3), Fraction(1, 3))
    py = (Fraction(5, 7), Fraction(2, 7))
    pz = (Fraction(3, 5), Fraction(2, 5))
    for vx in (0, 1):
        for vy in (0, 1):
            for vz in (0, 1):
                if (vx ^ vy ^ vz) == 1:
                    w = px[vx] * py[vy] * pz[vz] * Fraction(3, 5)
                    expected_p += w
                    joint_expected[(vx, vy)] = joint_expected.get((vx, vy), Fraction(0)) + w

    assert tw.prob(traced, exact=True) == expected_p
    assert tw.dist(traced, exact=True) == {k: v / expected_p for k, v in joint_expected.items()}
    m = tw.marginals(traced, exact=True)
    assert m["x"][1] == (joint_expected[(1, 0)] + joint_expected[(1, 1)]) / expected_p
    samps = tw.sample(traced, 50, seed=42)
    assert all(s in joint_expected for s in samps)


def test_dynamic_rational_weight_falls_back_cleanly_to_fraction():
    def model():
        x = tw.choose((1, 2, 3), name="x")
        y = tw.choose((1, 2, 3), name="y")
        tw.require(x + y >= 3)
        tw.weight(tw.table(lambda v: Fraction(1, v), x))
        return x

    # Surv: (1,2),(1,3) -> 2*1; (2,1),(2,2),(2,3) -> 3*(1/2); (3,1),(3,2),(3,3) -> 3*(1/3) = 1. Sum = 9/2.
    assert tw.prob(model, exact=True) == Fraction(9, 18)
    assert tw.dist(model, exact=True) == {1: Fraction(4, 9), 2: Fraction(3, 9), 3: Fraction(2, 9)}
    assert tw.marginals(model, exact=True)["x"] == {1: Fraction(4, 9), 2: Fraction(3, 9), 3: Fraction(2, 9)}


# ---------------------------------------------------------------------------
# 5. repeated_blocks table-size threshold (no hardcoded len(live_in) <= 4 cap)
# ---------------------------------------------------------------------------


def test_repeated_blocks_threshold_uses_domain_product_not_4_var_cap():
    # A 6-bit sliding-window binary constraint has len(live_in) == 6 > 4,
    # yet its transition table is tiny: 2^6 * 2 = 128 entries (7 bits <= 10 bits).
    def six_bit_window():
        xs = [tw.choose((0, 1), name=f"b{i}") for i in range(18)]
        for i in range(len(xs) - 6):
            tw.require(xs[i] + xs[i + 1] + xs[i + 2] + xs[i + 3] + xs[i + 4] + xs[i + 5] + xs[i + 6] <= 3)

    traced = tw.trace(six_bit_window)
    linear = compile_program(traced, keep_output=False, use_geometric_planner=False)
    compiled, blocks = _count_sweep(traced)
    assert blocks is not None
    assert max(len(step.live_in) for step, _ in blocks) >= 6
    assert _repeated_blocks_eligible(linear, blocks)
    # Short-circuited directly to linear repeated blocks without multi-start geometric search
    assert compiled.selected_planner == "trace"

    c, st = tw.count(traced, return_stats=True)
    assert st.backend == "repeated_blocks"
    assert c == tw.count(traced, use_crt=False)
    assert c > 0

    # Conversely, 2 live-in variables of domain size 64 have len(live_in) == 2 <= 4,
    # yet transition table size is 64 * 64 * 64 = 2^18 >> 2^10 -> must NOT blindly skip planner!
    def wide_domain_3vars():
        xs = [tw.choose(range(64), name=f"w{i}") for i in range(6)]
        for i in range(len(xs) - 2):
            tw.require(xs[i] + xs[i + 1] + xs[i + 2] <= 100)

    lin_wide = compile_program(tw.trace(wide_domain_3vars), keep_output=False, use_geometric_planner=False)
    from twofoil.engine import repeated_blocks

    wide_blocks = repeated_blocks(lin_wide)
    assert wide_blocks is not None
    assert not _repeated_blocks_eligible(lin_wide, wide_blocks)
