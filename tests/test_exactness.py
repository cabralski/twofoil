"""Small regression cases for exactness, invalid inputs and backend selection."""

from fractions import Fraction

import pytest

import twofoil as tw


def test_unused_choices_still_multiply_count():
    def model():
        tw.choose(range(6))

    assert tw.count(model) == 6
    assert tw.count(model, mod=5) == 1
    assert tw.gf(model).terms == {(): 6}


def test_elimination_preserves_unreturned_free_variables():
    def model():
        x, y = tw.choose(range(2)), tw.choose(range(2))
        tw.require((x ^ y) == 1)

    assert len(tw.plan(model).eliminated_abelian_vars) == 1
    assert tw.count(model) == tw.count(model, use_crt=False) == 2
    assert tw.prob(model, exact=True) == Fraction(1, 2)
    assert tw.joint(model) == {(0, 1): 0.5, (1, 0): 0.5}


@pytest.mark.parametrize("w", [10**12, 10**100, -5, 0, Fraction(1, 3)])
def test_explicit_weights_bypass_unproven_crt_bound(w):
    def model():
        tw.weight(w)
        return tw.choose(range(2))

    assert tw.count(model) == tw.count(model, use_crt=False) == 2 * w
    assert tw.count(model, mod=7) == int(2 * Fraction(w).numerator * pow(Fraction(w).denominator, -1, 7)) % 7


def test_rational_choice_and_float_complement():
    def model():
        x = tw.flip(0.7)
        tw.require(x == 0)
        return x

    assert tw.prob(model, exact=True) == tw.count(model) == Fraction(3, 10)
    assert tw.count(model, mod=7) == 1
    assert tw.count(lambda: tw.flip()) == 1


def test_list_keys_are_frozen_but_samples_keep_structure():
    def model():
        x = tw.choose((1, 2))
        return [x, (None, [x + 1])]

    assert tw.dist(model) == {(1, (None, (2,))): 0.5, (2, (None, (3,))): 0.5}
    for x, pair in tw.sample(model, 5, seed=9):
        assert pair == (None, [x + 1])


@pytest.mark.parametrize("p", [-0.01, 1.5, float("inf"), float("nan"), Fraction(-1, 10)])
def test_invalid_probabilities(p):
    with pytest.raises(ValueError, match="probability"):
        tw.dist(lambda: tw.flip(p))
    with pytest.raises(ValueError, match="quantile"):
        tw.quantile(lambda: tw.flip(), p)


@pytest.mark.parametrize("weights", [(), (1,), (1, 2, 3), (0, 0), (1, -1), (float("inf"), 0), (float("nan"), 1)])
def test_invalid_weights(weights):
    with pytest.raises(ValueError):
        tw.dist(lambda: tw.choose(range(2), weights=weights))


@pytest.mark.parametrize("mod", [0, -1, 0.1, True])
def test_bad_modulus(mod):
    with pytest.raises(ValueError, match="positive integer"):
        tw.count(lambda: tw.choose(range(2)), mod=mod)


def test_negative_mass_rejected_for_probabilities():
    def model():
        x = tw.choose(range(2))
        tw.weight(x - 1)
        return x

    for query in (tw.dist, tw.prob, tw.sample, tw.marginals, tw.solve):
        with pytest.raises(ValueError, match="nonnegative"):
            query(model)


def test_exact_draw_can_reach_tiny_last_interval(monkeypatch):
    # A fixed 64-bit fractional draw cannot land in the last interval here.
    weight = 2**100
    monkeypatch.setattr("random.Random.randrange", lambda self, stop: stop - 1)
    assert tw.sample(lambda: tw.choose((0, 1), weights=(weight, 1))) == [1]


def test_seeded_sampling_and_zero_draws():
    assert tw.sample(lambda: tw.flip(), n=0) == []
    assert tw.sample(lambda: tw.flip(), 30, seed=42) == tw.sample(lambda: tw.flip(), 30, seed=42)


def test_sampler_skips_dead_expressions():
    def model():
        x = tw.choose([0, 1])
        tw.table(lambda v: 1 // v, x)
        return x

    assert set(tw.sample(model, 10, seed=0)) == set(tw.dist(model))


def test_sparse_domain_avoids_huge_dense_allocation():
    def model():
        return sum(tw.choose([0, 10**12]) for _ in range(8))

    assert tw.plan(model).ntt_fastpath is None
    assert tw.dist(model, exact=True)[4 * 10**12] == Fraction(70, 256)


def test_reused_choice_is_not_independent():
    def model():
        x = tw.choose(range(2))
        return sum([x] * 8)

    assert tw.plan(model).ntt_fastpath is None
    assert tw.dist(model) == {0: 0.5, 8: 0.5}


def test_rational_weights_are_ineligible_for_integer_transform():
    def model():
        return sum(tw.flip(Fraction(1, 3)) for _ in range(8))

    assert tw.plan(model).ntt_fastpath is None
    assert tw.dist(model, exact=True)[8] == Fraction(1, 3**8)
