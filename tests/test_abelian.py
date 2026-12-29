"""Regression tests for successive digits and the compiler's affine decoders."""

from fractions import Fraction
from itertools import product

import pytest

import twofoil as tw


@pytest.mark.parametrize(("q", "matrix", "rhs", "order"), [
    (4, [[2]], [1], [0]),  # Nonunit cannot divide the RHS.
    (8, [[2, 1], [4, 2]], [3, 5], [1, 0]),
    (8, [[2, 1, 0], [0, 2, 3]], [3, 1], [1, 0, 2]),
    (9, [[1, 3], [3, 0]], [5, 6], [0, 1]),
    (12, [[4, 4], [3, 9]], [8, 6], [0, 1]),  # Different pivots modulo 3 and 4.
    (12, [[6, 2, 1], [0, 4, 0]], [7, 4], [0, 1, 2]),
])
def test_digits_against_prefix_projections(q, matrix, rhs, order):
    spec = tw.successive_digits(matrix, rhs, order, q)
    solutions = [
        x for x in product(range(q), repeat=len(order))
        if all((sum(a * b for a, b in zip(row, x)) - r) % q == 0
               for row, r in zip(matrix, rhs))
    ]
    assert spec.code_size == len(solutions)
    if not solutions:
        assert spec.digit_sizes == (0,) * len(order)
        assert not spec.free_vars and not spec.forced_rules
        return
    previous = 1
    for i, v in enumerate(order):
        prefixes = {tuple(x[j] for j in order[:i + 1]) for x in solutions}
        size = len(prefixes) // previous
        previous = len(prefixes)
        assert spec.digit_sizes[i] == size
        assert (v in spec.free_vars) == (size > 1)
        assert (v in spec.forced_rules) == (size == 1)
        if size == 1:
            mod, coeffs, rhs_v = spec.forced_rules[v]
            assert mod == q
            assert set(coeffs) <= set(order[:i])
            for x in solutions:
                assert x[v] == (rhs_v - sum(c * x[j] for j, c in coeffs.items())) % q


def test_digit_boundaries():
    assert tw.successive_digits([]).code_size == 1
    assert tw.successive_digits([[]], [1], modulus=4).code_size == 0
    for kwargs in ({"modulus": 0}, {"modulus": 1}, {"modulus": 2.0},
                   {"rhs": []}, {"order": [1, 1]}):
        with pytest.raises(ValueError):
            tw.successive_digits([[1, 2]], **kwargs)
    with pytest.raises(ValueError, match="equal length"):
        tw.successive_digits([[1], [2, 3]])


@pytest.mark.parametrize("width", [8, 16, 64])
def test_unsigned_wraparound(width):
    q = 1 << width
    spec = tw.successive_digits([[1, -3]], [q + 7], modulus=q)
    assert spec.digit_sizes == (q, 1)
    _, coeffs, rhs = spec.forced_rules[1]
    assert (-3 * rhs - 7) % q == 0
    assert (-3 * coeffs[0] - 1) % q == 0

    def model():
        x = tw.bits.to_int(tw.bits.bits(width, prefix="x"))
        y = tw.bits.to_int(tw.bits.bits(width, prefix="y"), msb_first=False)
        tw.require(((x + 3 * y) & (q - 1)) == q - 7)
        return x, y

    plan = tw.plan(model, keep_output=False)
    assert len(plan.eliminated_abelian_vars) == width
    assert plan.max_possible_paths == q
    assert tw.prob(model, exact=True, max_frontier_states=1) == Fraction(1, q)
    for x, y in tw.sample(model, 5, seed=8):
        assert (x + 3 * y) % q == q - 7


def test_unit_pivot_before_nonunit_and_residual_check():
    def model():
        a = tw.choose(range(8), name="a")
        b = tw.choose(range(8), name="b")
        tw.require((a + 2 * b) % 8 == 3)
        tw.require((4 * b) % 8 == 4)
        return a, b

    assert tw.plan(model).eliminated_abelian_vars == (0,)
    expected = {((3 - 2 * b) % 8, b): Fraction(1, 4) for b in (1, 3, 5, 7)}
    assert tw.dist(model, exact=True) == expected
    assert set(tw.sample(model, 20, seed=42)) <= expected.keys()
    assert tw.prob(model, exact=True) == Fraction(1, 16)


@pytest.mark.parametrize("target", [-1, 1, 4, 5])
def test_impossible_modular_equalities(target):
    def model():
        x = tw.choose(range(4))
        tw.require((2 * x) % 4 == target)
        return x

    assert tw.prob(model, exact=True) == tw.count(model) == 0
    assert tw.dist(model) == {}


def test_missing_packed_digit_keeps_the_carry_check():
    def model():
        a, b, c = tw.bits.bits(3)
        tw.require((a + b + 4 * c) % 8 == 2)
        return a, b, c

    plan = tw.plan(model)
    assert len(plan.eliminated_abelian_vars) == 2
    assert any(step.kind == "REQUIRE" for step in plan.steps)
    assert tw.prob(model, exact=True) == Fraction(1, 8)
    assert tw.dist(model) == {(1, 1, 0): 1}


def test_weighted_word_xor_and_guarded_factor():
    def model():
        x = tw.choose(range(4), weights=[1, 2, 3, 4])
        y = tw.choose((3, 1, 0, 2), weights=[2, 0, 1, 5])
        tw.require((x ^ y) == 3)
        with tw.when(y == 2):
            tw.weight(Fraction(1, 2))
        return x, y

    assert len(tw.plan(model).eliminated_abelian_vars) == 1
    assert tw.count(model) == 11
    assert tw.prob(model, exact=True) == Fraction(11, 80)
    assert tw.joint(model, exact=True) == {
        (0, 3): Fraction(2, 11), (1, 2): Fraction(5, 11), (3, 0): Fraction(4, 11),
    }


def test_zero_weight_forced_choice_pruned_before_consumer():
    def model():
        x = tw.choose((0, 1), weights=(0, 1))
        tw.require(x == 0)
        return tw.table(lambda v: 1 // v, x)

    assert tw.dist(model) == {}
    assert tw.prob(model, exact=True) == 0
    assert tw.solve(model) is None


def test_guard_fixed_point_and_prior():
    def model():
        a, b, c, d = tw.bits.bits(4)
        with tw.when(c), tw.when(a != b):
            tw.require(tw.bits.to_int([a, d]) == 2)
        with tw.when(a ^ b):
            tw.require(c == 1)
        tw.require(a != b)
        with tw.when(~c):
            tw.require(False)
        return a, b, c, d

    plan = tw.plan(model, keep_output=False)
    assert plan.eliminated_uniform_domain_sizes == (2,) * 4
    assert not plan.steps
    assert "Eliminated 4" in tw.explain(model, query="prob")
    assert tw.prob(model, exact=True) == Fraction(1, 16)
    assert tw.dist(model) == {(1, 0, 1, 0): 1}


def test_unresolved_guard_and_duplicate_paths():
    def model():
        gate = tw.choose((0, 0, 1))
        a, b = tw.bits.bits(2)
        with tw.when(gate):
            tw.require(a == b)
        return gate

    assert not tw.plan(model).eliminated_abelian_vars
    assert tw.prob(model, exact=True) == Fraction(10, 12)
    assert tw.dist(model, exact=True) == {0: Fraction(4, 5), 1: Fraction(1, 5)}


def test_packed_equality_with_both_bit_orders_and_reused_bits():
    def model():
        a, b, c, d = tw.bits.bits(4)
        tw.require(tw.bits.to_int([a, b ^ a]) == tw.bits.to_int([c, d], msb_first=False))
        return a, b, c, d

    assert len(tw.plan(model).eliminated_abelian_vars) == 2
    assert tw.prob(model, exact=True, max_frontier_states=1) == Fraction(1, 4)
    assert set(tw.dist(model)) == {(a, b, a ^ b, a) for a, b in product(range(2), repeat=2)}
