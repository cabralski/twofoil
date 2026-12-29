"""Branching, conditional chance mass and witness reconstruction."""

from fractions import Fraction

import pytest

import twofoil as tw


def test_branching_tree_and_inactive_subtrees():
    def model():
        def visit(active, depth):
            mask = tw.choose(range(4))
            tw.require((mask != 0) == active)
            if depth:
                visit((mask & 1) != 0, depth - 1)
                visit((mask & 2) != 0, depth - 1)
        visit(True, 6)

    # Every nonempty subset of 128 exits determines exactly one routing tree.
    assert "Tree contraction" in tw.explain(model)
    assert tw.count(model) == 2**128 - 1


def test_forest_fallbacks():
    def triangle():
        x, y, z = (tw.choose(range(3)) for _ in range(3))
        tw.require(x != y)
        tw.require(y != z)
        tw.require(z != x)

    def partial():
        x = tw.choose(range(3))
        tw.require(x != 0)
        y = tw.choose(range(3))
        tw.require(tw.table(lambda a, b: b // a, x, y) == 1)

    for model, expected in ((triangle, 6), (partial, 2)):
        assert "Frontier DP" in tw.explain(model)
        assert tw.count(model) == expected


@pytest.mark.parametrize("mode", ["max", "min"])
def test_conditional_chance_mass_and_witness(mode):
    def model():
        bank = 1
        for i in range(4):
            fee = tw.decide((1, 0), mode=mode, name=f"fee{i}")
            roll = tw.choose((0, 1, 1, 3), weights=(0, 1, 2, 2))
            tw.require(roll <= bank + fee)
            bank = bank + roll - fee
        return bank

    def play(i, bank):
        if i == 4:
            return tw.BestResult(Fraction(bank), {}, bank)
        options = []
        for fee in (1, 0):
            outcomes = [play(i + 1, bank + r - fee)
                        for r in (1, 1, 1, 3, 3) if r <= bank + fee]
            value = sum(o.value for o in outcomes) / len(outcomes)
            first = outcomes[0]
            options.append(tw.BestResult(value, {f"fee{i}": fee, **first.decisions}, first.output))
        return (max if mode == "max" else min)(options, key=lambda o: o.value)

    assert "reusable integer transitions" in tw.explain(model)
    assert tw.best(model) == play(0, 1)


def test_observed_chance_then_decision():
    def model():
        score = 0
        for i in range(8):
            price = tw.choose((1, 4))
            buy = tw.decide((0, 1), name=f"buy{i}")
            payoff = tw.choose((0, 3), weights=(1, 2))
            score = score + buy * (payoff - price)
        return score

    # On the example trajectory every price is 1 and every payoff is 0.
    assert tw.best(model) == tw.BestResult(Fraction(4), {f"buy{i}": 1 for i in range(8)}, -8)


def test_impossible_and_signed_payoffs():
    def impossible():
        x = tw.choose((0, 1))
        y = tw.choose((0, 1))
        tw.require(x < y)
        tw.require(y < x)

    assert tw.count(impossible) == 0
    with pytest.raises(ValueError, match="No feasible"):
        tw.best(impossible)

    def weighted():
        turn = tw.decide((0, 1), name="turn")
        tw.weight(-turn)
        return tw.flip(Fraction(1, 3))

    assert tw.best(weighted) == tw.BestResult(Fraction(0), {"turn": 0}, 0)
    assert tw.best(lambda: 7).value == 7
    assert tw.best(lambda: None) == tw.BestResult(Fraction(0), {}, None)
