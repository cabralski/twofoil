"""Public API checks for inference, search and plan explanations."""

from fractions import Fraction

import pytest

import twofoil as tw


def two_dice():
    x = tw.choose(range(1, 7), name="red")
    y = tw.choose(range(1, 7), name="blue")
    tw.require(x + y == 7)
    return x


def impossible():
    x = tw.choose(range(2))
    tw.require(x > 1)
    return x


def test_statistics_and_quantile_endpoints():
    assert tw.expect(two_dice) == Fraction(7, 2)
    assert tw.variance(two_dice) == Fraction(35, 12)
    assert tw.entropy(two_dice) == pytest.approx(2.584962500721156)
    assert list(tw.cdf(two_dice, exact=True).items()) == [(i, Fraction(i, 6)) for i in range(1, 7)]
    assert tw.cdf(two_dice)[3] == 0.5
    assert tw.quantile(two_dice, 0) == 1
    assert tw.quantile(two_dice, Fraction(1, 2)) == 3
    assert tw.quantile(two_dice, Fraction(1, 2) + Fraction(1, 10**50)) == 4
    assert tw.quantile(two_dice, 1) == 6


def test_named_projections_and_conditioning():
    prog = tw.trace(two_dice)
    assert tw.joint(prog, ["blue", "red"], exact=True) == {
        (7 - i, i): Fraction(1, 6) for i in range(1, 7)
    }
    assert tw.joint(prog, "blue") == {(i,): 1 / 6 for i in range(1, 7)}
    assert tw.joint(prog, []) == {(): 1.0}
    assert tw.marginals(prog) == {"red": tw.dist(prog), "blue": tw.dist(prog)}
    assert len(list(tw.solutions(prog))) == 6
    assert sum(tw.solve(prog).values()) == 7


def test_asymmetric_joint_and_unnamed_variables():
    def model():
        tw.choose(["a", "b"], name="letter")
        tw.flip(0.7)

    assert tw.joint(model, ["choice_1", "letter"], exact=True)[1, "a"] == Fraction(7, 20)
    assert tw.marginals(model, exact=True)["choice_1"][1] == Fraction(7, 10)
    assert set(tw.solve(model)) == {"letter", "choice_1"}


def test_many_marginals_without_building_joint():
    def model():
        return [tw.flip() for _ in range(128)]

    assert tw.marginals(model) == {f"choice_{i}": {0: 0.5, 1: 0.5} for i in range(128)}
    assert len(list(tw.solutions(model, limit=2))) == 2


def test_lazy_enumeration_does_not_visit_later_values():
    def model():
        x = tw.choose(range(100), name="x")
        tw.require(tw.table(lambda i: 1 // (2 - i), x) >= 0)

    assert list(tw.solutions(model, limit=2)) == [{"x": 0}, {"x": 1}]
    assert list(tw.solutions(model, limit=0)) == []


def test_search_reuses_unsatisfiable_suffixes():
    calls = []

    def reject(x):
        calls.append(x)
        return False

    def model():
        for _ in range(12):
            tw.choose(range(2))
        tw.require(tw.table(reject, tw.choose(range(2))))

    assert tw.solve(model) is None
    assert sorted(calls) == [0, 1]


def test_duplicate_outcomes_and_zero_mass():
    def model():
        x = tw.choose([1, 1, 2, 3, 4], weights=[2, 1, 0, 1, 1])
        tw.weight(x != 4)
        return x

    assert list(tw.solutions(model)) == [{"choice_0": 1}, {"choice_0": 3}]
    assert tw.marginals(model)["choice_0"] == {1: 0.75, 3: 0.25}
    assert tw.maximize(model).value == 3
    assert tw.minimize(model).value == 1


def test_optimize_every_variable_without_rescaling_score():
    def model():
        x = tw.choose(range(3), weights=(10, 1, 2), name="x")
        y = tw.decide(range(4), mode="min", name="y")
        tw.require(x + y <= 3)
        tw.weight(2)
        return 2 * x + y - 1

    assert tw.maximize(model) == tw.Optimum(Fraction(4), {"x": 2, "y": 1})
    assert tw.minimize(model) == tw.Optimum(Fraction(-1), {"x": 0, "y": 0})
    assert len(list(tw.solutions(model))) == 9
    assert tw.best(model).value == Fraction(-6, 13)
    for query in (tw.dist, tw.joint, tw.marginals):
        with pytest.raises(TypeError, match="decide"):
            query(model)


def test_constant_program():
    def model():
        return 42

    assert tw.solve(model) == {}
    assert tw.marginals(model) == {}
    assert tw.joint(model) == {(): 1}
    assert tw.maximize(model) == tw.Optimum(Fraction(42), {})
    assert tw.entropy(model) == tw.variance(model) == 0
    assert tw.quantile(model, 0) == 42


def test_impossible():
    assert tw.solve(impossible) is None
    assert not list(tw.solutions(impossible))
    for query in (tw.dist, tw.joint, tw.marginals, tw.cdf):
        assert query(impossible) == {}
    for query in (tw.expect, tw.variance, tw.entropy, tw.minimize, tw.maximize, tw.sample):
        with pytest.raises(ValueError):
            query(impossible)
    with pytest.raises(ValueError):
        tw.quantile(impossible, 0.5)


@pytest.mark.parametrize("query", [tw.solve, tw.joint, tw.marginals, tw.minimize, tw.maximize])
def test_ambiguous_names(query):
    with pytest.raises(ValueError, match="Duplicate"):
        query(lambda: tw.flip(name="x") + tw.flip(name="x"))


@pytest.mark.parametrize("names", [["missing"], ["blue", "blue"]])
def test_invalid_projection(names):
    with pytest.raises(ValueError, match="names"):
        tw.joint(two_dice, names)


@pytest.mark.parametrize("bad", [-1, 0.5, True])
def test_invalid_size(bad):
    with pytest.raises(ValueError):
        list(tw.solutions(two_dice, limit=bad))
    with pytest.raises(ValueError):
        tw.sample(two_dice, bad)


def test_explain_dist_and_count():
    def dice():
        return sum(tw.choose(range(1, 7)) for _ in range(100))

    report = tw.explain(dice)
    assert "NTT convolution" in report
    assert "100 choices" in report and "501 values" in report
    assert "10^77" in report
    assert "Frontier DP with exact integer arithmetic" in tw.explain(dice, query="count")
    assert "direct rational" in tw.explain(lambda: tw.weight(10**30))
    assert "WHT" in tw.explain(_xor_fold)


def _xor_fold():
    value = 0
    for _ in range(8):
        value ^= tw.choose(range(4))
    return value


def test_explain_reports_plans_without_evaluating_tables():
    def model():
        x = tw.choose(range(2), name="x")
        y = tw.choose(range(2), name="y")
        tw.require(x ^ y)
        return tw.table(lambda _: 1 / 0, x)

    report = tw.explain(tw.trace(model))
    assert "Eliminated 1" in report and "leaving 2 paths" in report
    assert "First peak" in report
    assert "Expectimax" in tw.explain(lambda: tw.decide(range(3)))
    with pytest.raises(ValueError, match="Unknown query"):
        tw.explain(model, query="unknown")
    with pytest.raises(ValueError, match="output"):
        tw.explain(lambda: None, query="dist")
    for query in ("sample", "marginals", "solve", "minimize", "maximize"):
        assert query in tw.explain(model, query=query)
