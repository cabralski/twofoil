"""Tests for Section 4.1: Distribution, dict outputs, @tw.model, symbolic algebra, ergonomic ops, and @tw.lift."""

from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction
from itertools import product

import pytest

import twofoil as tw
from twofoil.compiler import compile_program


# ---------------------------------------------------------------------------
# 1. Distribution & FrozenDict & Structured dict outputs
# ---------------------------------------------------------------------------


def test_distribution_mapping_compatibility_and_summaries():
    def two_d6():
        return tw.die(6) + tw.die(6)

    d = tw.dist(two_d6, exact=True)
    assert isinstance(d, tw.Distribution)
    assert isinstance(d, Mapping)
    assert d.is_exact is True
    assert len(d) == 11
    assert d[7] == Fraction(1, 6)
    assert 7 in d and 13 not in d
    assert d.get(13, Fraction(0)) == Fraction(0)
    assert dict(d) == {k: d[k] for k in range(2, 13)}
    assert d == {k: d[k] for k in range(2, 13)}

    assert d.support() == tuple(range(2, 13))
    assert d.mean() == Fraction(7, 1)
    assert d.variance() == Fraction(35, 6)
    assert d.std() == pytest.approx(math.sqrt(35 / 6))
    assert d.median() == 7
    assert d.mode() == 7
    assert d.quantile(0) == 2
    assert d.quantile(Fraction(1, 2)) == 7
    assert d.quantile(1) == 12
    assert d.entropy() == pytest.approx(tw.entropy(two_d6))

    # Tail & event queries
    assert d.at_least(10) == Fraction(6, 36)
    assert d.at_most(4) == Fraction(6, 36)
    assert d.between(6, 8) == Fraction(16, 36)
    assert d.between(6, 8, inclusive=False) == Fraction(6, 36)
    assert d.cdf(7) == Fraction(21, 36)
    assert d.cdf()[7] == Fraction(21, 36)
    assert d.cdf()[12] == Fraction(1, 1)
    assert d.chance(lambda x: x % 2 == 0) == Fraction(1, 2)
    assert d.expect(lambda x: x * x) == Fraction(35, 6) + Fraction(49, 1)
    assert d.expect() == Fraction(7, 1)

    top3 = d.top(3)
    assert top3 == [(7, Fraction(6, 36)), (6, Fraction(5, 36)), (8, Fraction(5, 36))]
    assert d.top(0) == []

    # Transforms: map & given
    parity = d.map(lambda x: "even" if x % 2 == 0 else "odd")
    assert isinstance(parity, tw.Distribution)
    assert parity.is_exact is True
    assert parity == {"even": Fraction(1, 2), "odd": Fraction(1, 2)}

    high = d.given(lambda x: x >= 10)
    assert isinstance(high, tw.Distribution)
    assert high.is_exact is True
    assert high == {10: Fraction(3, 6), 11: Fraction(2, 6), 12: Fraction(1, 6)}
    assert high.mean() == Fraction(64, 6)

    # Impossible conditioning returns empty Distribution
    empty = d.given(lambda x: x > 100)
    assert isinstance(empty, tw.Distribution)
    assert len(empty) == 0
    assert empty == {}
    assert empty.is_exact is True


def test_distribution_float_mode_and_empty_boundaries():
    d = tw.dist(lambda: tw.die(4))  # default functional exact=False -> float
    assert isinstance(d, tw.Distribution)
    assert d.is_exact is False
    assert isinstance(d[1], float)
    assert d.mean() == pytest.approx(2.5)
    assert d.variance() == pytest.approx(1.25)
    assert d.at_least(3) == pytest.approx(0.5)
    assert d.at_most(2) == pytest.approx(0.5)
    assert d.between(2, 3) == pytest.approx(0.5)
    assert d.cdf(2) == pytest.approx(0.5)
    assert d.cdf()[4] == pytest.approx(1.0)
    assert d.quantile(0.5) == 2
    assert d.quantile(1.0) == 4
    assert d.given(lambda x: x >= 3) == {3: 0.5, 4: 0.5}
    assert d.map(lambda x: x % 2) == {0: 0.5, 1: 0.5}

    empty = tw.Distribution({}, exact=True)
    assert empty.support() == ()
    assert empty.top(5) == []
    assert empty.at_least(0) == Fraction(0)
    assert empty.at_most(0) == Fraction(0)
    assert empty.between(0, 1) == Fraction(0)
    assert empty.cdf(0) == Fraction(0)
    assert empty.cdf() == {}
    assert empty.chance(lambda _: True) == Fraction(0)
    assert empty.map(lambda x: x) == {}
    assert empty.given(lambda _: True) == {}
    assert "empty" in str(empty)
    assert "empty" in empty._repr_html_()
    for method in ("mean", "variance", "std", "median", "mode", "entropy", "expect"):
        with pytest.raises(ValueError):
            getattr(empty, method)()
    with pytest.raises(ValueError):
        empty.quantile(0.5)
    with pytest.raises(ValueError):
        d.quantile(1.5)
    with pytest.raises(ValueError):
        d.top(-1)


def test_distribution_str_and_html_rendering():
    d = tw.dist(lambda: tw.die(6), exact=True)
    text = str(d)
    assert "1/6" in text
    assert "mean=7/2" in text
    assert "support=6" in text
    assert "█" in text

    html_out = d._repr_html_()
    assert "<svg" in html_out
    assert "1/6" in html_out
    assert "mean: 7/2" in html_out

    # Non-numeric & XSS-escaping & truncation
    d_str = tw.Distribution({"<b>ok</b>": Fraction(1, 3), "plain": Fraction(2, 3)})
    assert "support=2" in str(d_str)
    assert "mean=" not in str(d_str)
    html_str = d_str._repr_html_()
    assert "&lt;b&gt;ok&lt;/b&gt;" in html_str
    assert "<b>ok</b>" not in html_str

    d_big = tw.Distribution({i: Fraction(1, 40) for i in range(40)})
    assert "more outcomes" in str(d_big)
    assert "more outcomes" in d_big._repr_html_()


def test_structured_dict_outputs_across_queries_and_backends():
    def roll_summary():
        a = tw.die(3, name="a")
        b = tw.die(3, name="b")
        return {
            "sum": a + b,
            "pair": [a, b],
            "nested": {"hi": tw.maximum(a, b), "same": a == b},
        }

    d_auto = tw.dist(roll_summary, exact=True)
    assert isinstance(d_auto, tw.Distribution)
    assert len(d_auto) == 9
    assert sum(d_auto.values()) == Fraction(1)

    # Lookup via plain dict (auto-frozen) AND FrozenDict
    key_dict = {"sum": 4, "pair": [1, 3], "nested": {"hi": 3, "same": False}}
    assert key_dict in d_auto
    assert d_auto[key_dict] == Fraction(1, 9)
    assert d_auto.get({"sum": 99}, Fraction(0)) == Fraction(0)

    # Outcomes are Mapping / FrozenDict and work with Distribution methods
    for outcome, p in d_auto.items():
        assert isinstance(outcome, tw.FrozenDict)
        assert isinstance(outcome, Mapping)
        assert p == Fraction(1, 9)
        assert outcome["sum"] == outcome["pair"][0] + outcome["pair"][1]
        assert outcome["nested"]["hi"] == max(outcome["pair"])

    assert d_auto.chance(lambda r: r["nested"]["same"]) == Fraction(1, 3)
    assert d_auto.expect(lambda r: r["sum"]) == Fraction(4, 1)
    assert "support=9" in str(d_auto)
    assert "<svg" in d_auto._repr_html_()

    # sample() reconstructs real mutable dicts and lists
    samples = tw.sample(roll_summary, n=10, seed=7)
    assert len(samples) == 10
    for s in samples:
        assert type(s) is dict
        assert type(s["pair"]) is list
        assert type(s["nested"]) is dict
        assert s["sum"] == s["pair"][0] + s["pair"][1]
        assert s["nested"]["hi"] == max(s["pair"])
        assert s["nested"]["same"] == (s["pair"][0] == s["pair"][1])

    # Empty dict and constant dict
    assert tw.dist(lambda: {}, exact=True) == {tw.FrozenDict(): Fraction(1)}
    assert tw.sample(lambda: {}, n=2, seed=0) == [{}, {}]
    assert tw.dist(lambda: {"k": 42}, exact=True)[{"k": 42}] == Fraction(1)
    assert tw.sample(lambda: {"k": 42}, n=1, seed=0) == [{"k": 42}]

    # Symbolic dict key rejected cleanly
    with pytest.raises(TypeError, match="keys"):
        tw.trace(lambda: {tw.flip(): 1})


def test_marginals_return_distributions():
    def model():
        x = tw.die(4, name="x")
        y = tw.die(4, name="y")
        tw.require(x + y == 5)
        return x

    m = tw.marginals(model, exact=True)
    assert isinstance(m["x"], tw.Distribution)
    assert m["x"].mean() == Fraction(5, 2)
    assert m["x"].at_least(3) == Fraction(1, 2)
    assert m["x"] == {1: Fraction(1, 4), 2: Fraction(1, 4), 3: Fraction(1, 4), 4: Fraction(1, 4)}


# ---------------------------------------------------------------------------
# 2. @tw.model — Composable, lazily-compiled, exact-by-default models
# ---------------------------------------------------------------------------


def test_model_decorator_lazy_tracing_and_plan_caching(monkeypatch):
    trace_calls = 0

    @tw.model
    def constrained_dice(n: int, min_sum: int):
        nonlocal trace_calls
        trace_calls += 1
        xs = tw.iid(n, lambda: tw.die(6), name="d")
        total = sum(xs)
        tw.require(total >= min_sum)
        return total

    # Instantiation is completely lazy (does not trace yet)
    m = constrained_dice(4, 15)
    assert isinstance(m, tw.Model)
    assert trace_calls == 0

    # Spy on compile_program to verify plan caching across repeated queries
    compile_calls = 0
    orig_compile = compile_program

    def counting_compile(*args, **kwargs):
        nonlocal compile_calls
        compile_calls += 1
        return orig_compile(*args, **kwargs)

    import twofoil.queries as q_mod

    monkeypatch.setattr(q_mod, "compile_program", counting_compile)

    p1 = m.plan(keep_output=True)
    assert trace_calls == 1
    assert compile_calls == 1

    # Reusing the same plan across dist, mean, variance, entropy, plan, explain
    d = m.dist()
    assert isinstance(d, tw.Distribution)
    assert d.is_exact is True
    assert m.mean() == d.mean()
    assert m.variance() == d.variance()
    assert m.std() == pytest.approx(d.std())
    assert m.median() == d.median()
    assert m.quantile(Fraction(3, 4)) == d.quantile(Fraction(3, 4))
    assert m.cdf()[24] == Fraction(1)
    assert m.entropy() == pytest.approx(d.entropy())
    assert m.plan(keep_output=True) is p1
    assert "Twofoil" in m.explain(query="dist")
    assert trace_calls == 1
    assert compile_calls == 1

    # Non-output queries share their own keep_output=False cached plan
    c_before = compile_calls
    pr = m.prob()
    assert isinstance(pr, Fraction)
    assert m.mass() == m.count()
    assert m.prob(exact=False) == pytest.approx(float(pr))
    assert compile_calls <= c_before + 1  # cached between prob & mass/count
    assert trace_calls == 1

    # Functional API accepts Model directly too
    assert tw.dist(m, exact=True) == d
    assert tw.prob(m, exact=True) == pr
    assert tw.count(m) == m.mass()


def test_model_composition_inlining_and_variable_identity():
    @tw.model
    def dice(n: int, sides: int = 6):
        return sum(tw.die(sides) for _ in range(n))

    @tw.model
    def attack(ac: int):
        hit = dice(1, 20) >= ac
        dmg = dice(2, 6)
        return tw.where(hit, dmg, 0)

    # Inside trace, dice() inlined directly; outside trace, attack(11) returns Model
    m = attack(11)
    assert isinstance(m, tw.Model)
    d = m.dist()
    # P(hit) = 10/20 = 1/2, E[dmg | hit] = 7 -> E[total] = 7/2
    assert d[0] == Fraction(1, 2)
    assert m.mean() == Fraction(7, 2)
    assert m.chance(lambda x: x >= 10) == Fraction(1, 2) * Fraction(6, 36)

    # Reusing a variable vs calling a model twice
    @tw.model
    def one_die():
        return tw.die(6)

    @tw.model
    def dependent_double():
        x = one_die()
        return x + x

    @tw.model
    def independent_double():
        return one_die() + one_die()

    assert dependent_double().dist() == {2 * k: Fraction(1, 6) for k in range(1, 7)}
    assert independent_double().dist()[7] == Fraction(1, 6)

    # Composing an instantiated / conditioned Model inside another @tw.model
    high_die = one_die().given(lambda x: x >= 4)

    @tw.model
    def sum_two_high():
        return high_die() + high_die()

    assert sum_two_high().dist() == {
        8: Fraction(1, 9),
        9: Fraction(2, 9),
        10: Fraction(3, 9),
        11: Fraction(2, 9),
        12: Fraction(1, 9),
    }

    # Composing a Model constructed from TracedProgram
    traced_d3 = tw.Model(tw.trace(lambda: tw.die(3)))

    @tw.model
    def two_traced():
        return traced_d3() + traced_d3()

    assert two_traced().dist() == {
        2: Fraction(1, 9),
        3: Fraction(2, 9),
        4: Fraction(3, 9),
        5: Fraction(2, 9),
        6: Fraction(1, 9),
    }

    # Calling an instantiated Model outside a trace gives a clear error
    with pytest.raises(TypeError, match="already instantiated"):
        m()


def test_model_count_vs_mass_exactness_separation():
    # Weighted Bernoulli: 2 satisfying assignments, total mass = 1
    @tw.model
    def biased():
        return tw.flip(1, 3, name="b")

    m = biased()
    assert m.count() == 2
    assert m.mass() == 1
    assert m.prob() == Fraction(1, 1)
    assert m.dist() == {0: Fraction(2, 3), 1: Fraction(1, 3)}
    assert m.dist(exact=False) == {0: pytest.approx(2 / 3), 1: pytest.approx(1 / 3)}

    # Zero-weight branch excluded from unweighted count()
    @tw.model
    def with_zero_weight():
        x = tw.choose([1, 1, 2, 3, 4], weights=[2, 1, 0, 5, 7], name="x")
        tw.weight(x != 4)
        return x

    mz = with_zero_weight()
    assert mz.count() == 3  # two '1' branches + one '3' branch; '2' (w=0) and '4' (weight=0) excluded
    assert mz.mass() == 8  # 2 + 1 + 5
    assert tw.mass(mz) == 8
    assert mz.dist() == {1: Fraction(3, 8), 3: Fraction(5, 8)}

    # Polynomial weights: count() still gives exact integer path count
    @tw.model
    def poly_weighted():
        u = tw.symbol("u")
        x = tw.choose((0, 1, 2))
        with tw.when(x > 0):
            tw.weight(u)
        return x

    mp = poly_weighted()
    assert mp.count() == 3
    assert mp.gf().coeff(u=1) == 2
    assert mp.gf().coeff() == 1

    # Method decorator on a class
    class Game:
        def __init__(self, sides: int):
            self.sides = sides

        @tw.model
        def roll(self, bonus: int = 0):
            return tw.die(self.sides) + bonus

    g = Game(4)
    assert g.roll(1).mean() == Fraction(7, 2)


# ---------------------------------------------------------------------------
# 3. Symbolic query algebra: .given(), .select(), .chance(), .expect()
# ---------------------------------------------------------------------------


def test_symbolic_algebra_never_materializes_huge_joint():
    @tw.model
    def rolls(n: int):
        return tw.iid(n, lambda: tw.die(6))

    # 25 dice = 6^25 (~2.8e19) joint outcomes — impossible to materialize!
    m = rolls(25)

    # .select(sum) eliminates the 25-element tuple and runs via NTT/small frontier
    sum_dist = m.select(sum).dist(max_frontier_states=5000)
    assert sum_dist.mean() == Fraction(25 * 7, 2)
    assert sum_dist[25] == Fraction(1, 6**25)

    # .chance(pred) runs keep_output=False without ever materializing 6^25 outcomes
    p_ge_100 = m.chance(lambda xs: sum(xs) >= 100, max_frontier_states=5000)
    assert isinstance(p_ge_100, Fraction)
    assert p_ge_100 == sum_dist.at_least(100)

    # Chained .given().chance() computes exact conditional probability P(S >= 110 | S >= 100)
    cond = m.given(lambda xs: sum(xs) >= 100)
    p_110_given_100 = cond.chance(lambda xs: sum(xs) >= 110, max_frontier_states=5000)
    assert p_110_given_100 == sum_dist.at_least(110) / sum_dist.at_least(100)

    # .given().expect(fn) computes exact conditional expectation without materializing joint
    e_sum_given_100 = cond.expect(sum, max_frontier_states=5000)
    assert e_sum_given_100 == sum_dist.given(lambda s: s >= 100).mean()

    # Functional tw.chance() and tw.expect(prog, fn)
    assert tw.chance(m, lambda xs: sum(xs) >= 100, exact=True, max_frontier_states=5000) == p_ge_100
    assert tw.chance(m, lambda xs: sum(xs) >= 100, max_frontier_states=5000) == pytest.approx(float(p_ge_100))
    assert tw.expect(m, sum, max_frontier_states=5000) == Fraction(25 * 7, 2)


def test_symbolic_algebra_distinction_between_prob_and_chance_and_dict_select():
    @tw.model
    def two_dice_record():
        a = tw.die(6, name="a")
        b = tw.die(6, name="b")
        tw.require(a + b >= 8)
        return {"a": a, "b": b, "sum": a + b}

    m = two_dice_record()
    # prob() = P(a + b >= 8) = 15/36 = 5/12
    assert m.prob() == Fraction(15, 36)
    # chance() = P(a == b | a + b >= 8) = 3/15 = 1/5  (pairs (4,4), (5,5), (6,6))
    assert m.chance(lambda r: r["a"] == r["b"]) == Fraction(3, 15)
    # select() by string key on dict output: (5*8 + 4*9 + 3*10 + 2*11 + 1*12)/15 = 140/15 = 28/3
    assert m.select("sum").mean() == Fraction(28, 3)
    # select() with boolean output and chance() with pred=None
    assert m.select(lambda r: r["a"] == r["b"]).chance() == Fraction(3, 15)

    # Predicate introducing a fresh random variable inside chance()!
    @tw.model
    def single_d6():
        return tw.die(6)

    # P(X > fresh_d6) = 15/36 = 5/12
    assert single_d6().chance(lambda x: x > tw.die(6)) == Fraction(15, 36)

    # Error handling on impossible or None-output models
    @tw.model
    def unsat():
        x = tw.die(6)
        tw.require(x > 10)
        return x

    with pytest.raises(ValueError, match="zero valid paths"):
        unsat().chance(lambda x: x == 1)

    with pytest.raises(ValueError, match="return a value"):
        tw.chance(lambda: tw.require(tw.flip() == 1), lambda x: x == 1)

    with pytest.raises(ValueError, match="not None"):
        single_d6().given(lambda x: None).trace()


def test_chance_rejects_negative_weights():
    def bad():
        x = tw.choose((0, 1))
        tw.weight(x - 1)
        return x

    with pytest.raises(ValueError, match="nonnegative"):
        tw.chance(bad, lambda x: x == 1)


# ---------------------------------------------------------------------------
# 4. Ergonomic modeling primitives, symbolic ops, and @tw.lift
# ---------------------------------------------------------------------------


def test_random_variable_helpers():
    @tw.model
    def helpers_model():
        f = tw.flip(1, 3, name="f")
        d = tw.die(6, name="d")
        r = tw.randint(-2, 2, name="r")
        c = tw.categorical({"lo": 1, "mid": 0.5, "hi": Fraction(3, 2)}, name="c")
        xs = tw.iid(3, lambda: tw.die(4), name="x")
        return {"f": f, "d": d, "r": r, "c": c, "sum_x": sum(xs)}

    m = helpers_model()
    margs = m.marginals()
    assert margs["f"] == {0: Fraction(2, 3), 1: Fraction(1, 3)}
    assert margs["d"] == {k: Fraction(1, 6) for k in range(1, 7)}
    assert margs["r"] == {k: Fraction(1, 5) for k in range(-2, 3)}
    assert margs["c"] == {"lo": Fraction(1, 3), "mid": Fraction(1, 6), "hi": Fraction(1, 2)}
    assert set(margs) >= {"x_0", "x_1", "x_2"}
    assert m.select("sum_x").mean() == Fraction(15, 2)

    # Validation edge cases
    with pytest.raises(ValueError, match="probability"):
        tw.trace(lambda: tw.flip(4, 3))
    with pytest.raises(ValueError, match="probability"):
        tw.trace(lambda: tw.flip(-1, 3))
    with pytest.raises(ValueError, match="denominator"):
        tw.trace(lambda: tw.flip(1, 0))
    with pytest.raises(TypeError):
        tw.trace(lambda: tw.flip(1.0, 2))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        tw.trace(lambda: tw.die(0))
    with pytest.raises(ValueError):
        tw.trace(lambda: tw.randint(5, 3))
    with pytest.raises(ValueError):
        tw.trace(lambda: tw.categorical({}))
    with pytest.raises(ValueError):
        tw.trace(lambda: tw.iid(-1, tw.die))
    assert tw.dist(lambda: tw.iid(0, tw.die), exact=True) == {(): Fraction(1)}


def test_symbolic_ops_and_expr_methods_exact_against_exhaustive():
    # Concrete evaluation works identically outside a trace
    assert tw.abs(-5) == 5
    assert tw.minimum(3, 1, 2) == 1
    assert tw.minimum([3, 1, 2]) == 1
    assert tw.maximum(3, 1, 2) == 3
    assert tw.maximum([3, 1, 2]) == 3
    assert tw.clip(10, 0, 5) == 5
    assert tw.clip(-2, 0, 5) == 0
    assert tw.all([1, 2, 3]) is True
    assert tw.all(1, 0, 3) is False
    assert tw.all([]) is True
    assert tw.any([0, 0, 2]) is True
    assert tw.any([]) is False
    assert tw.isin(2, [1, 2, 3]) is True
    assert tw.isin(4, [1, 2, 3]) is False
    assert tw.between(3, 1, 5) is True
    assert tw.between(1, 1, 5, inclusive=False) is False
    assert tw.implies(True, False) is False
    assert tw.implies(False, False) is True
    assert tw.case((False, 1), (True, 2), default=3) == 2
    assert tw.switch("b", {"a": 1, "b": 2}, default=0) == 2

    # Symbolic evaluation checked exhaustively against Python reference
    def sym_model():
        x = tw.randint(-2, 2, name="x")
        y = tw.randint(-2, 2, name="y")
        z = tw.choose((1, 2, 3), name="z")
        v_abs = abs(x - y)
        v_min = tw.minimum(x, y, 0)
        v_max = x.maximum(y, 1)
        v_clip = (x + y).clip(-1, 2)
        v_all = tw.all(x >= -1, y <= 1, z != 2)
        v_any = tw.any([x == 2, y == 2])
        v_in = x.isin((-2, 0, 2))
        v_btw = y.between(-1, 1)
        v_btw_strict = y.between(-1, 1, inclusive=False)
        v_imp = (x > 0).implies(y >= 0)
        v_case = tw.case(
            (x + y >= 2, 10),
            (x + y <= -2, -10),
            default=0,
        )
        # Exhaustive switch on choose domain without default
        v_sw_ex = z.switch({1: 100, 2: 200, 3: 300})
        # Non-exhaustive switch with default
        v_sw_def = tw.switch(x + y, {0: 7, 1: 8}, default=-1)
        return (
            v_abs, v_min, v_max, v_clip, v_all, v_any,
            v_in, v_btw, v_btw_strict, v_imp, v_case, v_sw_ex, v_sw_def,
        )

    expected: dict[tuple, Fraction] = {}
    dom_xy = range(-2, 3)
    dom_z = (1, 2, 3)
    total_n = len(dom_xy) * len(dom_xy) * len(dom_z)
    for x, y, z in product(dom_xy, dom_xy, dom_z):
        key = (
            abs(x - y),
            min(x, y, 0),
            max(x, y, 1),
            min(max(x + y, -1), 2),
            (x >= -1) and (y <= 1) and (z != 2),
            (x == 2) or (y == 2),
            x in (-2, 0, 2),
            -1 <= y <= 1,
            -1 < y < 1,
            (not (x > 0)) or (y >= 0),
            10 if (x + y >= 2) else (-10 if (x + y <= -2) else 0),
            {1: 100, 2: 200, 3: 300}[z],
            {0: 7, 1: 8}.get(x + y, -1),
        )
        expected[key] = expected.get(key, Fraction(0)) + Fraction(1, total_n)

    d = tw.dist(sym_model, exact=True)
    assert d == expected

    # Missing default on case() and non-exhaustive switch() raises ValueError
    with pytest.raises(ValueError, match="default"):
        tw.trace(lambda: tw.case((tw.flip() == 1, 10)))
    with pytest.raises(ValueError, match="default"):
        tw.trace(lambda: tw.switch(tw.die(6), {1: 10, 2: 20}))
    with pytest.raises(ValueError, match="lo <= hi"):
        tw.clip(5, 10, 2)


def test_lift_decorator_concrete_symbolic_kwargs_and_domain_hints():
    @tw.lift
    def popcount(x: int) -> int:
        return bin(x).count("1")

    @tw.lift(domain_size=4, name="mod4_add")
    def mod4_add(a: int, b: int, *, offset: int = 0) -> int:
        return (a + b + offset) % 4

    @tw.lift(domain_bits=3)
    def score_record(rec: dict[str, int]) -> int:
        return rec["a"] * 2 + rec["b"]

    # Concrete calls outside a trace work directly
    assert popcount(7) == 3
    assert mod4_add(3, 2, offset=1) == 2
    assert score_record({"a": 2, "b": 1}) == 5

    # Concrete calls inside a trace do NOT emit CALL nodes
    def concrete_only():
        val = popcount(7)  # concrete -> 3
        return tw.flip() + val

    traced_conc = tw.trace(concrete_only)
    assert not any(n.op == "CALL" for n in traced_conc.nodes)
    assert tw.dist(concrete_only, exact=True) == {3: Fraction(1, 2), 4: Fraction(1, 2)}

    # Symbolic calls emit CALL nodes with domain_bits preserved
    def sym_lifted():
        x = tw.randint(0, 7, name="x")
        y = tw.randint(0, 3, name="y")
        p = popcount(x)
        m = mod4_add(x, y, offset=1)
        s = score_record({"a": y, "b": p})
        return (p, m, s)

    traced_sym = tw.trace(sym_lifted)
    call_nodes = [n for n in traced_sym.nodes if n.op == "CALL"]
    assert len(call_nodes) == 3
    by_name = {n.name: n for n in call_nodes}
    assert by_name["popcount"].domain_bits is None
    assert by_name["mod4_add"].domain_bits == pytest.approx(2.0)  # log2(4)
    assert by_name["score_record"].domain_bits == pytest.approx(3.0)

    expected: dict[tuple[int, int, int], Fraction] = {}
    for x in range(8):
        for y in range(4):
            p = bin(x).count("1")
            m = (x + y + 1) % 4
            s = y * 2 + p
            expected[(p, m, s)] = expected.get((p, m, s), Fraction(0)) + Fraction(1, 32)
    assert tw.dist(sym_lifted, exact=True) == expected

    # Validation at decoration time
    with pytest.raises(ValueError):
        tw.lift(domain_size=0)
    with pytest.raises(ValueError):
        tw.lift(domain_size=4, domain_bits=2)


def test_model_full_query_surface_and_deep_transform_chain():
    @tw.model
    def game_step():
        a = tw.die(4, name="a")
        b = tw.die(4, name="b")
        return {"a": a, "b": b, "diff": tw.abs(a - b)}

    # Deep chain: select -> given -> select -> compose inside another @tw.model
    chain = (
        game_step()
        .given(lambda r: r["a"] != r["b"])
        .select("diff")
        .given(lambda d: d >= 2)
        .select(lambda d: d * 10)
    )
    assert chain.count() == 6  # pairs with |a-b| >= 2: (1,3),(3,1),(2,4),(4,2),(1,4),(4,1)
    assert chain.dist() == {20: Fraction(4, 6), 30: Fraction(2, 6)}
    assert len(chain.sample(5, seed=1)) == 5
    assert chain.joint(("a", "b")).chance(lambda ab: abs(ab[0] - ab[1]) >= 2) == Fraction(1)

    # Compose chained model inside another @tw.model
    @tw.model
    def two_chained():
        return chain() + chain()

    assert two_chained().dist() == {
        40: Fraction(16, 36),
        50: Fraction(16, 36),
        60: Fraction(4, 36),
    }

    # Decisions & best() and leakage() on Model
    @tw.model
    def reroll_game():
        first = tw.die(6, name="first")
        reroll = tw.decide((0, 1), mode="max", name="reroll")
        second = tw.die(6, name="second")
        return tw.where(reroll == 1, second, first)

    assert reroll_game().best().value == Fraction(17, 4)

    @tw.model
    def parity_channel():
        s = tw.randint(0, 7, name="s")
        return (s, s & 1)

    assert parity_channel().leakage().shannon_leakage == pytest.approx(1.0)


def test_symbolic_ops_edge_cases():
    # case() with list-of-pairs, generator, and single pair
    def case_variants():
        x = tw.randint(0, 3, name="x")
        c_list = tw.case([(x == 0, 10), (x == 1, 20)], default=99)
        c_gen = tw.case(((x == i, i * 100) for i in range(3)), default=-1)
        c_single = tw.case((x == 3, 1), default=0)
        return (c_list, c_gen, c_single)

    assert tw.dist(case_variants, exact=True) == {
        (10, 0, 0): Fraction(1, 4),
        (20, 100, 0): Fraction(1, 4),
        (99, 200, 0): Fraction(1, 4),
        (99, -1, 1): Fraction(1, 4),
    }

    # isin with empty list and with symbolic values
    def isin_sym():
        x = tw.die(3)
        y = tw.die(3)
        return (tw.isin(x, []), x.isin([y, 3]))

    d = tw.dist(isin_sym, exact=True)
    # x == y (3 pairs) or x == 3 (3 pairs), overlap (3,3) -> 5/9 True, 4/9 False
    assert d == {(False, False): Fraction(4, 9), (False, True): Fraction(5, 9)}

    # Single non-bool Expr coerced to bool by tw.all / tw.any, and implies with concrete args
    def bool_coercion():
        x = tw.randint(0, 2)
        return (
            tw.all(x),
            tw.any(x),
            tw.implies(False, x),
            tw.implies(True, x),
            tw.implies(x, True),
            tw.implies(x, False),
        )

    assert tw.dist(bool_coercion, exact=True) == {
        (False, False, True, False, True, True): Fraction(1, 3),
        (True, True, True, True, True, False): Fraction(2, 3),
    }

    # Concrete switch missing key raises KeyError
    with pytest.raises(KeyError):
        tw.switch("missing", {"a": 1})


@pytest.mark.parametrize("seed", range(20))
def test_differential_model_algebra_vs_exhaustive(seed):
    import random

    rng = random.Random(seed)
    w_a = tuple(rng.randint(0, 3) for _ in range(3))
    if not any(w_a):
        w_a = (1, 1, 1)
    w_b = tuple(Fraction(rng.randint(1, 4), 2) for _ in range(3))
    thresh = rng.randint(1, 4)

    @tw.model
    def random_model():
        a = tw.choose((0, 1, 2), weights=w_a, name="a")
        b = tw.choose((0, 1, 2), weights=w_b, name="b")
        tw.require(tw.implies(a == 0, b <= 1))
        if seed % 2 == 0:
            tw.weight(a + 1)
        return {
            "sum": a + b,
            "abs_diff": abs(a - b),
            "clipped": tw.clip(a + b, 1, 3),
        }

    # Exhaustive ground truth
    prior_total = sum(w_a) * sum(w_b)
    valid_count = 0
    total_mass = Fraction(0)
    out_masses: dict[tw.FrozenDict, Fraction] = {}
    cond_mass = Fraction(0)
    for a, wa in enumerate(w_a):
        for b, wb in enumerate(w_b):
            if not ((a != 0) or (b <= 1)):
                continue
            w = Fraction(wa) * wb * (Fraction(a + 1) if seed % 2 == 0 else Fraction(1))
            if w == 0:
                continue
            valid_count += 1
            total_mass += w
            out = tw.FrozenDict({"sum": a + b, "abs_diff": abs(a - b), "clipped": min(max(a + b, 1), 3)})
            out_masses[out] = out_masses.get(out, Fraction(0)) + w
            if a + b >= thresh:
                cond_mass += w

    m = random_model()
    assert m.count() == valid_count
    assert m.mass() == total_mass
    assert m.prob() == total_mass / prior_total

    expected_dist = (
        tw.Distribution({k: v / total_mass for k, v in out_masses.items()}, exact=True)
        if total_mass > 0
        else tw.Distribution({}, exact=True)
    )
    assert m.dist() == expected_dist
    if total_mass > 0:
        assert m.chance(lambda r: r["sum"] >= thresh) == cond_mass / total_mass
        assert m.expect(lambda r: r["sum"] * 2 + r["clipped"]) == expected_dist.expect(
            lambda r: r["sum"] * 2 + r["clipped"]
        )
        assert m.given(lambda r: r["sum"] >= thresh).select("abs_diff").dist() == (
            expected_dist.given(lambda r: r["sum"] >= thresh).map(lambda r: r["abs_diff"])
        )

