"""Tests for Roadmap §1: Exact Probabilistic & Combinatorial Analysis.

Covers:
1. Query-independent additive statistics (`tw.mark()`) & single-pass moments / covariance.
2. Exact single-pass parameter sensitivity (`tw.sensitivity()`) & `what_if()`.
3. Structured `marginals()` over derived model outputs & convenience `value=` extraction.
4. Exact combinatorial `rank()` / `unrank()` / `nth()` & without-replacement sampling.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from fractions import Fraction
from itertools import product

import pytest

import twofoil as tw
from twofoil.semirings import Poly


# ===========================================================================
# 1. tw.mark() & single-pass moments / covariance / gf
# ===========================================================================


def test_mark_zero_overhead_in_count_and_exact_gf():
    def dna_with_marks():
        prev = -1
        for i in range(10):
            b = tw.choose([0, 1, 2, 3], name=f"b{i}")  # A=0, T=1, G=2, C=3
            if i > 0:
                tw.require(b != prev)
            tw.mark("gc", (b >= 2))
            with tw.when(b == 0):
                tw.mark("a_count")
            prev = b

    def dna_without_marks():
        prev = -1
        for i in range(10):
            b = tw.choose([0, 1, 2, 3], name=f"b{i}")
            if i > 0:
                tw.require(b != prev)
            prev = b

    # Zero overhead in count(): compiled plan and count are identical
    p_with = tw.plan(dna_with_marks, keep_output=False)
    p_without = tw.plan(dna_without_marks, keep_output=False)
    assert p_with.peak_live_vars == p_without.peak_live_vars
    assert len(p_with.steps) == len(p_without.steps)
    total = tw.count(dna_with_marks)
    assert total == 4 * (3**9)
    assert total == tw.count(dna_without_marks)

    # gf() lowers marks to PolySemiring automatically
    g_all = tw.gf(dna_with_marks)
    assert g_all.eval({"gc": 1, "a_count": 1}) == total
    g_gc = tw.gf(dna_with_marks, marks="gc")
    assert g_gc.variables == ("gc",)
    assert g_gc.eval({"gc": 1}) == total
    # Symmetry between AT (0,1) and GC (2,3) -> E[gc] = 5
    mean_gc = Fraction(sum(k * g_gc.coeff(gc=k) for k in range(11)), total)
    assert mean_gc == Fraction(5)
    assert tw.mean(dna_with_marks, mark="gc") == Fraction(5)
    assert tw.expect(dna_with_marks, "gc") == Fraction(5)

    # Higher moments via single-pass DualSemiring match GF exact distribution
    m = tw.moments(dna_with_marks, mark="gc", order=4)
    gc_dist = {k: Fraction(g_gc.coeff(gc=k), total) for k in range(11)}
    expected_raw = tuple(
        sum(p * (Fraction(k) ** r) for k, p in gc_dist.items()) for r in range(1, 5)
    )
    assert m.raw == expected_raw
    assert m.mean == expected_raw[0]
    assert m.variance == expected_raw[1] - expected_raw[0] ** 2
    assert tw.variance(dna_with_marks, mark="gc") == m.variance
    assert m.skewness == pytest.approx(0.0, abs=1e-12)

    # Covariance between gc and a_count matches full 2-variable GF
    cov_gf_xy = Fraction(
        sum(
            dict(mon).get("gc", 0) * dict(mon).get("a_count", 0) * c
            for mon, c in g_all.terms.items()
        ),
        total,
    )
    ex = tw.mean(dna_with_marks, mark="gc")
    ey = tw.mean(dna_with_marks, mark="a_count")
    assert tw.covariance(dna_with_marks, "gc", "a_count") == cov_gf_xy - ex * ey
    # Self-covariance equals variance
    assert tw.covariance(dna_with_marks, "gc", "gc") == m.variance


def test_single_pass_moments_huge_output_domain():
    """Single-pass moments must not materialize dist() even when output domain is huge."""
    n = 40
    cap = 500  # 500^40 paths, sum ranges from 0..19960

    @tw.model
    def huge_sum():
        xs = tw.iid(n, lambda: tw.randint(0, cap - 1))
        return sum(xs)

    m = huge_sum().moments(order=4)
    # Discrete Uniform(0, cap - 1): mean = (cap - 1)/2, var = (cap^2 - 1)/12
    expected_mean = Fraction(n * (cap - 1), 2)
    expected_var = Fraction(n * (cap * cap - 1), 12)
    assert m.mean == expected_mean
    assert m.variance == expected_var
    assert huge_sum().mean() == expected_mean
    assert huge_sum().variance() == expected_var
    assert m.skewness == pytest.approx(0.0, abs=1e-12)


def test_mark_model_composition_and_edge_cases():
    @tw.model
    def sub_step():
        x = tw.flip(Fraction(1, 3))
        tw.mark("cost", 2 * x - 1)  # negative values allowed for moments/covariance!
        tw.mark("hits", x)
        return x

    @tw.model
    def parent():
        a = sub_step()
        b = sub_step()
        tw.require(a + b >= 1)
        return {"a": a, "b": b, "sum": a + b}

    m = parent()
    # Conditioned on a+b >= 1: (0,1) p=2/9, (1,0) p=2/9, (1,1) p=1/9 -> total 5/9
    # hits: 1 with prob 4/5, 2 with prob 1/5 -> E[hits] = 6/5, Var[hits] = 4/25
    # cost = 2*hits - 2: 0 with prob 4/5, 2 with prob 1/5 -> E[cost] = 2/5, Var = 16/25
    assert m.mean(mark="hits") == Fraction(6, 5)
    assert m.variance(mark="hits") == Fraction(4, 25)
    assert m.mean(mark="cost") == Fraction(2, 5)
    assert m.variance(mark="cost") == Fraction(16, 25)
    assert m.covariance("hits", "cost") == Fraction(8, 25)
    # Also covariance over dict keys and callables
    assert m.covariance("a", "b") == Fraction(-4, 25)
    assert m.covariance(lambda o: o["a"], lambda o: o["sum"]) == Fraction(2, 25)
    # Negative mark value rejected in gf()
    with pytest.raises(ValueError, match="nonnegative integer"):
        m.gf(marks="cost")
    # Non-negative mark works in gf()
    g = m.gf(marks="hits", exact_rational=True)
    assert g.coeff(hits=1) == Fraction(4, 9)
    assert g.coeff(hits=2) == Fraction(1, 9)

    # 2-tuple covariance without explicit args
    def pair_prog():
        x = tw.die(6)
        y = tw.die(6)
        return (x + y, x - y)

    assert tw.covariance(pair_prog) == Fraction(0)

    # Negative explicit weights rejected in moments/covariance
    def neg_weight():
        x = tw.flip()
        tw.weight(-1)
        return x

    with pytest.raises(ValueError, match="nonnegative"):
        tw.moments(neg_weight)

    # Unknown mark / impossible constraints / non-scalar output errors
    with pytest.raises(ValueError, match="Unknown mark"):
        m.moments(mark="does_not_exist")
    with pytest.raises(TypeError, match="numeric scalar"):
        m.moments()

    def unsat():
        x = tw.flip()
        tw.mark("x", x)
        tw.require(False)
        return x

    with pytest.raises(ValueError, match="zero valid paths"):
        tw.moments(unsat)
    with pytest.raises(ValueError, match="zero valid paths"):
        tw.moments(unsat, mark="x")
    with pytest.raises(ValueError, match="zero valid paths"):
        tw.covariance(unsat, "x", "x")


@pytest.mark.parametrize("seed", range(25))
def test_moments_and_covariance_differential(seed: int):
    rng = random.Random(1000 + seed)
    n = rng.randint(2, 4)
    dom = [rng.randint(-3, 5) for _ in range(rng.randint(2, 4))]
    wts_list = [
        [rng.randint(1, 4) for _ in dom] if rng.randrange(2) == 0 else None
        for _ in range(n)
    ]
    c1 = [rng.randint(-2, 3) for _ in range(n)]
    c2 = [rng.randint(-2, 3) for _ in range(n)]
    offset = rng.randint(-4, 4)
    threshold = rng.randint(-2, 4)

    def prog():
        xs = [tw.choose(dom, weights=wts_list[i], name=f"x{i}") for i in range(n)]
        tw.require(sum(xs) >= threshold)
        for i, x in enumerate(xs):
            tw.mark("m1", c1[i] * x)
            tw.mark("m2", c2[i] * x)
        tw.mark("m1", offset)
        return sum(c1[i] * xs[i] for i in range(n)) + offset

    # Exhaustive reference
    joint_mass = 0
    s1 = s2 = s11 = s22 = s12 = s111 = 0
    branches = [
        list(zip(dom, wts_list[i] if wts_list[i] is not None else [1] * len(dom)))
        for i in range(n)
    ]
    for path in product(*branches):
        vals = [v for v, _ in path]
        if sum(vals) < threshold:
            continue
        w = math.prod(wt for _, wt in path)
        v1 = sum(c1[i] * vals[i] for i in range(n)) + offset
        v2 = sum(c2[i] * vals[i] for i in range(n))
        joint_mass += w
        s1 += w * v1
        s2 += w * v2
        s11 += w * v1 * v1
        s22 += w * v2 * v2
        s12 += w * v1 * v2
        s111 += w * (v1**3)

    if joint_mass == 0:
        with pytest.raises(ValueError, match="zero valid paths"):
            tw.moments(prog)
        return

    res_out = tw.moments(prog, order=3)
    res_mark = tw.moments(prog, mark="m1", order=3)
    assert res_out.raw == res_mark.raw
    assert res_out.raw == (
        Fraction(s1, joint_mass),
        Fraction(s11, joint_mass),
        Fraction(s111, joint_mass),
    )
    assert res_out.variance == Fraction(s11, joint_mass) - Fraction(s1, joint_mass) ** 2
    expected_cov = Fraction(s12, joint_mass) - Fraction(s1, joint_mass) * Fraction(s2, joint_mass)
    assert tw.covariance(prog, "m1", "m2") == expected_cov


# ===========================================================================
# 2. Exact single-pass parameter sensitivity & what_if()
# ===========================================================================


def test_sensitivity_grid_reliability_and_what_if():
    rows, cols = 3, 4
    rng = random.Random(7)
    edges = []
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                edges.append(((r, c), (r, c + 1)))
            if r + 1 < rows:
                edges.append(((r, c), (r + 1, c)))
    ps = {f"e{i}": Fraction(rng.randint(5, 9), 10) for i in range(len(edges))}

    def make_grid(overrides: dict[str, Fraction] | None = None):
        cur = dict(ps)
        if overrides:
            cur.update(overrides)

        @tw.model
        def grid_rel():
            up = {edge: tw.flip(cur[f"e{i}"], name=f"e{i}") for i, edge in enumerate(edges)}
            tw.graph.require_connected(edges, up, (0, 0), (rows - 1, cols - 1))

        return grid_rel()

    base_model = make_grid()
    report = base_model.sensitivity(exact=True)
    assert isinstance(report, tw.SensitivityReport)
    assert report.prob == base_model.prob(exact=True)
    assert len(report) == len(edges)
    assert report.is_exact is True

    # Verify EVERY edge's exact derivative, prob_if_0, prob_if_1, and what_if()
    for name in ps:
        entry = report.entry(name)
        p0_ref = make_grid({name: Fraction(0)}).prob(exact=True)
        p1_ref = make_grid({name: Fraction(1)}).prob(exact=True)
        assert entry.prob_if_0 == p0_ref
        assert entry.prob_if_1 == p1_ref
        assert report[name] == p1_ref - p0_ref
        assert entry.derivative == p1_ref - p0_ref
        # Multilinearity check at arbitrary rational perturbation
        new_p = Fraction(3, 7)
        p_new_ref = make_grid({name: new_p}).prob(exact=True)
        assert report.what_if(**{name: new_p}) == p_new_ref
        assert base_model.what_if(name, new_p) == p_new_ref

    # Ranked summary & top()
    top3 = report.top(3)
    assert len(top3) == 3
    assert abs(top3[0].derivative) >= abs(top3[1].derivative) >= abs(top3[2].derivative)
    assert "SensitivityReport" in str(report)


def test_sensitivity_boundary_zero_and_one_and_negative_derivative():
    # Edge case 1: p_i = 0 critical link (baseline P(E) == 0, yet turning it on gives P(E) > 0!)
    def critical_zero():
        a = tw.flip(Fraction(3, 4), name="a")
        b = tw.flip(0, name="b")
        c = tw.flip(1, name="c")
        u = tw.flip(Fraction(2, 5), name="unused")
        tw.require(a & b & c)
        return u

    rep = tw.sensitivity(critical_zero, exact=True)
    assert rep.prob == Fraction(0)
    # Changing a alone while b=0 still gives 0
    assert rep["a"] == Fraction(0)
    assert rep.entry("a").prob_if_1 == Fraction(0)
    # Changing b from 0 to 1 makes P(E) = P(a=1)*P(c=1) = 3/4!
    assert rep["b"] == Fraction(3, 4)
    assert rep.entry("b").prob_if_1 == Fraction(3, 4)
    assert rep.entry("b").prob_if_0 == Fraction(0)
    assert rep.what_if(b=Fraction(1, 2)) == Fraction(3, 8)
    # Changing c alone while b=0 still gives 0
    assert rep["c"] == Fraction(0)
    # Unused choice has zero sensitivity
    assert rep["unused"] == Fraction(0)

    # Edge case 2: negative derivative, reversed domain (1, 0), bool domain, mixed with die(6)
    def non_monotone():
        x = tw.choose((1, 0), weights=(Fraction(2, 5), Fraction(3, 5)), name="x")  # P(x=1) = 2/5
        y = tw.choose((False, True), weights=(Fraction(1, 4), Fraction(3, 4)), name="y")  # P(y=1) = 3/4
        d = tw.die(6, name="d")
        tw.require((x == 0) & (y == 1) & (d >= 4))

    rep2, stats = tw.sensitivity(non_monotone, exact=True, return_stats=True)
    assert stats.query == "sensitivity"
    assert set(rep2.keys()) == {"x", "y"}  # die(6) excluded from Bernoulli parameters
    assert rep2.prob == Fraction(3, 5) * Fraction(3, 4) * Fraction(1, 2)
    assert rep2["x"] == -Fraction(3, 4) * Fraction(1, 2)  # negative sensitivity!
    assert rep2["y"] == Fraction(3, 5) * Fraction(1, 2)
    assert rep2.what_if(x=0) == Fraction(3, 8)
    assert rep2.what_if(x=1) == Fraction(0)
    assert rep2.entry("x").elasticity == Fraction(2, 5) * rep2["x"] / rep2.prob

    # Unsatisfiable model
    def unsat():
        a = tw.flip(0.5, name="a")
        tw.require(False)
        return a

    rep_unsat = tw.sensitivity(unsat, exact=True)
    assert rep_unsat.prob == Fraction(0)
    assert rep_unsat["a"] == Fraction(0)
    assert rep_unsat.entry("a").elasticity is None

    # Validation errors
    with pytest.raises(ValueError, match="exactly 1"):
        rep2.what_if(x=0.1, y=0.2)
    with pytest.raises(ValueError, match="in \\[0, 1\\]"):
        rep2.what_if(x=1.5)
    with pytest.raises(KeyError):
        rep2.what_if(unknown=0.5)

    def with_decide():
        a = tw.decide([0, 1])
        return a

    with pytest.raises(TypeError, match="decide"):
        tw.sensitivity(with_decide)


@pytest.mark.parametrize("seed", range(20))
def test_sensitivity_differential(seed: int):
    rng = random.Random(2000 + seed)
    n = rng.randint(2, 5)
    ps = [Fraction(rng.choice([0, 1, 2, 3, 4]), 4) for _ in range(n)]
    target_sum = rng.randint(0, n)
    op_kind = rng.randrange(3)

    def build(cur_ps):
        def prog():
            xs = [tw.flip(cur_ps[i], name=f"x{i}") for i in range(n)]
            if op_kind == 0:
                tw.require(sum(xs) >= target_sum)
            elif op_kind == 1:
                tw.require((sum(xs) % 2) == (target_sum % 2))
            else:
                tw.require(sum(xs) <= target_sum)
                tw.weight(xs[0] + 1)

        return prog

    rep = tw.sensitivity(build(ps), exact=True)
    assert rep.prob == tw.prob(build(ps), exact=True)
    for i in range(n):
        p0_ps = list(ps)
        p0_ps[i] = Fraction(0)
        p1_ps = list(ps)
        p1_ps[i] = Fraction(1)
        p0 = tw.prob(build(p0_ps), exact=True)
        p1 = tw.prob(build(p1_ps), exact=True)
        assert rep.entry(f"x{i}").prob_if_0 == p0
        assert rep.entry(f"x{i}").prob_if_1 == p1
        assert rep[f"x{i}"] == p1 - p0
        mid_ps = list(ps)
        mid_ps[i] = Fraction(1, 3)
        assert rep.what_if(**{f"x{i}": Fraction(1, 3)}) == tw.prob(build(mid_ps), exact=True)


# ===========================================================================
# 3. Structured marginals() over derived model outputs
# ===========================================================================


def test_structured_marginals_minesweeper_grid_and_derived_dict():
    # 3x3 Minesweeper board with known clues
    @tw.model
    def minesweeper():
        grid = [[tw.flip(Fraction(1, 4), name=f"m_{r}_{c}") for c in range(3)] for r in range(3)]
        # Reveal (0,0) = safe, 1 adjacent mine; (1,1) = safe, 2 adjacent mines
        tw.require(grid[0][0] == 0)
        tw.require(grid[1][1] == 0)
        tw.require(grid[0][1] + grid[1][0] == 1)
        neighbors_11 = [
            grid[r][c]
            for r in range(3)
            for c in range(3)
            if (r, c) != (1, 1)
        ]
        tw.require(sum(neighbors_11) == 2)
        return {
            "grid": grid,
            "row_mines": [sum(row) for row in grid],
            "total": sum(grid[r][c] for r in range(3) for c in range(3)),
            "safe_corner": 1 - grid[2][2],
            "label": "board",
        }

    m = minesweeper()
    # Default of="choices" stays backwards-compatible
    choice_m = m.marginals()
    assert set(choice_m.keys()) == {f"m_{r}_{c}" for r in range(3) for c in range(3)}
    assert choice_m["m_0_0"][0] == Fraction(1)

    # Structured output marginals in ONE shared pass
    out_m, stats = m.marginals(of="output", return_stats=True)
    assert stats.query == "marginals"
    assert isinstance(out_m, dict)
    assert len(out_m["grid"]) == 3 and len(out_m["grid"][0]) == 3
    assert out_m["label"] == { "board": Fraction(1) }
    assert out_m["total"] == {2: Fraction(1)}
    assert out_m["safe_corner"][1] == choice_m["m_2_2"][0]

    # Compare every derived row_mines marginal against exact dist()
    for r in range(3):
        expected_row = m.select(lambda o, _r=r: o["row_mines"][_r]).dist()
        assert out_m["row_mines"][r] == expected_row

    # Convenience value=1 extraction on callable projection `of=lambda o: o["grid"]`
    mine_probs = m.marginals(of=lambda o: o["grid"], value=1)
    assert len(mine_probs) == 3 and len(mine_probs[0]) == 3
    for r in range(3):
        for c in range(3):
            assert mine_probs[r][c] == choice_m[f"m_{r}_{c}"].get(1, Fraction(0))

    # Convenience value=1 on default choices too
    choice_p1 = tw.marginals(m, value=1, exact=True)
    for r in range(3):
        for c in range(3):
            assert choice_p1[f"m_{r}_{c}"] == mine_probs[r][c]


def test_structured_marginals_edge_cases_and_fastpaths():
    # Treewidth-1 forest with structured output of choices + constant
    def forest_prog():
        a = tw.choose([0, 1, 2], name="a")
        b = tw.choose([0, 1, 2], name="b")
        tw.require(a <= b)
        return (a, b, 99)

    fm, stats = tw.marginals(forest_prog, of="output", exact=True, return_stats=True)
    assert stats.backend == "forest"
    assert isinstance(fm, tuple) and len(fm) == 3
    assert fm[0] == {0: Fraction(3, 6), 1: Fraction(2, 6), 2: Fraction(1, 6)}
    assert fm[1] == {0: Fraction(1, 6), 1: Fraction(2, 6), 2: Fraction(3, 6)}
    assert fm[2] == {99: Fraction(1)}

    # Scalar output
    def scalar_prog():
        x = tw.die(4)
        y = tw.die(4)
        return x + y

    assert tw.marginals(scalar_prog, of="output", exact=True) == tw.dist(scalar_prog, exact=True)
    assert tw.marginals(scalar_prog, of="output", value=5, exact=True) == Fraction(4, 16)

    # Unsatisfiable structured output
    def unsat_struct():
        x = tw.flip()
        tw.require(False)
        return {"x": x, "pair": (x, x + 1)}

    u_res = tw.marginals(unsat_struct, of="output", exact=True)
    assert u_res["x"] == {}
    assert u_res["pair"] == ({}, {})
    assert tw.marginals(unsat_struct, of="output", value=1, exact=True) == {"x": Fraction(0), "pair": (Fraction(0), Fraction(0))}

    # Literal None leaf inside structured output
    def with_none():
        x = tw.flip()
        return {"x": x, "empty": None}

    n_res = tw.marginals(with_none, of="output", exact=True)
    assert n_res["empty"] == {None: Fraction(1)}

    # Constant model (0 choices)
    def const_model():
        return {"a": 10, "b": [20, 30]}

    c_res = tw.marginals(const_model, of="output", exact=True)
    assert c_res == {"a": {10: Fraction(1)}, "b": [{20: Fraction(1)}, {30: Fraction(1)}]}

    # Derived output that is ALSO required (step.nid appears in both OP and REQUIRE!)
    def derived_and_required():
        x = tw.choose([0, 1, 2])
        y = tw.choose([0, 1, 2])
        s = x + y
        tw.require(s >= 2)
        return {"s": s, "x": x}

    dr = tw.marginals(derived_and_required, of="output", exact=True)
    assert dr["s"] == tw.dist(lambda: tw.choose([0, 1, 2]) + tw.choose([0, 1, 2]), exact=True).given(lambda v: v >= 2)

    # Error cases
    def no_return():
        tw.flip()

    with pytest.raises(ValueError, match="return a value"):
        tw.marginals(no_return, of="output")
    with pytest.raises(ValueError, match="`of`"):
        tw.marginals(scalar_prog, of="invalid")  # type: ignore[arg-type]


@pytest.mark.parametrize("seed", range(20))
def test_structured_marginals_differential(seed: int):
    rng = random.Random(3000 + seed)
    p = rng.choice((2, 3))
    n = rng.randint(2, 4)
    min_sum = rng.randint(1, n)

    def prog():
        xs = [tw.choose(range(p), name=f"x{i}") for i in range(n)]
        tw.require(sum(xs) >= min_sum)
        return {
            "xs": list(xs),
            "sum": sum(xs),
            "xor": xs[0] ^ xs[-1],
            "flag": (xs[0] == xs[1]),
        }

    joint_d = tw.dist(prog, exact=True)
    struct_m = tw.marginals(prog, of="output", exact=True)
    if not joint_d:
        assert struct_m["sum"] == {}
        return
    # Project joint_d onto each leaf and compare
    for key in ("sum", "xor", "flag"):
        expected: dict[object, Fraction] = {}
        for out, pr in joint_d.items():
            v = out[key]
            expected[v] = expected.get(v, Fraction(0)) + pr
        assert struct_m[key] == expected
    for i in range(n):
        expected_i: dict[object, Fraction] = {}
        for out, pr in joint_d.items():
            v = out["xs"][i]
            expected_i[v] = expected_i.get(v, Fraction(0)) + pr
        assert struct_m["xs"][i] == expected_i


# ===========================================================================
# 4. Exact combinatorial rank() / unrank() / nth() & sample(replace=False)
# ===========================================================================


def test_rank_unrank_exhaustive_bijection_and_trace_order():
    @tw.model
    def valid_tuples():
        a = tw.choose([10, 20, 30], name="a")
        b = tw.choose([1, 2, 3], name="b")
        c = tw.choose([0, 1], name="c")
        tw.require(a + b * 10 <= 45)
        tw.require((b + c) % 2 == 1)
        return (a, b, c)

    m = valid_tuples()
    expected = [
        (a, b, c)
        for a in (10, 20, 30)
        for b in (1, 2, 3)
        for c in (0, 1)
        if a + b * 10 <= 45 and (b + c) % 2 == 1
    ]
    assert m.count() == len(expected)
    for k, exp in enumerate(expected):
        got = m.unrank(k)
        assert got == exp
        assert tw.nth(m, k) == exp
        assert m.rank(got) == k
        assert tw.rank(m, {"a": exp[0], "b": exp[1], "c": exp[2]}) == k

    # Negative indexing
    assert m.nth(-1) == expected[-1]
    assert m.nth(-len(expected)) == expected[0]

    # Out-of-bounds & invalid targets
    with pytest.raises(IndexError):
        m.unrank(len(expected))
    with pytest.raises(IndexError):
        m.unrank(-len(expected) - 1)
    with pytest.raises(ValueError):
        m.rank((30, 3, 1))  # violates a + 10*b <= 45
    with pytest.raises(TypeError):
        m.unrank(1.5)  # type: ignore[arg-type]


def test_dna_48_unrank_huge_index_and_without_replacement():
    """Jump directly to rank 10^25 in a 4^48 constrained DNA space & sample without replacement."""
    bases = ("A", "T", "G", "C")

    @tw.model
    def dna_construct(length: int = 48):
        seq = []
        prev = None
        run = 0
        for i in range(length):
            b = tw.choose(bases, name=f"b{i}")
            if prev is not None:
                same = b == prev
                run = tw.where(same, run + 1, 1)
                tw.require(run <= 3)  # no 4-homopolymer runs
            else:
                run = 1
            prev = b
            seq.append(b)
        return tuple(seq)

    m = dna_construct(48)
    total = m.count()
    assert total > 10**28

    for k in (0, 1, 42, 10**25, total // 2, total - 1, -1):
        s = m.nth(k)
        assert len(s) == 48
        # Verify homopolymer constraint holds
        for i in range(45):
            assert not (s[i] == s[i + 1] == s[i + 2] == s[i + 3])
        expected_rank = k if k >= 0 else total + k
        assert m.rank(s) == expected_rank

    # Without-replacement sampling on 4^48 space: 50 distinct valid constructs, zero rejection
    draws = m.sample(50, replace=False, seed=123)
    assert len(draws) == 50
    assert len(set(draws)) == 50
    for s in draws:
        for i in range(45):
            assert not (s[i] == s[i + 1] == s[i + 2] == s[i + 3])
        r = m.rank(s)
        assert 0 <= r < total


def test_rank_unrank_dict_none_weighted_constant_and_unsat():
    # Dict output including derived field
    @tw.model
    def dict_model():
        x = tw.choose([0, 1, 2], weights=[1, 0, 5], name="x")  # 1 has weight 0 -> infeasible!
        y = tw.choose([10, 20], name="y")
        return {"x": x, "y": y, "sum": x + y}

    dm = dict_model()
    assert dm.count() == 4
    expected_dicts = [
        {"x": 0, "y": 10, "sum": 10},
        {"x": 0, "y": 20, "sum": 20},
        {"x": 2, "y": 10, "sum": 12},
        {"x": 2, "y": 20, "sum": 22},
    ]
    for k, exp in enumerate(expected_dicts):
        assert dm.unrank(k) == exp
        assert dm.rank(exp) == k
        assert dm.rank({"x": exp["x"], "y": exp["y"]}) == k
    with pytest.raises(ValueError, match="derived"):
        dm.rank({"x": 0, "y": 10, "sum": 999})
    with pytest.raises(ValueError):
        dm.rank({"x": 1, "y": 10, "sum": 11})  # x=1 has weight 0!

    # Program returning None -> unrank returns {choice_name: val} dict & round-trips
    def none_prog():
        a = tw.choose([0, 1], name="a")
        b = tw.choose([0, 1], name="b")
        tw.require(a + b == 1)

    assert tw.unrank(none_prog, 0) == {"a": 0, "b": 1}
    assert tw.unrank(none_prog, 1) == {"a": 1, "b": 0}
    assert tw.rank(none_prog, {"a": 1, "b": 0}) == 1
    assert tw.rank(none_prog, [1, 0]) == 1

    # Many-to-one output raises clearly unless mapping is passed
    def many_to_one():
        x = tw.flip(name="x")
        y = tw.flip(name="y")
        return x + y

    assert tw.rank(many_to_one, {"x": 1, "y": 0}) == 2
    with pytest.raises(ValueError, match="does not uniquely determine"):
        tw.rank(many_to_one, 1)

    # Constant model (0 choices)
    def const_ok():
        return 42

    assert tw.unrank(const_ok, 0) == 42
    assert tw.rank(const_ok, 42) == 0
    with pytest.raises(IndexError):
        tw.unrank(const_ok, 1)
    with pytest.raises(ValueError):
        tw.rank(const_ok, 43)

    # Unsatisfiable model
    def unsat():
        x = tw.flip()
        tw.require(False)
        return x

    with pytest.raises(IndexError, match="zero valid paths"):
        tw.unrank(unsat, 0)
    with pytest.raises(ValueError, match="zero valid paths"):
        tw.rank(unsat, 0)


def test_sample_without_replacement_uniform_and_weighted():
    # Uniform model: drawing all N returns every valid outcome exactly once
    def comb_model():
        xs = [tw.choose([0, 1], name=f"x{i}") for i in range(5)]
        tw.require(sum(xs) == 2)  # C(5, 2) = 10 valid bitstrings
        return tuple(xs)

    all_draws, stats = tw.sample(comb_model, 10, replace=False, seed=7, return_stats=True)
    assert stats.backend == "unrank_without_replacement"
    assert len(all_draws) == 10
    assert len(set(all_draws)) == 10
    assert all(sum(x) == 2 for x in all_draws)
    # Deterministic under seed
    assert tw.sample(comb_model, 10, replace=False, seed=7) == all_draws
    # Requesting > N raises ValueError
    with pytest.raises(ValueError, match="without replacement"):
        tw.sample(comb_model, 11, replace=False, seed=7)

    # Heavily skewed weighted model: zero rejection even with 10^9 : 1 : 1 weights!
    def skewed_weighted():
        x = tw.choose(["A", "B", "C"], weights=[10**9, 1, 1], name="x")
        return x

    w_draws, w_stats = tw.sample(skewed_weighted, 3, replace=False, seed=99, return_stats=True)
    assert w_stats.backend == "weighted_without_replacement"
    assert set(w_draws) == {"A", "B", "C"}
    assert w_draws[0] == "A"  # 10^9 / (10^9 + 2) chance of being first
    with pytest.raises(ValueError, match="without replacement"):
        tw.sample(skewed_weighted, 4, replace=False, seed=99)

    # Exact sequential without-replacement distribution check on weighted model:
    # Weights (A: 6, B: 3, C: 1) -> P(order=(A, B)) = (6/10)*(3/4) = 9/20 = 0.45
    def weighted_3():
        return tw.choose(["A", "B", "C"], weights=[Fraction(6, 10), Fraction(3, 10), Fraction(1, 10)])

    counts = Counter()
    trials = 4000
    for s in range(trials):
        pair = tuple(tw.sample(weighted_3, 2, replace=False, seed=s))
        assert pair[0] != pair[1]
        counts[pair] += 1
    assert counts[("A", "B")] / trials == pytest.approx(0.45, abs=0.03)
    assert counts[("A", "C")] / trials == pytest.approx(0.15, abs=0.025)
    assert counts[("B", "A")] / trials == pytest.approx((3 / 10) * (6 / 7), abs=0.03)

    # Weighted model with explicit dynamic weight()
    def dyn_weighted():
        a = tw.choose([1, 2], name="a")
        b = tw.choose([1, 2], name="b")
        tw.weight(a * b)
        return (a, b)

    dw_all = tw.sample(dyn_weighted, 4, replace=False, seed=11)
    assert set(dw_all) == {(1, 1), (1, 2), (2, 1), (2, 2)}
    with pytest.raises(ValueError, match="without replacement"):
        tw.sample(dyn_weighted, 5, replace=False, seed=11)

    # Repeated domain values preserve path multiplicity in unrank and replace=False
    def dup_dom():
        return tw.choose([0, 0, 1], weights=[2, 3, 5], name="x")

    assert [tw.unrank(dup_dom, k) for k in range(3)] == [0, 0, 1]
    assert sorted(tw.sample(dup_dom, 3, replace=False, seed=5)) == [0, 0, 1]
    with pytest.raises(ValueError, match="without replacement"):
        tw.sample(dup_dom, 4, replace=False, seed=5)

    # explain(query="sensitivity") works cleanly
    def simple_net():
        a = tw.flip(0.8, name="a")
        b = tw.flip(0.9, name="b")
        tw.require(a | b)

    exp_txt = tw.explain(simple_net, query="sensitivity")
    assert "parameter sensitivity" in exp_txt

