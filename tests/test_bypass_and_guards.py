"""Tests for Section 1.1: bypass-wire execution/memoization and frontier width guards."""

from __future__ import annotations

from fractions import Fraction

import pytest

import twofoil as tw
from twofoil.compiler import compile_program
from twofoil.engine import run_forward
from twofoil.semirings import (
    ExactIntSemiring,
    FloatSemiring,
    FractionSemiring,
    ModPSemiring,
    PolySemiring,
    ProbabilitySemiring,
)


def _assert_bypass_matches_plain(
    prog_fn,
    *,
    keep_output: bool = True,
    semirings=None,
):
    traced = tw.trace(prog_fn)
    # Compile in trace order so uncoupled variables stay as bypass wires to test execution.
    plan = compile_program(traced, keep_output=keep_output, use_geometric_planner=False)
    assert plan.bypass_wires, "Expected at least one bypass wire in test model"
    if semirings is None:
        semirings = [
            ExactIntSemiring(),
            FractionSemiring(),
            ProbabilitySemiring(),
            ModPSemiring(1),
            ModPSemiring(6),
            ModPSemiring(17),
        ]
    for sem in semirings:
        res_on = run_forward(plan, sem, use_bypass_wires=True)
        res_off = run_forward(plan, sem, use_bypass_wires=False)
        if isinstance(sem, FloatSemiring):
            assert set(res_on) == set(res_off)
            for k in res_on:
                assert res_on[k] == pytest.approx(res_off[k])
        else:
            # Prune zero entries that plain forward may retain before a cancelling step.
            clean_on = {k: v for k, v in res_on.items() if not sem.is_zero(v)}
            clean_off = {k: v for k, v in res_off.items() if not sem.is_zero(v)}
            assert clean_on == clean_off, f"Mismatch for {type(sem).__name__}: {clean_on} != {clean_off}"


def test_bypass_empty_active_boundary_all_semirings():
    def model():
        secret = tw.choose(range(5), weights=(1, 2, 0, 3, 4), name="secret")
        acc = 0
        for _ in range(4):
            acc = acc + tw.choose((0, 1))
        tw.require(acc >= 1)
        return (secret, acc)

    _assert_bypass_matches_plain(model, keep_output=True)
    d = tw.dist(model, exact=True)
    assert sum(d.values()) == Fraction(1)
    assert all(k[0] != 2 and k[1] >= 1 for k in d)


def test_bypass_nested_and_grouped_wires():
    def nested():
        s1 = tw.choose(range(4), name="s1")
        s2 = tw.choose(range(3), name="s2")
        a = 0
        for _ in range(3):
            a = a + tw.choose((0, 1))
        mid = a + s2
        for _ in range(3):
            mid = mid + tw.choose((0, 1))
        tw.require(mid % 2 == 0)
        return (s1, mid)

    _assert_bypass_matches_plain(nested, keep_output=True)

    def grouped():
        # Two bypass wires spanning the exact same inner phase.
        s1 = tw.choose(range(3), name="s1")
        s2 = tw.choose(range(3), name="s2")
        tw.require(s1 + s2 <= 3)
        acc = 0
        for _ in range(4):
            acc = acc + tw.choose((0, 1))
        return (s1, s2, acc)

    _assert_bypass_matches_plain(grouped, keep_output=True)


def test_bypass_proportional_and_correlated_active_boundaries():
    # Normalized active-boundary memoization (len(norm_groups) == 1 <= |A_in|)
    def proportional():
        s = tw.choose(range(8), weights=range(1, 9), name="s")
        x = tw.choose(range(3), name="x")
        acc = x
        for _ in range(4):
            acc = acc + tw.choose((0, 1))
        return (s, acc)

    _assert_bypass_matches_plain(proportional, keep_output=True)

    # Correlated weights forcing basis decomposition (|A_in| == 2 < |norm_groups| == 8)
    def correlated_basis():
        s = tw.choose(range(8), name="s")
        mode = tw.choose((0, 1), name="mode")
        tw.weight(s + mode + 1)
        acc = mode
        for _ in range(4):
            acc = acc + tw.choose((0, 1))
        return (s, acc)

    _assert_bypass_matches_plain(correlated_basis, keep_output=True)


def test_bypass_general_merge_order_and_heterogeneous_keys():
    # Bypass variable interleaved between active variables, with None/int mixed keys
    def mixed_keys():
        prefix = tw.choose((None, 1), name="prefix")
        bypass = tw.choose((10, 20, 30), name="bypass")
        acc = tw.where(prefix == 1, 1, 0)
        for _ in range(3):
            acc = acc + tw.choose((0, 1))
        return (prefix, bypass, acc)

    _assert_bypass_matches_plain(
        mixed_keys,
        keep_output=True,
        semirings=[ExactIntSemiring(), ProbabilitySemiring(), ModPSemiring(7), FloatSemiring()],
    )


def test_bypass_signed_canceling_and_poly_semiring():
    def signed_model():
        s = tw.choose(range(4), name="s")
        # Couple `s` with an early choice so the planner keeps `s` before the loop.
        head = tw.choose((0, 1), name="head")
        tw.require(s + head >= 0)
        u = tw.symbol("u")
        acc = head
        for _ in range(3):
            b = tw.choose((-1, 1))
            acc = acc + b
            with tw.when(b == 1):
                tw.weight(u)
        tw.require(acc >= -1)
        tw.weight(s + acc + 5)

    _assert_bypass_matches_plain(
        signed_model,
        keep_output=False,
        semirings=[PolySemiring()],
    )

    def canceling_model():
        s = tw.choose(range(3), name="s")
        c = tw.choose((0, 1))
        tw.weight(tw.where(c == 0, 1, -1))
        acc = c
        for _ in range(3):
            acc = acc + tw.choose((0, 1))
        return (s, acc)

    _assert_bypass_matches_plain(
        canceling_model,
        keep_output=True,
        semirings=[ExactIntSemiring(), FractionSemiring(), ModPSemiring(5)],
    )


def test_bypass_impossible_inner_phase_and_decide_error():
    def impossible_inner():
        s = tw.choose(range(5), name="s")
        acc = 0
        for _ in range(3):
            acc = acc + tw.choose((0, 1))
        tw.require(acc > 10)
        return (s, acc)

    assert tw.count(impossible_inner) == 0
    assert tw.dist(impossible_inner) == {}

    def decide_in_phase():
        s = tw.choose(range(3), name="s")
        a = tw.decide((0, 1), name="a")
        b = tw.choose((0, 1), name="b")
        return (s, a + b)

    with pytest.raises(TypeError, match="decide"):
        tw.dist(decide_in_phase)


def test_bypass_memoizes_inner_phase_calls():
    calls = 0

    def expensive_step(x):
        nonlocal calls
        calls += 1
        return x + 1

    def model():
        secret = tw.choose(range(40), name="secret")
        acc = 0
        for _ in range(4):
            acc = tw.table(expensive_step, acc + tw.choose((0, 1)))
        return (secret, acc)

    # Compile in trace order so `secret` spans the inner phase as a bypass wire.
    plan = compile_program(tw.trace(model), keep_output=True, use_geometric_planner=False)
    assert any(bw.name == "secret" for bw in plan.bypass_wires)

    calls = 0
    res_on = run_forward(plan, ProbabilitySemiring(), use_bypass_wires=True)
    calls_on = calls

    calls = 0
    res_off = run_forward(plan, ProbabilitySemiring(), use_bypass_wires=False)
    calls_off = calls

    assert res_on == res_off
    # Without bypass factoring, `secret`'s 40 values multiply inner table calls by 40x!
    assert calls_off == calls_on * 40


def test_preflight_unconstrained_guard_and_dfs_solve():
    table_called = False

    def bomb(x):
        nonlocal table_called
        table_called = True
        return x

    def wide_unconstrained():
        bits = [tw.flip(name=f"b{i}") for i in range(30)]
        return (tw.table(bomb, bits[0]), *bits[1:])

    report = tw.explain(wide_unconstrained)
    assert "Warning:" in report
    assert "FrontierTooWideError" in report

    with pytest.raises(tw.FrontierTooWideError) as exc_info:
        tw.dist(wide_unconstrained)
    err = exc_info.value
    assert not table_called, "Pre-flight guard should trigger before evaluating any table"
    assert err.program_name == "wide_unconstrained"
    assert err.query == "dist"
    assert err.unconstrained_cut_bits >= 29.0
    assert len(err.bottleneck_vars) > 0
    assert "b1" in err.bottleneck_vars

    # DFS backtracking via solve()/solutions() does NOT build a frontier table!
    sol = tw.solve(wide_unconstrained)
    assert sol is not None and len(sol) == 30
    assert "Warning:" not in tw.explain(wide_unconstrained, query="solve")


def test_preflight_guard_does_not_false_positive_on_tightly_constrained_model():
    # 30 variables, each immediately constrained to 0 (non-abelian inequality so
    # they stay CHOOSE nodes with static peak_cut_bits >= 30, while runtime frontier is 1 state!)
    def forced_tuple():
        xs = []
        for i in range(30):
            x = tw.choose((0, 1), name=f"x{i}")
            tw.require(x <= 0)
            xs.append(x)
        return tuple(xs)

    plan = tw.plan(forced_tuple, keep_output=True)
    assert plan.peak_cut_bits >= 30.0
    assert plan.unconstrained_cut_bits <= 1.0
    assert tw.dist(forced_tuple) == {(0,) * 30: 1.0}
    # Opt-in static max_cut_bits guard CAN still reject it pre-flight when explicitly requested
    with pytest.raises(tw.FrontierTooWideError):
        tw.dist(forced_tuple, max_cut_bits=20.0)


def test_runtime_frontier_guard_across_queries_and_memory_budget():
    def moderate():
        # Complete 4-clique of distinctness constraints on domain {0..4}:
        # frontier stays coupled across all 4 variables even when keep_output=False.
        xs = [tw.choose(range(5), name=f"x{i}") for i in range(4)]
        for i in range(4):
            for j in range(i + 1, 4):
                tw.require(xs[i] != xs[j])
        return sum(xs[i] * (5**i) for i in range(4))

    # 5 * 4 * 3 * 2 = 120 valid assignments; first two choices have 25 <= 30 states
    # (passing pre-flight), then the third choice expands past 30 at runtime.
    assert tw.count(moderate, max_frontier_states=500) == 120
    assert tw.count(moderate, max_frontier_states=None) == 120

    for call in (
        lambda: tw.count(moderate, max_frontier_states=30),
        lambda: tw.count(moderate, mod=7, max_frontier_states=30),
        lambda: tw.count(moderate, use_crt=False, max_frontier_states=30),
        lambda: tw.prob(moderate, max_frontier_states=30),
        lambda: tw.dist(moderate, max_frontier_states=30),
        lambda: tw.joint(moderate, max_frontier_states=30),
        lambda: tw.marginals(moderate, max_frontier_states=30),
        lambda: tw.sample(moderate, n=2, seed=0, max_frontier_states=30),
        lambda: tw.gf(moderate, max_frontier_states=30),
        lambda: tw.minimize(moderate, max_frontier_states=30),
        lambda: tw.maximize(moderate, max_frontier_states=30),
        lambda: tw.expect(moderate, max_frontier_states=30),
    ):
        with pytest.raises(tw.FrontierTooWideError) as exc_info:
            call()
        assert exc_info.value.actual_frontier_states is not None
        assert exc_info.value.actual_frontier_states > 30
        assert exc_info.value.bottleneck_vars

    # Best (expectimax) runtime guard
    def decide_wide():
        xs = [tw.decide(range(4), name=f"d{i}") for i in range(4)]
        tw.require(xs[0] >= 0)
        return sum(xs[i] * (4**i) for i in range(4))

    assert tw.best(decide_wide, max_frontier_states=1000).value == Fraction(255)
    with pytest.raises(tw.FrontierTooWideError):
        tw.best(decide_wide, max_frontier_states=10)

    # Repeated-blocks count runtime guard
    def wide_walk():
        h = 0
        for _ in range(12):
            step = tw.choose(range(-3, 4))
            h = h + step
            tw.require(h >= -20)
            tw.require(h <= 20)
        tw.require(h == 0)

    assert "reusable integer transitions" in tw.explain(wide_walk)
    assert tw.count(wide_walk, max_frontier_states=100) > 0
    with pytest.raises(tw.FrontierTooWideError):
        tw.count(wide_walk, max_frontier_states=5)

    # memory_budget_mb guard
    with pytest.raises(tw.FrontierTooWideError):
        tw.dist(moderate, memory_budget_mb=0.005)


def test_explain_reports_perimeter_bound_and_validates_guard_args():
    def coupled():
        xs = [tw.choose(range(3), name=f"v{i}") for i in range(6)]
        for i in range(5):
            tw.require(xs[i] + xs[i + 1] <= 3)
        tw.require(xs[0] + xs[5] <= 3)
        return sum(xs)

    report = tw.explain(coupled)
    assert "ATG perimeter bound:" in report

    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="max_frontier_states"):
            tw.count(coupled, max_frontier_states=bad)
    for bad in (0, -1.0, True, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="memory_budget_mb"):
            tw.count(coupled, memory_budget_mb=bad)
    for bad in (0, -1.0, True, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="max_cut_bits"):
            tw.count(coupled, max_cut_bits=bad)


@pytest.mark.parametrize("seed", range(40))
def test_bypass_models_match_exhaustive_reference(seed):
    import random
    from tests.test_reference import _enumerate, _normalize

    def build():
        rng = random.Random(seed)
        s_dom = range(rng.randint(2, 4))
        s_wts = [rng.randint(0, 3) for _ in s_dom]
        if sum(s_wts) == 0:
            s_wts[0] = 1
        secret = tw.choose(s_dom, weights=s_wts if rng.randrange(2) else None, name="secret")

        active_init = tw.choose(range(rng.randint(2, 3)), name="init")
        if rng.randrange(2):
            tw.weight(secret + active_init + 1)
        if rng.randrange(3) == 0:
            tw.require(secret + active_init <= 4)

        acc = active_init
        for i in range(rng.randint(3, 4)):
            c = tw.choose((0, 1), weights=(1, rng.randint(1, 3)) if rng.randrange(2) else None, name=f"c{i}")
            acc = acc + c
            if rng.randrange(4) == 0:
                tw.require(acc <= 3)

        if rng.randrange(2):
            tw.require((secret + acc) % 2 == rng.randrange(2))
        return (secret, acc)

    prog = tw.trace(build)
    _, prior, joint, outputs, _ = _enumerate(prog)
    total = sum(joint.values())

    plan_out = compile_program(prog, keep_output=True, use_geometric_planner=False)
    assert plan_out.bypass_wires
    assert run_forward(plan_out, ProbabilitySemiring(), use_bypass_wires=True) == run_forward(
        plan_out, ProbabilitySemiring(), use_bypass_wires=False
    )

    assert tw.count(prog) == total
    assert tw.count(prog, use_crt=False) == total
    assert tw.count(prog, mod=6) == total % 6
    assert tw.prob(prog, exact=True) == Fraction(total, prior)
    assert tw.dist(prog, exact=True) == _normalize(outputs)

