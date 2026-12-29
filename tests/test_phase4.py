"""Comprehensive Phase 4 tests: Knowledge Compilation (d-DNNF/BDD), MPS/CT-bMPS,
Rao-Blackwellized hybrid inference (IS/SMC/Collapsed Gibbs), and continuous benchmarks.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from fractions import Fraction

import pytest

import twofoil as tw
from tests.test_reference import _enumerate, _model, _normalize


# ---------------------------------------------------------------------------
# 1. Knowledge Compilation Backend (CompiledCircuit / d-DNNF / BDD)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(40))
def test_compiled_circuit_matches_exhaustive_reference(seed: int):
    prog = tw.trace(lambda: _model(seed))
    names, prior, joint, outputs, _ = _enumerate(prog)
    total = sum(joint.values())

    circ = tw.compile_circuit(prog, keep_output=(prog.output_nid is not None))
    assert circ.stats.is_smooth
    assert circ.stats.is_deterministic
    assert circ.stats.is_decomposable

    # Exact count, modular count, and probability
    assert circ.count() == total
    assert circ.count(mod=17) == total % 17
    assert circ.prob(exact=True) == Fraction(total, prior)

    # Exact output distribution
    if prog.output_nid is not None:
        expected_dist = _normalize(outputs) if total else {}
        assert circ.dist(exact=True) == expected_dist

    # Exact marginals for every choice variable
    if total == 0:
        assert circ.marginals(exact=True) == {}
        with pytest.raises(ValueError):
            circ.sample(1, seed=0)
    else:
        expected_margs = {}
        for idx, name in enumerate(names):
            counts: Counter = Counter()
            for assign, mass in joint.items():
                counts[assign[idx]] += mass
            expected_margs[name] = {v: Fraction(m, total) for v, m in counts.items()}
        assert circ.marginals(exact=True) == expected_margs

        # Conditioning on a concrete feasible value of the first choice
        first_name = names[0]
        first_val = next(iter(joint))[0]
        ev_total = sum(m for assign, m in joint.items() if assign[0] == first_val)
        assert circ.count(evidence={first_name: first_val}) == ev_total
        cond_circ = circ.condition({first_name: first_val})
        assert cond_circ.count() == ev_total


def test_compiled_circuit_boundaries_multiplicity_and_components():
    # Repeated domain values + zero weights + disconnected AND component + large int + nested list output
    def model():
        a = tw.choose([0, 0, 1], weights=[2, 3, 5], name="a")
        b = tw.choose([0, 1], weights=[0, 1], name="b")  # weight-0 branch!
        c = tw.choose((0, 1, 2), name="c")  # independent component -> AND node!
        tw.require(a + b <= 2)
        tw.weight(10**30)
        return [a, (b, a + 1)]

    circ = tw.compile_circuit(model, keep_output=True)
    assert circ.stats.num_components == 2
    assert circ.stats.num_and_nodes == 1
    assert circ.count() == tw.count(model)
    assert circ.prob(exact=True) == tw.prob(model, exact=True)
    assert circ.dist(exact=True) == tw.dist(model, exact=True)
    assert circ.marginals(exact=True) == tw.marginals(model, exact=True)

    # Samples preserve nested list/tuple structure
    samps = circ.sample(5, seed=7)
    assert len(samps) == 5
    for s in samps:
        assert isinstance(s, list) and len(s) == 2 and isinstance(s[1], tuple)
        assert s[1][0] == 1  # b is forced to 1 by weight=[0, 1]

    # Sample as assignment dicts
    assigns = circ.sample(3, seed=7, as_assignments=True)
    assert all(set(a) == {"a", "b", "c"} for a in assigns)
    assert all(a["b"] == 1 for a in assigns)


def test_compiled_circuit_zero_choices_and_unsat():
    def const_ok():
        tw.require(True)
        tw.weight(7)
        return 42

    c_ok = tw.compile_circuit(const_ok, keep_output=True)
    assert c_ok.count() == 7
    assert c_ok.prob(exact=True) == Fraction(7)
    assert c_ok.dist(exact=True) == {42: Fraction(1)}
    assert c_ok.marginals(exact=True) == {}

    def const_unsat():
        tw.choose((0, 1), name="x")
        tw.require(False)
        return 1

    c_bad = tw.compile_circuit(const_unsat, keep_output=True)
    assert c_bad.count() == 0
    assert c_bad.prob(exact=True) == Fraction(0)
    assert c_bad.dist(exact=True) == {}
    assert c_bad.marginals(exact=True) == {}
    with pytest.raises(ValueError):
        c_bad.sample(1, seed=0)
    with pytest.raises(ValueError):
        c_bad.leakage()


def test_compiled_circuit_zero_weight_division_guard():
    def safe_div():
        x = tw.choose([0, 1, 2], weights=[0, 1, 1], name="x")
        return 10 // x

    circ = tw.compile_circuit(safe_div, keep_output=True)
    assert circ.dist(exact=True) == {10: Fraction(1, 2), 5: Fraction(1, 2)}


def test_compiled_circuit_sensitivity_what_if_and_leakage_sweep():
    # Binary reliability network: check exact Darwiche derivative dP/dp_i == P(E|e_i=1) - P(E|e_i=0)
    def bridge():
        e0 = tw.flip(Fraction(4, 5), name="e0")
        e1 = tw.flip(Fraction(3, 4), name="e1")
        e2 = tw.flip(Fraction(0, 1), name="e2")  # p=0 edge still has exact derivative!
        # Connected if (e0 and e1) or e2
        tw.require((e0 & e1) | e2)

    circ = tw.compile_circuit(bridge, keep_output=False)
    assert circ.stats.is_binary_bdd
    sens = circ.sensitivity(exact=True)
    assert sens.prob == Fraction(3, 5)
    for v in ("e0", "e1", "e2"):
        p1 = circ.what_if(v, 1, exact=True)
        p0 = circ.what_if(v, 0, exact=True)
        assert sens.binary_derivative[v] == p1 - p0
    # e0 has dP/dp = 3/4, e1 has dP/dp = 4/5, e2 has dP/dp = 1 - 3/5 = 2/5
    assert sens.binary_derivative == {
        "e0": Fraction(3, 4),
        "e1": Fraction(4, 5),
        "e2": Fraction(2, 5),
    }
    assert sens.top_influential(1)[0][0] == "e1"

    # Leakage sweep over multiple RNG biases using ONE compiled circuit!
    def masked_4bit(p_bias=Fraction(1, 2)):
        s = [tw.choose((0, 1), name=f"s_{i}") for i in range(4)]
        m = [tw.flip(p_bias, name=f"m_{i}") for i in range(4)]
        hw = tw.grid.sum_expr([sb ^ mb for sb, mb in zip(s, m)])
        return (tw.bits.to_int(s), hw)

    circ_lk = tw.compile_circuit(lambda: masked_4bit(Fraction(1, 2)), keep_output=True)
    for p in (Fraction(1, 2), Fraction(3, 4), Fraction(9, 10)):
        ov = {f"m_{i}": p for i in range(4)}
        got = circ_lk.leakage(param_overrides=ov)
        ref = tw.leakage(lambda p=p: masked_4bit(p))
        assert got.shannon_leakage == pytest.approx(ref.shannon_leakage, abs=1e-12)
        assert got.min_entropy_leakage == pytest.approx(ref.min_entropy_leakage, abs=1e-12)
        assert got.bayes_vulnerability == pytest.approx(ref.bayes_vulnerability, abs=1e-12)


def test_compiled_circuit_negative_weights_and_backend_wiring():
    def signed_model():
        a = tw.choose((0, 1), name="a")
        b = tw.choose((0, 1), name="b")
        with tw.when(a == b):
            tw.weight(-2)
        return a ^ b

    circ = tw.compile_circuit(signed_model, keep_output=True)
    assert circ.count() == tw.count(signed_model) == -2
    with pytest.raises(ValueError, match="nonnegative"):
        circ.prob(exact=True)
    with pytest.raises(ValueError, match="nonnegative"):
        circ.sample(1, seed=0)

    # Backend="circuit" dispatch & stats + invalid query rejection
    def simple():
        x = tw.choose((0, 1, 2), name="x")
        y = tw.flip(Fraction(1, 3), name="y")
        tw.require(x + y <= 2)
        return (x, y)

    c, st = tw.count(simple, backend="circuit", return_stats=True)
    assert c == tw.count(simple) and st.backend == "circuit"
    assert tw.prob(simple, exact=True, backend="circuit") == tw.prob(simple, exact=True)
    assert tw.dist(simple, exact=True, backend="circuit") == tw.dist(simple, exact=True)
    assert tw.marginals(simple, exact=True, backend="circuit") == tw.marginals(simple, exact=True)
    assert tw.leakage(simple, backend="circuit") == tw.leakage(simple)
    samps, st_s = tw.sample(simple, n=4, seed=1, backend="circuit", return_stats=True)
    assert len(samps) == 4 and st_s.backend == "circuit"
    assert "d-DNNF" in tw.explain(simple, query="prob", backend="circuit")

    with pytest.raises(ValueError):
        tw.gf(simple, backend="circuit")
    with pytest.raises(ValueError):
        tw.count(simple, backend="circuit", slicing="auto")


def test_compiled_circuit_frontier_guard():
    def wide():
        xs = [tw.choose((0, 1), name=f"x{i}") for i in range(8)]
        tw.require(tw.grid.sum_expr(xs) == 4)

    with pytest.raises(tw.FrontierTooWideError):
        tw.compile_circuit(wide, max_frontier_states=3)


# ---------------------------------------------------------------------------
# 2. Opt-In MPS / CT-bMPS & Rao-Blackwellized Hybrid Inference
# ---------------------------------------------------------------------------


def _ising_grid(rows: int, cols: int):
    def ising():
        g = [[tw.choose((-1, 1), name=f"s_{r}_{c}") for c in range(cols)] for r in range(rows)]
        for r in range(rows):
            for c in range(cols):
                tw.weight(tw.where(g[r][c] == 1, Fraction(6, 5), Fraction(4, 5)))
                if c + 1 < cols:
                    tw.weight(tw.where(g[r][c] == g[r][c + 1], Fraction(3, 2), Fraction(7, 10)))
                if r + 1 < rows:
                    tw.weight(tw.where(g[r][c] == g[r + 1][c], Fraction(3, 2), Fraction(7, 10)))
        return g[0][0] + g[rows - 1][cols - 1]

    return ising


def test_mps_exact_recovery_compression_and_theorem_2_1():
    model = _ising_grid(3, 3)
    exact_c = float(tw.count(model))
    exact_p = float(tw.prob(model, exact=True))
    exact_d = tw.dist(model)

    # Exact recovery when eps=0.0 and max_bond=None (Theorem 2.1 skips SVD!)
    r_c = tw.mps_count(model, eps=0.0, max_bond=None)
    r_p = tw.mps_prob(model, eps=0.0, max_bond=None)
    r_d = tw.mps_dist(model, eps=0.0, max_bond=None)
    assert r_c.method == "mps"
    assert r_c.svd_skipped_by_theorem_2_1 >= 1
    assert r_c.value == pytest.approx(exact_c, rel=1e-9)
    assert r_p.value == pytest.approx(exact_p, rel=1e-9)
    assert set(r_d.value) == set(exact_d)
    for k, v in exact_d.items():
        assert r_d.value[k] == pytest.approx(v, abs=1e-9)

    # Compressed bond dimension max_bond=2 stays bounded and accurate
    r_comp = tw.mps_count(model, eps=0.05, max_bond=2)
    assert r_comp.peak_bond_dim <= 2
    assert r_comp.svd_applied >= 1
    assert r_comp.value == pytest.approx(exact_c, rel=0.05)

    # Unified approx_* dispatch with method="mps"
    assert tw.approx_count(model, method="mps", eps=0.0, max_bond=None).value == pytest.approx(exact_c, rel=1e-9)
    assert tw.approx_prob(model, method="mps", eps=0.0, max_bond=None).value == pytest.approx(exact_p, rel=1e-9)
    assert tw.approx_dist(model, method="mps", eps=0.0, max_bond=None).value[2] == pytest.approx(exact_d[2], abs=1e-9)


def test_mps_unsat_and_large_scale_log_value():
    def unsat():
        a = tw.choose((0, 1), name="a")
        b = tw.choose((0, 1), name="b")
        tw.require(a == 1)
        tw.require(b == 1)
        tw.require(a + b == 0)

    r_bad = tw.mps_count(unsat, max_bond=4)
    assert r_bad.value == 0.0
    assert r_bad.log_value is None

    # 5x5 Ising grid: bounded bond=4 runs fast with polynomial entries and finite log_value
    model_5x5 = _ising_grid(5, 5)
    r5 = tw.mps_count(model_5x5, eps=0.05, max_bond=4)
    assert r5.peak_bond_dim <= 4
    assert r5.log_value is not None and math.isfinite(r5.log_value)
    assert r5.value > 0.0


def test_rao_blackwellized_zero_variance_exact_collapse():
    # Treewidth-1 chain: max_exact_treewidth=2 collapses ALL variables -> zero variance!
    def chain():
        xs = [tw.choose((0, 1, 2), name=f"x{i}") for i in range(6)]
        for i in range(5):
            tw.require(xs[i] != xs[i + 1])
        return xs[0] + xs[-1]

    cs = tw.select_exact_cutset(chain, max_exact_treewidth=2)
    assert cs.sampled_vars == ()
    assert len(cs.exact_vars) == 6
    assert cs.residual_treewidth <= 1

    exact_c = float(tw.count(chain))
    exact_p = float(tw.prob(chain, exact=True))
    exact_m = tw.marginals(chain)
    exact_d = tw.dist(chain)

    for fn in (tw.rb_importance_sample, tw.rb_smc):
        res = fn(chain, num_particles=16, max_exact_treewidth=2, seed=0, keep_output=True)
        assert res.std_error == 0.0
        assert res.count_estimate == pytest.approx(exact_c, rel=1e-12)
        assert res.prob_estimate == pytest.approx(exact_p, rel=1e-12)
        for v, md in exact_m.items():
            for val, pv in md.items():
                assert res.marginals[v][val] == pytest.approx(pv, abs=1e-12)
        assert res.dist is not None
        for k, pv in exact_d.items():
            assert res.dist[k] == pytest.approx(pv, abs=1e-12)

    g_res = tw.rb_collapsed_gibbs(chain, num_samples=10, burn_in=0, max_exact_treewidth=2, seed=0, keep_output=True)
    assert g_res.std_error == 0.0
    assert g_res.prob_estimate == pytest.approx(exact_p, rel=1e-12)


def test_rao_blackwellized_is_smc_and_collapsed_gibbs_accuracy():
    model = _ising_grid(3, 3)
    exact_p = float(tw.prob(model, exact=True))
    exact_m = tw.marginals(model)
    exact_d = tw.dist(model)

    cs = tw.select_exact_cutset(model, max_exact_treewidth=2)
    assert cs.original_treewidth >= 3
    assert cs.residual_treewidth <= 2
    assert len(cs.sampled_vars) >= 1 and len(cs.exact_vars) >= 5

    # Explicit sample_vars override
    cs_explicit = tw.select_exact_cutset(model, sample_vars=["s_1_1"])
    assert cs_explicit.sampled_vars == ("s_1_1",)
    assert cs_explicit.residual_treewidth <= 2

    # RB-IS
    r_is = tw.rb_importance_sample(model, num_particles=300, max_exact_treewidth=2, seed=123, keep_output=True)
    assert r_is.prob_estimate == pytest.approx(exact_p, rel=0.06)
    assert r_is.ess > 100.0
    assert r_is.dist is not None
    assert r_is.dist[2] == pytest.approx(exact_d[2], abs=0.05)

    # RB-SMC
    r_smc = tw.rb_smc(model, num_particles=300, max_exact_treewidth=2, seed=123, keep_output=True)
    assert r_smc.prob_estimate == pytest.approx(exact_p, rel=0.06)
    assert r_smc.marginals["s_1_1"][1] == pytest.approx(exact_m["s_1_1"][1], abs=0.05)

    # RB-Collapsed Gibbs
    r_gibbs = tw.rb_collapsed_gibbs(
        model, num_samples=250, burn_in=40, max_exact_treewidth=2, seed=123, keep_output=True
    )
    assert r_gibbs.num_samples == 250
    assert r_gibbs.marginals["s_1_1"][1] == pytest.approx(exact_m["s_1_1"][1], abs=0.06)
    assert r_gibbs.dist is not None
    assert r_gibbs.dist[2] == pytest.approx(exact_d[2], abs=0.06)

    # Unified approx_prob dispatch
    r_via = tw.approx_prob(model, method="rb_smc", num_particles=128, max_exact_treewidth=2, seed=5)
    assert r_via.prob_estimate == pytest.approx(exact_p, rel=0.1)


def test_rao_blackwellized_constrained_3sat_and_unsat():
    # Hard constraints with cutset + exact residual elimination
    def sat_small():
        xs = [tw.choose((0, 1), name=f"x{i}") for i in range(6)]
        tw.require((xs[0] + xs[1] + xs[2]) >= 1)
        tw.require(((1 - xs[0]) + xs[2] + xs[3]) >= 1)
        tw.require((xs[1] + (1 - xs[3]) + xs[4]) >= 1)
        tw.require((xs[2] + xs[4] + xs[5]) >= 1)
        tw.require(((1 - xs[1]) + (1 - xs[4]) + xs[5]) >= 1)
        tw.require((xs[0] + (1 - xs[2]) + (1 - xs[5])) >= 1)

    exact_c = float(tw.count(sat_small))
    r_smc = tw.rb_smc(sat_small, num_particles=300, max_exact_treewidth=2, seed=9)
    assert r_smc.count_estimate == pytest.approx(exact_c, rel=0.12)

    def unsat():
        a = tw.choose((0, 1), name="a")
        b = tw.choose((0, 1), name="b")
        tw.require(a == 1)
        tw.require(b == 1)
        tw.require(a + b == 0)

    assert tw.rb_importance_sample(unsat, num_particles=10, max_exact_treewidth=0, seed=0).prob_estimate == 0.0
    assert tw.rb_smc(unsat, num_particles=10, max_exact_treewidth=0, seed=0).prob_estimate == 0.0
    assert tw.rb_collapsed_gibbs(unsat, num_samples=10, max_exact_treewidth=0, seed=0).num_samples == 0


# ---------------------------------------------------------------------------
# 3. Continuous Benchmark Suite & External Solver Adapters
# ---------------------------------------------------------------------------


def test_benchmark_suite_reference_exporters_and_cli(tmp_path):
    from benchmarks.solvers import (
        detect_external_solvers,
        export_3sat_dice,
        export_3sat_dimacs,
        run_dice_3sat,
        run_ortools_cpsat_3sat,
        run_sharpsat_or_d4,
    )
    from benchmarks.suite import main as suite_main
    from benchmarks.suite import run_reference_verification

    # Independent reference check across all 5 exact backends
    ref = run_reference_verification(num_models=5)
    assert ref["all_exact_agreement"] is True
    assert ref["models_checked"] == 5

    # Standard format exporters
    clauses = [((0, False), (1, True), (2, False)), ((0, True), (1, False), (2, True))]
    dimacs = export_3sat_dimacs(3, clauses)
    assert dimacs.startswith("p cnf 3 2\n")
    assert "1 -2 3 0" in dimacs
    dice_src = export_3sat_dice(3, clauses)
    assert "let x0 = flip 0.5 in" in dice_src
    assert "observe (x0 || !x1 || x2)" in dice_src

    # External solver adapters fail cleanly as NOT_INSTALLED or succeed as OK
    det = detect_external_solvers()
    assert "ortools_cpsat" in det and "d4" in det and "cotengra" in det and "dice" in det
    for res in (
        run_ortools_cpsat_3sat("tiny", 3, clauses, timeout=2.0),
        run_sharpsat_or_d4("tiny", 3, clauses, solver_name="d4", timeout=2.0),
        run_dice_3sat("tiny", 3, clauses, timeout=2.0),
    ):
        assert res.status in ("OK", "NOT_INSTALLED")

    # End-to-end JSON report via CLI
    json_out = tmp_path / "bench.json"
    suite_main(["--group", "reference", "--json", str(json_out)])
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["reference"]["all_exact_agreement"] is True
