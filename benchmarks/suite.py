"""Continuous honest benchmark runner for Twofoil (Phase 4).

Tracks:
- Planning time & execution time (median of repeats, separate from RSS).
- Estimated cut width / treewidth vs. **peak actual frontier entries** (explicitly distinct).
- Total expanded states and total merged states.
- Whole-process peak RSS measured in a separate fresh subprocess.
- Exact agreement across backends (`frontier` Python/Rust, `tree`, `factored`, `dense`, `circuit`)
  and an independent exhaustive reference interpreter on small models.
- Knowledge-compilation (`CompiledCircuit`) compile-once / repeated-query amortization.
- Opt-in approximate (`mps`, `rb_is`, `rb_smc`, `rb_collapsed_gibbs`) accuracy vs exact ground truth.
- `hard/` brickwall pre-flight diagnostics, treewidth/memory walls, and optional external solvers
  (OR-Tools CP-SAT, SharpSAT-TD, d4, cotengra, Dice).

Usage:
    .venv/bin/python -m benchmarks.suite --group all --repeats 3 --measure-rss
    .venv/bin/python -m benchmarks.suite --group examples --json benchmarks/results.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import resource
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import twofoil as tw
from benchmarks.models import (
    BenchmarkCase,
    get_hard_brickwalls,
    get_standard_benchmarks,
    make_grid_reliability,
    make_hard_3sat,
    make_ising_grid,
    make_minesweeper_4x5,
    make_side_channel_leakage,
    reference_enumerate,
)
from benchmarks.solvers import (
    ExternalSolverResult,
    detect_external_solvers,
    run_cotengra_plan,
    run_dice_3sat,
    run_ortools_cpsat_3sat,
    run_sharpsat_or_d4,
)


@dataclass
class ExactBenchmarkRecord:
    name: str
    group: str
    query: str
    backend_selected: str
    execution_engine: str
    status: str
    planning_time_ms: float
    execution_time_ms: float
    estimated_cut_bits: float | None
    peak_actual_frontier_states: int | None
    total_expanded_states: int | None
    total_merged_states: int | None
    peak_rss_mib: float | None
    exact_agreement: bool | None
    answer_preview: str


@dataclass
class CircuitAmortizationRecord:
    name: str
    num_variables: int
    circuit_nodes: int
    circuit_edges: int
    compression_ratio: float
    compile_time_ms: float
    repeated_queries: int
    circuit_per_query_ms: float
    dp_per_query_ms: float
    amortized_speedup: float
    exact_agreement: bool


@dataclass
class ApproxBenchmarkRecord:
    name: str
    method: str
    params: str
    exact_value: float
    approx_value: float
    relative_error: float
    time_ms: float
    diagnostics: str


def _current_peak_rss_mib() -> float:
    if sys.platform == "linux":
        try:
            with open("/proc/self/status", encoding="ascii") as fh:
                for line in fh:
                    if line.startswith("VmHWM:"):
                        return int(line.split()[1]) / 1024.0
        except OSError:
            pass
    # Fallback: ru_maxrss (KiB on Linux, bytes on macOS)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def _measure_rss_subprocess(case_name: str, backend: str = "auto", timeout: float = 30.0) -> float | None:
    """Measure whole-process peak RSS in a fresh interpreter (separate from timing)."""
    cmd = [
        sys.executable,
        "-m",
        "benchmarks.suite",
        "--_rss-case",
        case_name,
        "--_rss-backend",
        backend,
    ]
    try:
        out = subprocess.check_output(cmd, text=True, timeout=timeout, stderr=subprocess.DEVNULL)
        return float(out.strip().splitlines()[-1])
    except Exception:
        return None


def _run_query_once(case: BenchmarkCase, backend: str = "auto"):
    fn = case.builder()
    q = case.query
    if q == "count":
        return tw.count(fn, backend=backend, return_stats=True)
    if q == "prob":
        return tw.prob(fn, exact=case.exact, backend=backend, return_stats=True)
    if q == "dist":
        return tw.dist(fn, exact=case.exact, backend=backend, return_stats=True)
    if q == "marginals":
        return tw.marginals(fn, exact=case.exact, backend=backend, return_stats=True)
    if q == "gf":
        return tw.gf(fn, backend=backend, return_stats=True)
    if q == "leakage":
        t0 = time.perf_counter()
        rep = tw.leakage(fn, backend=backend)
        dt = time.perf_counter() - t0
        st = tw.ExecutionStats(
            query="leakage",
            program_name=case.name,
            backend=backend,
            planning_time_s=0.0,
            execution_time_s=dt,
            peak_frontier_states=0,
            total_expanded_states=0,
            total_merged_states=0,
            num_steps=0,
        )
        return rep, st
    raise ValueError(f"Unsupported query {q!r}")


def _preview(ans: Any) -> str:
    if isinstance(ans, int):
        s = f"{ans:,}"
        return s if len(s) <= 28 else f"{s[:12]}...({len(str(ans))} digits)"
    if isinstance(ans, Fraction):
        return f"{float(ans):.8f} (den {ans.denominator.bit_length()}b)"
    if isinstance(ans, dict):
        return f"{len(ans)} entries"
    if hasattr(ans, "shannon_leakage"):
        return f"I={ans.shannon_leakage:.4f}b, minH={ans.min_entropy_leakage:.4f}b"
    if hasattr(ans, "eval"):
        return f"Poly({len(ans.terms)} terms)"
    return str(ans)[:32]


def run_exact_benchmarks(
    cases: list[BenchmarkCase],
    *,
    repeats: int = 3,
    measure_rss: bool = False,
) -> list[ExactBenchmarkRecord]:
    records: list[ExactBenchmarkRecord] = []
    for case in cases:
        fn = case.builder()
        est_bits: float | None = None
        try:
            pl = tw.plan(fn, keep_output=(case.query in ("dist", "leakage")))
            est_bits = round(pl.peak_cut_bits, 2)
        except Exception:
            est_bits = None

        plan_times: list[float] = []
        exec_times: list[float] = []
        last_ans: Any = None
        last_stats: tw.ExecutionStats | None = None
        for _ in range(repeats):
            ans, stats = _run_query_once(case, backend=case.backend)
            plan_times.append(stats.planning_time_s * 1000.0)
            exec_times.append(stats.execution_time_s * 1000.0)
            last_ans = ans
            last_stats = stats

        # Cross-check exact agreement against expected answer and/or Python frontier fallback
        agree: bool | None = None
        if case.expected_answer is not None:
            agree = (last_ans == case.expected_answer)
        elif case.query in ("count", "prob", "marginals") and tw.native_available():
            try:
                with tw.use_native(False):
                    ref_ans, _ = _run_query_once(case, backend="auto")
                agree = (last_ans == ref_ans)
            except Exception:
                agree = None

        rss_mib = _measure_rss_subprocess(case.name, case.backend) if measure_rss else None
        assert last_stats is not None
        records.append(
            ExactBenchmarkRecord(
                name=case.name,
                group=case.group,
                query=case.query,
                backend_selected=last_stats.backend,
                execution_engine=last_stats.execution_engine,
                status="SOLVED",
                planning_time_ms=round(statistics.median(plan_times), 3),
                execution_time_ms=round(statistics.median(exec_times), 3),
                estimated_cut_bits=est_bits,
                peak_actual_frontier_states=last_stats.peak_frontier_states,
                total_expanded_states=last_stats.total_expanded_states,
                total_merged_states=last_stats.total_merged_states,
                peak_rss_mib=round(rss_mib, 2) if rss_mib is not None else None,
                exact_agreement=agree,
                answer_preview=_preview(last_ans),
            )
        )
    return records


def run_reference_verification(num_models: int = 20) -> dict[str, Any]:
    """Verify exact agreement across all exact backends vs exhaustive reference interpreter."""
    checked = 0
    all_ok = True
    failures: list[str] = []

    for seed in range(num_models):
        rng = random.Random(1000 + seed)
        dom_sz = rng.choice((2, 3))
        n_vars = rng.randint(2, 4)

        def _build(r=rng, d=dom_sz, n=n_vars):
            xs = []
            for i in range(n):
                wts = None
                if r.randrange(3) == 0:
                    wts = [r.randint(1, 3) for _ in range(d)]
                xs.append(tw.choose(range(d), weights=wts, name=f"x{i}"))
            for _ in range(r.randint(1, 3)):
                a, b = r.sample(xs, 2)
                t = r.randrange(d)
                if r.randrange(2) == 0:
                    tw.require((a + b) % d == t)
                else:
                    tw.require(a <= b + t)
            if r.randrange(3) == 0:
                with tw.when(xs[0] == 0):
                    tw.weight(Fraction(3, 2))
            return xs[0] + xs[-1]

        traced = tw.trace(_build)
        ref_count, ref_prob, ref_dist = reference_enumerate(traced)

        for b in ("frontier", "tree", "factored", "dense", "circuit"):
            c_val = tw.count(traced, backend=b)
            p_val = tw.prob(traced, exact=True, backend=b)
            d_val = tw.dist(traced, exact=True, backend=b)
            if Fraction(c_val) != ref_count or p_val != ref_prob or d_val != ref_dist:
                all_ok = False
                failures.append(f"seed={seed} backend={b}")
        checked += 1

    return {
        "models_checked": checked,
        "backends_verified": ["frontier", "tree", "factored", "dense", "circuit"],
        "all_exact_agreement": all_ok,
        "failures": failures,
    }


def run_circuit_amortization_benchmarks(n_queries: int = 12) -> list[CircuitAmortizationRecord]:
    """Compare compile-once `CompiledCircuit` vs re-running DP across repeated queries."""
    results: list[CircuitAmortizationRecord] = []

    # 1. Minesweeper 4x5: repeated evidence-conditioned marginals
    ms_fn = make_minesweeper_4x5()
    circ_ms = tw.compile_circuit(ms_fn, keep_output=False)
    base_m = tw.marginals(ms_fn, exact=True)
    agree_ms = (circ_ms.marginals(exact=True) == base_m)
    t0 = time.perf_counter()
    for i in range(n_queries):
        _ = circ_ms.marginals(exact=True)
        _ = circ_ms.sensitivity(exact=True)
    circ_q_ms = ((time.perf_counter() - t0) / n_queries) * 1000.0
    t1 = time.perf_counter()
    for _ in range(3):
        _ = tw.marginals(ms_fn, exact=True)
    dp_q_ms = ((time.perf_counter() - t1) / 3) * 1000.0
    results.append(
        CircuitAmortizationRecord(
            name="minesweeper_4x5 (marginals+sensitivity)",
            num_variables=circ_ms.stats.num_variables,
            circuit_nodes=circ_ms.stats.num_nodes,
            circuit_edges=circ_ms.stats.num_edges,
            compression_ratio=round(circ_ms.stats.compression_ratio, 2),
            compile_time_ms=round(circ_ms.stats.compilation_time_s * 1000.0, 2),
            repeated_queries=n_queries,
            circuit_per_query_ms=round(circ_q_ms, 3),
            dp_per_query_ms=round(dp_q_ms, 3),
            amortized_speedup=round(dp_q_ms / max(circ_q_ms, 1e-6), 2),
            exact_agreement=agree_ms,
        )
    )

    # 2. Side-channel leakage (8-bit biased Boolean masking): sweep across 12 RNG biases!
    biases = [Fraction(50 + 4 * k, 100) for k in range(n_queries)]
    leak_fn = make_side_channel_leakage(8, biases[0])
    circ_lk = tw.compile_circuit(leak_fn, keep_output=True)
    ref_lk = tw.leakage(make_side_channel_leakage(8, biases[-1]))
    ov_last = {f"m_{i}": biases[-1] for i in range(8)}
    circ_lk_last = circ_lk.leakage(param_overrides=ov_last)
    agree_lk = abs(circ_lk_last.shannon_leakage - ref_lk.shannon_leakage) < 1e-12
    t0 = time.perf_counter()
    for b in biases:
        _ = circ_lk.leakage(param_overrides={f"m_{i}": b for i in range(8)})
    circ_lk_ms = ((time.perf_counter() - t0) / n_queries) * 1000.0
    t1 = time.perf_counter()
    for b in biases[:3]:
        _ = tw.leakage(make_side_channel_leakage(8, b))
    dp_lk_ms = ((time.perf_counter() - t1) / 3) * 1000.0
    results.append(
        CircuitAmortizationRecord(
            name="side_channel_8bit (bias sweep)",
            num_variables=circ_lk.stats.num_variables,
            circuit_nodes=circ_lk.stats.num_nodes,
            circuit_edges=circ_lk.stats.num_edges,
            compression_ratio=round(circ_lk.stats.compression_ratio, 2),
            compile_time_ms=round(circ_lk.stats.compilation_time_s * 1000.0, 2),
            repeated_queries=n_queries,
            circuit_per_query_ms=round(circ_lk_ms, 3),
            dp_per_query_ms=round(dp_lk_ms, 3),
            amortized_speedup=round(dp_lk_ms / max(circ_lk_ms, 1e-6), 2),
            exact_agreement=agree_lk,
        )
    )

    # 3. 4x6 Grid Reliability: single-pass sensitivity across all 38 links!
    rel_fn = make_grid_reliability(4, 6)
    circ_rel = tw.compile_circuit(rel_fn, keep_output=False)
    ref_p = tw.prob(rel_fn, exact=True)
    agree_rel = (circ_rel.prob(exact=True) == ref_p)
    t0 = time.perf_counter()
    for _ in range(n_queries):
        _ = circ_rel.sensitivity(exact=False)
    circ_rel_ms = ((time.perf_counter() - t0) / n_queries) * 1000.0
    t1 = time.perf_counter()
    for _ in range(3):
        _ = tw.prob(rel_fn, exact=True)
    dp_rel_ms = ((time.perf_counter() - t1) / 3) * 1000.0
    results.append(
        CircuitAmortizationRecord(
            name="grid_reliability_4x6 (all-38-link sensitivity)",
            num_variables=circ_rel.stats.num_variables,
            circuit_nodes=circ_rel.stats.num_nodes,
            circuit_edges=circ_rel.stats.num_edges,
            compression_ratio=round(circ_rel.stats.compression_ratio, 2),
            compile_time_ms=round(circ_rel.stats.compilation_time_s * 1000.0, 2),
            repeated_queries=n_queries,
            circuit_per_query_ms=round(circ_rel_ms, 3),
            dp_per_query_ms=round(dp_rel_ms, 3),
            amortized_speedup=round(dp_rel_ms / max(circ_rel_ms, 1e-6), 2),
            exact_agreement=agree_rel,
        )
    )
    return results


def run_approx_benchmarks() -> list[ApproxBenchmarkRecord]:
    """Benchmark opt-in MPS and Rao-Blackwellized inference against exact ground truth."""
    records: list[ApproxBenchmarkRecord] = []

    ising_fn = make_ising_grid(4, 4)
    exact_p = float(tw.prob(ising_fn, exact=True))

    for chi in (2, 4, 8):
        r = tw.mps_prob(ising_fn, eps=0.05, max_bond=chi)
        rel = abs(float(r.value) - exact_p) / exact_p
        records.append(
            ApproxBenchmarkRecord(
                name="ising_4x4",
                method="mps",
                params=f"max_bond={chi}, eps=0.05",
                exact_value=exact_p,
                approx_value=float(r.value),
                relative_error=rel,
                time_ms=round(r.execution_time_s * 1000.0, 2),
                diagnostics=f"peak_bond={r.peak_bond_dim}, mps_entries={r.peak_mps_entries}, svd_applied={r.svd_applied}",
            )
        )

    r_is = tw.rb_importance_sample(ising_fn, num_particles=256, max_exact_treewidth=2, seed=0)
    assert r_is.prob_estimate is not None
    records.append(
        ApproxBenchmarkRecord(
            name="ising_4x4",
            method="rb_is",
            params="N=256, max_tw=2",
            exact_value=exact_p,
            approx_value=r_is.prob_estimate,
            relative_error=abs(r_is.prob_estimate - exact_p) / exact_p,
            time_ms=round(r_is.execution_time_s * 1000.0, 2),
            diagnostics=f"cutset={len(r_is.cutset.sampled_vars)}/{len(r_is.cutset.sampled_vars)+len(r_is.cutset.exact_vars)}, ESS={r_is.ess:.1f}, SE={r_is.std_error:.4f}",
        )
    )

    r_smc = tw.rb_smc(ising_fn, num_particles=256, max_exact_treewidth=2, seed=0)
    assert r_smc.prob_estimate is not None
    records.append(
        ApproxBenchmarkRecord(
            name="ising_4x4",
            method="rb_smc",
            params="N=256, max_tw=2",
            exact_value=exact_p,
            approx_value=r_smc.prob_estimate,
            relative_error=abs(r_smc.prob_estimate - exact_p) / exact_p,
            time_ms=round(r_smc.execution_time_s * 1000.0, 2),
            diagnostics=f"cutset={len(r_smc.cutset.sampled_vars)}/{len(r_smc.cutset.sampled_vars)+len(r_smc.cutset.exact_vars)}, ESS={r_smc.ess:.1f}, SE={r_smc.std_error:.4f}",
        )
    )

    # Planted 16-variable 3-SAT: exact count vs RB-SMC & MPS
    sat16_fn, _ = make_hard_3sat(16, planted=True)
    exact_sat = float(tw.count(sat16_fn))
    r_sat_smc = tw.rb_smc(sat16_fn, num_particles=256, max_exact_treewidth=4, seed=7)
    assert r_sat_smc.count_estimate is not None
    records.append(
        ApproxBenchmarkRecord(
            name="3sat_16_planted",
            method="rb_smc",
            params="N=256, max_tw=4",
            exact_value=exact_sat,
            approx_value=r_sat_smc.count_estimate,
            relative_error=abs(r_sat_smc.count_estimate - exact_sat) / max(exact_sat, 1.0),
            time_ms=round(r_sat_smc.execution_time_s * 1000.0, 2),
            diagnostics=f"cutset={len(r_sat_smc.cutset.sampled_vars)}/16, res_tw={r_sat_smc.cutset.residual_treewidth}, nonzero={r_sat_smc.num_nonzero_particles}/256",
        )
    )
    return records


def run_hard_brickwall_diagnostics() -> list[dict[str, Any]]:
    """Run safe pre-flight planning diagnostics on all 4 `hard/` brickwalls (no OOM)."""
    rows: list[dict[str, Any]] = []
    for case in get_hard_brickwalls():
        t0 = time.perf_counter()
        fn = case.builder()
        pl = tw.plan(fn, keep_output=False)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        tw_est = pl.tree_plan.treewidth if pl.tree_plan is not None else None
        rows.append({
            "name": case.name,
            "query": case.query,
            "selected_backend": pl.selected_backend,
            "selected_planner": pl.selected_planner,
            "planning_time_ms": round(dt_ms, 2),
            "peak_live_vars": pl.peak_live_vars,
            "estimated_cut_bits": round(pl.peak_cut_bits, 2),
            "total_work_bits": round(pl.total_work_bits, 2),
            "estimated_ram_mib": round(pl.estimate_memory_mb(), 2) if pl.peak_cut_bits < 45 else ">>1 TiB",
            "treewidth": tw_est,
            "exceeds_default_guard": pl.peak_cut_bits > math.log2(tw.DEFAULT_MAX_FRONTIER_STATES),
        })
    return rows


def run_external_solver_comparisons(*, timeout: float = 10.0) -> list[ExternalSolverResult]:
    """Run installed external solvers (OR-Tools CP-SAT, SharpSAT-TD, d4, cotengra, Dice)."""
    results: list[ExternalSolverResult] = []
    sat16_fn, sat16_clauses = make_hard_3sat(16, planted=True)
    sat100_fn, sat100_clauses = make_hard_3sat(100, planted=False)
    ising_fn = make_ising_grid(4, 4)

    results.append(run_ortools_cpsat_3sat("3sat_16_planted", 16, sat16_clauses, timeout=timeout, count_solutions=True))
    results.append(run_ortools_cpsat_3sat("hard_02_random_3sat_100", 100, sat100_clauses, timeout=timeout, count_solutions=False))
    results.append(run_sharpsat_or_d4("3sat_16_planted", 16, sat16_clauses, solver_name="d4", timeout=timeout))
    results.append(run_sharpsat_or_d4("hard_02_random_3sat_100", 100, sat100_clauses, solver_name="sharpSAT-TD", timeout=timeout))
    results.append(run_cotengra_plan("ising_4x4", ising_fn))
    results.append(run_dice_3sat("3sat_16_planted", 16, sat16_clauses, timeout=timeout))
    return results


def _print_summary(report: dict[str, Any]) -> None:
    env = report["environment"]
    print("=" * 100)
    print(
        f"Twofoil Continuous Benchmark Suite | Python {env['python']} | "
        f"{env['platform']} | Native Rust: {env['native_enabled']}"
    )
    print("=" * 100)

    if "reference" in report:
        ref = report["reference"]
        print(
            f"\n[Reference Verification] {ref['models_checked']} models x "
            f"{len(ref['backends_verified'])} backends ({', '.join(ref['backends_verified'])}) -> "
            f"{'ALL EXACT' if ref['all_exact_agreement'] else 'FAILURES: ' + str(ref['failures'])}"
        )

    if "examples" in report:
        print("\n[Standard Examples & Scaled Models]")
        print(
            f"{'Benchmark':<28} {'Backend':<11} {'Engine':<13} {'Plan(ms)':>9} {'Exec(ms)':>9} "
            f"{'EstBits':>8} {'PeakStates':>11} {'Expanded':>11} {'Merged':>10} {'RSS(MiB)':>9} {'Exact':>6}"
        )
        print("-" * 136)
        for r in report["examples"]:
            rss_s = f"{r['peak_rss_mib']:.1f}" if r["peak_rss_mib"] is not None else "-"
            est_s = f"{r['estimated_cut_bits']:.1f}" if r["estimated_cut_bits"] is not None else "-"
            ag_s = "OK" if r["exact_agreement"] is True else ("FAIL" if r["exact_agreement"] is False else "-")
            print(
                f"{r['name']:<28} {r['backend_selected']:<11} {r['execution_engine']:<13} "
                f"{r['planning_time_ms']:>9.2f} {r['execution_time_ms']:>9.2f} "
                f"{est_s:>8} {r['peak_actual_frontier_states']:>11,} "
                f"{r['total_expanded_states']:>11,} {r['total_merged_states']:>10,} {rss_s:>9} {ag_s:>6}"
            )

    if "circuit" in report:
        print("\n[Knowledge Compilation (CompiledCircuit) Repeated-Query Amortization]")
        print(
            f"{'Benchmark':<46} {'Nodes':>7} {'Edges':>7} {'Comp(ms)':>9} "
            f"{'KC/q(ms)':>9} {'DP/q(ms)':>9} {'Speedup':>8} {'Exact':>6}"
        )
        print("-" * 108)
        for r in report["circuit"]:
            print(
                f"{r['name']:<46} {r['circuit_nodes']:>7,} {r['circuit_edges']:>7,} "
                f"{r['compile_time_ms']:>9.2f} {r['circuit_per_query_ms']:>9.3f} "
                f"{r['dp_per_query_ms']:>9.3f} {r['amortized_speedup']:>7.1f}x "
                f"{'OK' if r['exact_agreement'] else 'FAIL':>6}"
            )

    if "approx" in report:
        print("\n[Opt-In Approximate Backends vs Exact Ground Truth]")
        print(
            f"{'Benchmark':<18} {'Method':<9} {'Params':<20} {'RelErr':>9} {'Time(ms)':>9}  Diagnostics"
        )
        print("-" * 108)
        for r in report["approx"]:
            print(
                f"{r['name']:<18} {r['method']:<9} {r['params']:<20} "
                f"{r['relative_error'] * 100:>8.3f}% {r['time_ms']:>9.2f}  {r['diagnostics']}"
            )

    if "hard" in report:
        print("\n[hard/ Brickwalls — Honest Pre-Flight Cut Width & Memory Limits]")
        print(
            f"{'Brickwall':<34} {'Backend':<10} {'Planner':<14} {'Plan(ms)':>9} "
            f"{'LiveVars':>8} {'EstBits':>8} {'WorkBits':>9} {'EstRAM':>12}"
        )
        print("-" * 112)
        for r in report["hard"]:
            ram_s = f"{r['estimated_ram_mib']} MiB" if isinstance(r["estimated_ram_mib"], (int, float)) else str(r["estimated_ram_mib"])
            print(
                f"{r['name']:<34} {r['selected_backend']:<10} {r['selected_planner']:<14} "
                f"{r['planning_time_ms']:>9.1f} {r['peak_live_vars']:>8} "
                f"{r['estimated_cut_bits']:>8.1f} {r['total_work_bits']:>9.1f} {ram_s:>12}"
            )

    if "external_solvers" in report:
        print("\n[External Solvers (Honest Availability & Comparison)]")
        print(f"{'Solver':<18} {'Benchmark':<26} {'Status':<14} {'Time(ms)':>9}  Notes / Answer")
        print("-" * 100)
        for r in report["external_solvers"]:
            tm = f"{r['time_ms']:.2f}" if r["time_ms"] is not None else "-"
            tail = str(r["answer"]) if r["answer"] is not None else r["notes"]
            print(f"{r['solver']:<18} {r['benchmark']:<26} {r['status']:<14} {tm:>9}  {tail}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Twofoil continuous honest benchmark suite")
    parser.add_argument(
        "--group",
        choices=("all", "examples", "circuit", "approx", "hard", "reference", "solvers"),
        default="all",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--measure-rss", action="store_true", help="Measure peak RSS in separate subprocesses")
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--json", type=str, default=None, help="Write structured JSON report to path")
    # Internal flag used by fresh-subprocess RSS measurements
    parser.add_argument("--_rss-case", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_rss-backend", type=str, default="auto", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args._rss_case is not None:
        all_cases = {c.name: c for c in get_standard_benchmarks()}
        case = all_cases[args._rss_case]
        _run_query_once(case, backend=args._rss_backend)
        print(f"{_current_peak_rss_mib():.4f}")
        return

    report: dict[str, Any] = {
        "environment": {
            "python": platform.python_version(),
            "platform": f"{platform.system()} {platform.machine()}",
            "native_available": tw.native_available(),
            "native_enabled": tw.is_native_enabled(),
            "external_solvers": detect_external_solvers(),
        }
    }

    g = args.group
    if g in ("all", "reference"):
        report["reference"] = run_reference_verification(num_models=20)
    if g in ("all", "examples"):
        report["examples"] = [
            asdict(r)
            for r in run_exact_benchmarks(
                get_standard_benchmarks(),
                repeats=args.repeats,
                measure_rss=args.measure_rss,
            )
        ]
    if g in ("all", "circuit"):
        report["circuit"] = [asdict(r) for r in run_circuit_amortization_benchmarks()]
    if g in ("all", "approx"):
        report["approx"] = [asdict(r) for r in run_approx_benchmarks()]
    if g in ("all", "hard"):
        report["hard"] = run_hard_brickwall_diagnostics()
    if g in ("all", "solvers"):
        report["external_solvers"] = [
            asdict(r) for r in run_external_solver_comparisons(timeout=args.timeout)
        ]

    _print_summary(report)

    if args.json:
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nWrote JSON report to {out_path}")


if __name__ == "__main__":
    main()
