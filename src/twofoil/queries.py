"""Public exact queries on traced programs, `@tw.model` objects, and model functions."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, Literal

from twofoil.compiler import (
    CompiledPlan,
    _estimate_all_node_bits,
    _is_known_int_node,
    compile_program,
)
from twofoil.distribution import (
    Distribution,
    has_dict_structure,
    reconstruct_hashable_output,
)
from twofoil.engine import (
    DEFAULT_MAX_FRONTIER_STATES,
    BestResult,
    CombinatorialRanker,
    ExecutionStats,
    _NonNegIntSemiring,
    _prepare_scaled_int_masses,
    _StatsTracker,
    build_ranker,
    check_plan_budget,
    count_blocks,
    count_bound,
    repeated_blocks,
    resolve_frontier_limit,
    run_crt_count,
    run_expectimax,
    run_forward,
    run_marginals,
    run_ntt_fastpath_dist,
    run_sample,
    run_sensitivity,
)
from twofoil.forest import (
    contract_forest,
    dist_forest,
    marginals_forest,
    plan_forest,
    prob_forest,
    sample_forest,
)
from twofoil.graph import (
    diagnose_graph_constraint,
    matrix_tree_count,
    matrix_tree_marginals,
    matrix_tree_prob,
    plan_matrix_tree,
)
from twofoil.ir import Node, ProgramBuilder, ScanSpec, TracedProgram, _ACTIVE_BUILDER, _extract_output, rebuild_symbolic_output, trace
from twofoil.model import Model, extend_given, extend_select, unweighted_program
from twofoil.semirings import (
    BivariateDual,
    BivariateDualSemiring,
    Dual,
    DualSemiring,
    FloatSemiring,
    ModPSemiring,
    Poly,
    PolySemiring,
    ProbabilitySemiring,
)

Program = Callable[[], Any] | TracedProgram | Model
_UNSET = object()


def _compile_cached(
    traced: TracedProgram,
    *,
    keep_output: bool = True,
    keep_assignments: bool = False,
    use_abelian_pass: bool = True,
    use_geometric_planner: bool = True,
    planner: str = "auto",
    _plan_cache: dict[tuple[Any, ...], CompiledPlan] | None = None,
) -> CompiledPlan:
    if _plan_cache is not None:
        key = (
            keep_output,
            keep_assignments,
            use_abelian_pass,
            use_geometric_planner,
            planner,
        )
        cached = _plan_cache.get(key)
        if cached is not None:
            return cached
        compiled = compile_program(
            traced,
            keep_output=keep_output,
            keep_assignments=keep_assignments,
            use_abelian_pass=use_abelian_pass,
            use_geometric_planner=use_geometric_planner,
            planner=planner,
        )
        _plan_cache[key] = compiled
        return compiled
    return compile_program(
        traced,
        keep_output=keep_output,
        keep_assignments=keep_assignments,
        use_abelian_pass=use_abelian_pass,
        use_geometric_planner=use_geometric_planner,
        planner=planner,
    )


def _wrap_dist(
    raw: Mapping[Any, Fraction | float],
    output_structure: Any,
    *,
    exact: bool,
) -> Distribution:
    if isinstance(raw, Distribution):
        return raw
    if not raw:
        return Distribution({}, exact=exact)
    if has_dict_structure(output_structure):
        reconstructed = {
            reconstruct_hashable_output(output_structure, k): v
            for k, v in raw.items()
        }
        return Distribution(reconstructed, exact=exact)
    return Distribution(raw, exact=exact)


def _wrap_marginals(
    raw: Mapping[str, Mapping[Any, Fraction | float]],
    *,
    exact: bool,
) -> dict[str, Distribution]:
    return {
        name: (d if isinstance(d, Distribution) else Distribution(d, exact=exact))
        for name, d in raw.items()
    }


def plan(
    prog: Program,
    *,
    keep_output: bool = True,
    planner: str = "auto",
    _plan_cache: dict[tuple[Any, ...], CompiledPlan] | None = None,
) -> CompiledPlan:
    """Compile a program and return its frontier-DP schedule and diagnostics.

    Supported ``planner`` modes: ``"auto"`` (default: compares trace, greedy
    frontier, and min-fill orders), ``"greedy"``, ``"min_fill"``, ``"trace"`` / ``"none"``.
    """
    traced = trace(prog)
    return _compile_cached(
        traced,
        keep_output=keep_output,
        planner=planner,
        _plan_cache=_plan_cache,
    )


def _scan_body_has_weights(prog: TracedProgram) -> bool:
    if prog.weights:
        return True
    return any(_scan_body_has_weights(n.data.body_prog) for n in prog.nodes if n.op == "SCAN")


def _should_use_float_scan(compiled: CompiledPlan) -> bool:
    """Use IEEE-754 float M^n when `exact=False`, horizon is huge, and transitions are substochastic."""
    if not compiled.has_scans:
        return False
    if any(s.kind == "WEIGHT" for s in compiled.steps):
        return False
    max_steps = 0
    has_nontrivial_prior = False
    for step in compiled.steps:
        if step.kind == "SCAN":
            spec: ScanSpec = step.node.data
            if _scan_body_has_weights(spec.body_prog):
                return False
            if spec.steps > max_steps:
                max_steps = spec.steps
            if spec.step_prior_denom != 1 or any(
                nd.op == "CHOOSE"
                and nd.data[1] is not None
                and any(
                    isinstance(w, (Fraction, float))
                    and not (isinstance(w, Fraction) and w.denominator == 1)
                    for w in nd.data[1]
                )
                for nd in spec.body_prog.nodes
            ):
                has_nontrivial_prior = True
    return max_steps > 4096 and has_nontrivial_prior


def _path_size(n: int) -> str:
    if n < 10**18:
        return f"{n:,}"
    exponent = int(math.log10(n))
    return f"~{n / 10**exponent:.3g} × 10^{exponent}"


def _repeated_blocks_eligible(
    compiled: CompiledPlan,
    blocks: list[tuple[Any, Any]],
    *,
    max_transition_bits: float = 10.0,
) -> bool:
    """Check whether linear repeated blocks have a compact transition table."""
    if compiled.peak_cut_bits > 12.0:
        return False
    node_bits = _estimate_all_node_bits(compiled.nodes)
    for step, block in blocks:
        live_in_bits = sum(node_bits.get(v, 2.0) for v in step.live_in)
        action_bits = math.log2(max(1, len(block.actions)))
        if live_in_bits + action_bits > max_transition_bits + 1e-9:
            return False
    return True


def _count_sweep(
    prog: TracedProgram,
    *,
    planner: str = "auto",
    _plan_cache: dict[tuple[Any, ...], CompiledPlan] | None = None,
):
    if (
        planner == "auto"
        and len(prog.requires) >= 2
        and not prog.weights
        and sum(n.op == "CHOOSE" for n in prog.nodes) >= 2
    ):
        linear = _compile_cached(
            prog,
            keep_output=False,
            use_geometric_planner=False,
            _plan_cache=_plan_cache,
        )
        blocks = repeated_blocks(linear)
        if blocks and _repeated_blocks_eligible(linear, blocks):
            return linear, blocks
    compiled = _compile_cached(
        prog,
        keep_output=False,
        planner=planner,
        _plan_cache=_plan_cache,
    )
    return compiled, repeated_blocks(compiled)


def explain(
    prog: Program,
    *,
    query: str | None = None,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    compare_planners: bool = True,
    planner: str = "auto",
    _plan_cache: dict[tuple[Any, ...], CompiledPlan] | None = None,
) -> str:
    """Describe the planned computation without evaluating any path or table."""
    traced = trace(prog)
    branches = [n for n in traced.nodes if n.op in ("CHOOSE", "DECIDE")]
    scans = [n for n in traced.nodes if n.op == "SCAN"]
    decisions = sum(n.op == "DECIDE" for n in branches)
    if query is None:
        query = "best" if decisions else ("count" if traced.output_nid is None else "dist")
    strategies = {
        "dist": "Frontier DP with exact rational masses",
        "prob": "Frontier DP with exact prior normalization",
        "best": "Expectimax in trace order",
        "count": "Frontier DP",
        "sample": "Forward-backward sampling",
        "marginals": "Shared forward-backward marginals",
        "sensitivity": "Shared forward-backward parameter sensitivity",
    }
    if query not in strategies:
        raise ValueError(f"Unknown query. Choose from {', '.join(strategies)}")
    if query == "dist" and traced.output_nid is None:
        raise ValueError("dist() requires an output")
    if decisions and query in ("count", "prob", "dist", "sample", "marginals", "sensitivity"):
        raise TypeError(f"{query}() does not support decide()")
    paths_log10 = sum(math.log10(max(1, len(n.data[0]))) for n in branches)
    for sc in scans:
        spec_sc: ScanSpec = sc.data
        if spec_sc.step_choice_paths > 1 and spec_sc.steps > 0:
            paths_log10 += spec_sc.steps * math.log10(spec_sc.step_choice_paths)
    if not scans or paths_log10 < 18.0:
        paths_exact = math.prod(len(n.data[0]) for n in branches)
        for sc in scans:
            spec_sc = sc.data
            if spec_sc.step_choice_paths > 1 and spec_sc.steps > 0:
                paths_exact *= spec_sc.step_choice_paths ** spec_sc.steps
        paths_str = _path_size(paths_exact)
    else:
        exp_int = int(paths_log10)
        mantissa = 10 ** (paths_log10 - exp_int)
        paths_str = f"~{mantissa:.3g} × 10^{exp_int:,}"
    scan_note = f", {len(scans)} scan(s)" if scans else ""
    model = f"Model: {len(branches) - decisions} choices, {decisions} decisions, {len(traced.requires)} constraints{scan_note}"
    if query in ("count", "prob", "marginals"):
        mt = plan_matrix_tree(traced)
        if mt is not None:
            diag = diagnose_graph_constraint(mt.spec, traced.nodes, matrix_tree_eligible=True)
            mt_strategies = {
                "count": "Exact Kirchhoff Matrix-Tree determinant fastpath",
                "prob": "Exact Kirchhoff Matrix-Tree determinant fastpath with prior normalization",
                "marginals": "Exact Kirchhoff Matrix-Tree effective-resistance marginals",
            }
            return "\n".join([
                f"Twofoil · {query}({traced.name})",
                f"Strategy: {mt_strategies[query]}",
                model,
                f"Unconstrained paths: {paths_str}",
                f"Graph: {diag.num_vertices} vertices, {diag.num_edges} edges (O(|V|^3) determinant instead of Bell({diag.edge_order_score.peak_active_vertices}) = {diag.edge_order_score.peak_bell_bits:.1f}-bit frontier DP)",
            ])
    if query in ("count", "prob", "marginals", "sample", "dist"):
        forest = plan_forest(traced, for_dist=(query == "dist"))
        if forest is not None:
            edges = sum(parent is not None for _, parent in forest.order)
            forest_strategies = {
                "count": "Tree contraction with exact messages",
                "prob": "Tree contraction with exact prior normalization",
                "dist": "Tree belief propagation with exact messages",
                "marginals": "Two-pass tree belief propagation",
                "sample": "Upward-downward ancestral tree sampling",
            }
            return "\n".join([
                f"Twofoil · {query}({traced.name})",
                f"Strategy: {forest_strategies[query]}",
                model,
                f"Unconstrained paths: {paths_str}",
                f"Forest: {edges} edges, {len(branches) - edges} components, treewidth 1",
            ])
    if query == "count":
        compiled, blocks = _count_sweep(
            traced,
            planner=planner,
            _plan_cache=_plan_cache,
        )
    else:
        compiled = _compile_cached(
            traced,
            keep_output=query in ("dist", "best"),
            use_abelian_pass=query not in ("best", "sensitivity"),
            use_geometric_planner=query != "best",
            keep_assignments=query in ("marginals", "sensitivity"),
            planner="trace" if query == "best" else planner,
            _plan_cache=_plan_cache,
        )
        blocks = repeated_blocks(compiled) if query == "best" else None
    strategy = strategies[query]
    details = []
    if query == "dist" and compiled.ntt_fastpath:
        kind, _, ids = compiled.ntt_fastpath
        if kind == "ADD":
            strategy = "NTT convolution with CRT reconstruction"
            if compiled.ntt_folds and len(compiled.ntt_folds) == 1:
                fold = compiled.ntt_folds[0]
                lo = fold.const_offset
                hi = lo + max(1, fold.out_span) - 1
            else:
                domains = [compiled.nodes[i].data[0] for i in ids]
                lo, hi = sum(map(min, domains)), sum(map(max, domains))
            details.append(f"Output range: {lo} to {hi} (at most {hi - lo + 1:,} values)")
        else:
            strategy = "Walsh-Hadamard transform (WHT)"
        details.append(f"Independent {kind} fold over {len(ids)} choices")
    else:
        if compiled.has_scans:
            horizons = ", ".join(str(s.node.data.steps) for s in compiled.steps if s.kind == "SCAN")
            strategy += " + transfer-matrix exponentiation (M^n)"
            details.append(f"Transfer-matrix SCAN operator(s): horizons=[{horizons}]")
        if blocks:
            strategy += " with reusable integer transitions"
            details.append(f"Fused schedule: {len(blocks)} branch steps")
        elif query == "count":
            strategy += (
                " with exact integer arithmetic"
                if count_bound(compiled) is not None
                else " with direct rational arithmetic"
            )
        if compiled.ntt_folds:
            total_folded = sum(len(f.choice_nids) for f in compiled.ntt_folds)
            details.append(
                f"Collapsed {len(compiled.ntt_folds)} independent NTT/WHT sub-DAG(s) ({total_folded} choices)"
            )
        details.extend([
            f"Schedule: {len(compiled.steps)} steps, {len(compiled.bypass_wires)} bypass wires",
            f"Peak live variables: {compiled.peak_live_vars} "
            f"(estimated width {compiled.peak_cut_bits:.1f} bits, "
            f"total work {compiled.total_work_bits:.1f} bits, "
            f"~{compiled.estimate_memory_mb():.2f} MiB)",
            f"Planner: {compiled.selected_planner} ({compiled.planning_time_s * 1000:.2f} ms)",
        ])
        if compare_planners and len(compiled.candidate_plans) > 1:
            details.append("Candidate planners (peak / work / rent bits):")
            for cand in compiled.candidate_plans[:6]:
                marker = "*" if cand.selected else " "
                details.append(
                    f"  {marker} {cand.name}: {cand.peak_cut_bits:.2f} / "
                    f"{cand.total_work_bits:.2f} / {cand.total_bit_rent:.2f} "
                    f"({cand.peak_live_vars} vars)"
                )
        for gspec in traced.graph_constraints:
            gdiag = diagnose_graph_constraint(gspec, traced.nodes)
            details.append(
                f"Graph constraint ({gdiag.kind}): "
                f"{gdiag.num_vertices} vertices, {gdiag.num_edges} edges, "
                f"active vertex frontier {gdiag.edge_order_score.peak_active_vertices}, "
                f"Bell bound {gdiag.edge_order_score.peak_bell_bits:.1f} bits"
            )
        all_bottlenecks = compiled.peak_bottleneck_vars()
        if all_bottlenecks:
            labels = all_bottlenecks[:8]
            details.append("First peak: " + ", ".join(labels) + (" …" if len(all_bottlenecks) > 8 else ""))
        limit = resolve_frontier_limit(
            compiled,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
        )
        if limit is not None:
            limit_bits = math.log2(limit)
            if compiled.unconstrained_cut_bits > limit_bits + 1e-9:
                details.append(
                    f"Warning: proven unconstrained cut {compiled.unconstrained_cut_bits:.1f} bits "
                    f"exceeds budget ({limit:,} states); frontier DP will raise FrontierTooWideError"
                )
            elif compiled.peak_cut_bits > limit_bits + 1e-9:
                details.append(
                    f"Warning: estimated width {compiled.peak_cut_bits:.1f} bits exceeds budget "
                    f"({limit:,} states); execution will raise FrontierTooWideError if the live frontier exceeds the cap"
                )
    if compiled.eliminated_abelian_vars:
        details.append(
            f"Eliminated {len(compiled.eliminated_abelian_vars)} forced variable(s), "
            f"leaving {_path_size(compiled.max_possible_paths)} paths before remaining constraints"
        )
    return "\n".join([
        f"Twofoil · {query}({traced.name})",
        f"Strategy: {strategy}",
        model,
        f"Unconstrained paths: {paths_str}",
        *details,
    ])


def count(
    prog: Program,
    *,
    mod: int | None = None,
    use_crt: bool | Literal["auto"] = "auto",
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    planner: str = "auto",
    return_stats: bool = False,
    _plan_cache: dict[tuple[Any, ...], CompiledPlan] | None = None,
) -> int | Fraction | tuple[int | Fraction, ExecutionStats]:
    """Exact sum of valid path weights (or exact count modulo `mod`)."""
    traced = trace(prog)
    if mod is not None and (type(mod) is not int or mod <= 0):
        raise ValueError("count() mod must be a positive integer")
    if use_crt not in (True, False, "auto"):
        raise ValueError("use_crt must be True, False, or 'auto'")
    t_plan = time.perf_counter() if return_stats else 0.0
    mt = plan_matrix_tree(traced)
    if mt is not None:
        plan_dt = (time.perf_counter() - t_plan) if return_stats else 0.0
        t_exec = time.perf_counter() if return_stats else 0.0
        ans = matrix_tree_count(mt, mod)
        if return_stats:
            return ans, ExecutionStats(
                query="count",
                program_name=traced.name,
                backend="matrix_tree",
                planning_time_s=plan_dt,
                execution_time_s=time.perf_counter() - t_exec,
                peak_frontier_states=max(1, mt.num_vertices),
                total_expanded_states=mt.num_vertices,
                total_merged_states=0,
                num_steps=mt.num_vertices,
            )
        return ans
    forest = plan_forest(traced)
    if forest is not None:
        plan_dt = (time.perf_counter() - t_plan) if return_stats else 0.0
        tracker = _StatsTracker() if return_stats else None
        t_exec = time.perf_counter() if return_stats else 0.0
        ans = contract_forest(traced, forest, mod, _stats=tracker)
        if return_stats:
            assert tracker is not None
            return ans, tracker.freeze(
                query="count",
                program_name=traced.name,
                backend="forest",
                planning_time_s=plan_dt,
                execution_time_s=time.perf_counter() - t_exec,
                num_steps=len(forest.order),
            )
        return ans
    compiled, blocks = _count_sweep(
        traced,
        planner=planner,
        _plan_cache=_plan_cache,
    )
    if blocks and not compiled.has_decisions:
        limit = check_plan_budget(
            compiled,
            query="count",
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
        )
        tracker = _StatsTracker() if return_stats else None
        t_exec = time.perf_counter() if return_stats else 0.0
        ans = count_blocks(blocks, mod, plan=compiled, max_frontier_states=limit, _stats=tracker)
        if return_stats:
            assert tracker is not None
            return ans, tracker.freeze(
                query="count",
                program_name=compiled.program_name,
                backend="repeated_blocks",
                planning_time_s=compiled.planning_time_s,
                execution_time_s=time.perf_counter() - t_exec,
                num_steps=len(blocks),
                plan=compiled,
            )
        return ans
    if mod is not None:
        if return_stats:
            res, stats = run_forward(
                compiled,
                ModPSemiring(mod),
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                query="count",
                return_stats=True,
            )
            return res.get((), 0), stats
        res = run_forward(
            compiled,
            ModPSemiring(mod),
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            query="count",
        )
        return res.get((), 0)
    return run_crt_count(
        compiled,
        use_crt=use_crt,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        return_stats=return_stats,
    )


def mass(
    prog: Program,
    *,
    mod: int | None = None,
    use_crt: bool | Literal["auto"] = "auto",
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    planner: str = "auto",
    return_stats: bool = False,
    _plan_cache: dict[tuple[Any, ...], CompiledPlan] | None = None,
) -> int | Fraction | tuple[int | Fraction, ExecutionStats]:
    """Exact unnormalized weighted sum over all valid execution paths (partition function Z)."""
    return count(
        prog,
        mod=mod,
        use_crt=use_crt,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        planner=planner,
        return_stats=return_stats,
        _plan_cache=_plan_cache,
    )


def prob(
    prog: Program,
    *,
    exact: bool = False,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    planner: str = "auto",
    return_stats: bool = False,
    _plan_cache: dict[tuple[Any, ...], CompiledPlan] | None = None,
) -> Fraction | float | tuple[Fraction | float, ExecutionStats]:
    """Exact probability that all `require(...)` constraints hold."""
    traced = trace(prog)
    t_plan = time.perf_counter() if return_stats else 0.0
    mt = plan_matrix_tree(traced)
    if mt is not None:
        plan_dt = (time.perf_counter() - t_plan) if return_stats else 0.0
        t_exec = time.perf_counter() if return_stats else 0.0
        p = matrix_tree_prob(mt)
        out = p if exact else float(p)
        if return_stats:
            return out, ExecutionStats(
                query="prob",
                program_name=traced.name,
                backend="matrix_tree",
                planning_time_s=plan_dt,
                execution_time_s=time.perf_counter() - t_exec,
                peak_frontier_states=max(1, mt.num_vertices),
                total_expanded_states=mt.num_vertices,
                total_merged_states=0,
                num_steps=mt.num_vertices,
            )
        return out
    forest = plan_forest(traced)
    if forest is not None:
        plan_dt = (time.perf_counter() - t_plan) if return_stats else 0.0
        tracker = _StatsTracker() if return_stats else None
        t_exec = time.perf_counter() if return_stats else 0.0
        p = prob_forest(traced, forest, _stats=tracker)
        out = p if exact else float(p)
        if return_stats:
            assert tracker is not None
            return out, tracker.freeze(
                query="prob",
                program_name=traced.name,
                backend="forest",
                planning_time_s=plan_dt,
                execution_time_s=time.perf_counter() - t_exec,
                num_steps=len(forest.order),
            )
        return out
    compiled = _compile_cached(
        traced,
        keep_output=False,
        planner=planner,
        _plan_cache=_plan_cache,
    )
    scaled = _prepare_scaled_int_masses(compiled)
    if scaled is not None:
        if return_stats:
            res_map, stats = run_forward(
                compiled,
                _NonNegIntSemiring(),
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                query="prob",
                _scaled_int=scaled,
                return_stats=True,
            )
            raw_int = res_map.get((), 0)
        else:
            raw_int = run_forward(
                compiled,
                _NonNegIntSemiring(),
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                query="prob",
                _scaled_int=scaled,
            ).get((), 0)
        denom_int = math.prod(compiled.eliminated_uniform_domain_sizes) * scaled.extra_denom_scale
        for step in compiled.steps:
            if step.kind == "CHOOSE":
                dom, _ = step.node.data
                sw = scaled.choice_weights.get(step.nid)
                denom_int *= len(dom) if sw is None else sum(sw)
            elif step.kind == "NTT_FOLD":
                denom_int *= step.node.data.prior_product
            elif step.kind == "OP" and step.node.op == "PRIOR":
                denom_int *= sum(scaled.prior_tables[step.nid])
        p = Fraction(raw_int, denom_int) if denom_int != 0 else Fraction(0)
        out = p if exact else float(p)
        return (out, stats) if return_stats else out

    if compiled.has_scans and not exact and _should_use_float_scan(compiled):
        flt_sr = FloatSemiring()
        if return_stats:
            res_map, stats = run_forward(
                compiled,
                flt_sr,
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                query="prob",
                return_stats=True,
                normalize_scan_priors=True,
            )
            raw_f = res_map.get((), 0.0)
        else:
            raw_f = run_forward(
                compiled,
                flt_sr,
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                query="prob",
                normalize_scan_priors=True,
            ).get((), 0.0)
        denom_f = float(math.prod(compiled.eliminated_uniform_domain_sizes))
        for step in compiled.steps:
            if step.kind == "CHOOSE":
                dom, wts = step.node.data
                denom_f *= len(dom) if wts is None else sum(float(w) for w in wts)
            elif step.kind == "NTT_FOLD":
                denom_f *= float(step.node.data.prior_product)
            elif step.kind == "OP" and step.node.op == "PRIOR":
                denom_f *= sum(float(w) for w in step.node.data)
        out_f = (raw_f / denom_f) if denom_f != 0.0 else 0.0
        return (out_f, stats) if return_stats else out_f

    semiring = ProbabilitySemiring()
    if return_stats:
        res_map, stats = run_forward(
            compiled,
            semiring,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            query="prob",
            return_stats=True,
            normalize_scan_priors=compiled.has_scans,
        )
        raw = res_map.get((), Fraction(0))
    else:
        raw = run_forward(
            compiled,
            semiring,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            query="prob",
            normalize_scan_priors=compiled.has_scans,
        ).get((), Fraction(0))
    denom = Fraction(math.prod(compiled.eliminated_uniform_domain_sizes))
    for step in compiled.steps:
        if step.kind == "CHOOSE":
            dom, wts = step.node.data
            if wts is None:
                denom *= len(dom)
                continue
        elif step.kind == "NTT_FOLD":
            denom *= step.node.data.prior_product
            continue
        elif step.kind == "OP" and step.node.op == "PRIOR":
            wts = step.node.data
        else:
            continue
        denom *= sum((semiring.coerce(w) for w in wts), Fraction(0))
    p = raw / denom if denom != 0 else Fraction(0)
    out = p if exact else float(p)
    return (out, stats) if return_stats else out


def chance(
    prog: Program,
    pred: Callable[[Any], Any] | None = None,
    *,
    exact: bool = False,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    planner: str = "auto",
    _plan_cache: dict[tuple[Any, ...], CompiledPlan] | None = None,
) -> Fraction | float:
    """Exact conditional probability P(pred(output) | model constraints) on the symbolic IR."""
    traced = trace(prog)
    if traced.output_nid is None:
        raise ValueError("chance() requires the program to return a value.")
    pred_fn = (lambda x: x) if pred is None else pred
    conditioned = extend_given(traced, pred_fn)
    unconstrained = (
        not traced.requires
        and not traced.weights
        and not any(n.op == "DECIDE" for n in traced.nodes)
    )
    if unconstrained:
        denom = Fraction(1)
    else:
        denom = prob(  # type: ignore[assignment]
            traced,
            exact=True,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            planner=planner,
            _plan_cache=_plan_cache,
        )
        if denom == 0:
            raise ValueError("Cannot compute chance() for a program with zero valid paths.")
    num = prob(  # type: ignore[assignment]
        conditioned,
        exact=True,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        planner=planner,
    )
    ans = num / denom
    return ans if exact else float(ans)


def dist(
    prog: Program,
    *,
    exact: bool = False,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    planner: str = "auto",
    return_stats: bool = False,
    _plan_cache: dict[tuple[Any, ...], CompiledPlan] | None = None,
) -> Distribution | tuple[Distribution, ExecutionStats]:
    """Exact probability `Distribution` over the program's return value."""
    traced = trace(prog)
    res = _dist_raw(
        traced,
        exact=exact,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        planner=planner,
        return_stats=return_stats,
        _plan_cache=_plan_cache,
    )
    if return_stats:
        raw_d, st = res  # type: ignore[misc]
        return _wrap_dist(raw_d, traced.output_structure, exact=exact), st
    return _wrap_dist(res, traced.output_structure, exact=exact)  # type: ignore[arg-type]


def _dist_raw(
    traced: TracedProgram,
    *,
    exact: bool = False,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    planner: str = "auto",
    return_stats: bool = False,
    _plan_cache: dict[tuple[Any, ...], CompiledPlan] | None = None,
) -> Mapping[Any, Fraction | float] | tuple[Mapping[Any, Fraction | float], ExecutionStats]:
    if traced.output_nid is None:
        raise ValueError("dist() requires the program to return a value.")
    t_plan = time.perf_counter() if return_stats else 0.0
    forest = plan_forest(traced, for_dist=True)
    if forest is not None:
        plan_dt = (time.perf_counter() - t_plan) if return_stats else 0.0
        tracker = _StatsTracker() if return_stats else None
        t_exec = time.perf_counter() if return_stats else 0.0
        exact_dist = dist_forest(traced, forest, _stats=tracker)
        out = exact_dist if exact else {k: float(v) for k, v in exact_dist.items()}
        if return_stats:
            assert tracker is not None
            return out, tracker.freeze(
                query="dist",
                program_name=traced.name,
                backend="forest",
                planning_time_s=plan_dt,
                execution_time_s=time.perf_counter() - t_exec,
                num_steps=len(forest.order),
            )
        return out
    compiled = _compile_cached(
        traced,
        keep_output=True,
        planner=planner,
        _plan_cache=_plan_cache,
    )
    if compiled.ntt_fastpath is not None:
        tracker = _StatsTracker() if return_stats else None
        t_exec = time.perf_counter() if return_stats else 0.0
        raw_counts = run_ntt_fastpath_dist(compiled, _stats=tracker)
        total = sum(raw_counts.values())
        if total == 0:
            out: dict[Any, Fraction | float] = {}
        elif exact:
            out = {k: Fraction(v, total) for k, v in raw_counts.items()}
        else:
            out = {k: v / total for k, v in raw_counts.items()}
        if return_stats:
            assert tracker is not None
            kind = compiled.ntt_fastpath[0].lower()
            return out, tracker.freeze(
                query="dist",
                program_name=compiled.program_name,
                backend="wht_fastpath" if kind == "xor" else "ntt_fastpath",
                planning_time_s=compiled.planning_time_s,
                execution_time_s=time.perf_counter() - t_exec,
                num_steps=len(compiled.ntt_fastpath[2]),
                plan=compiled,
            )
        return out

    const_vals = {n.nid: n.data for n in compiled.nodes if n.op == "CONST"}
    scaled = _prepare_scaled_int_masses(compiled)
    if scaled is not None:
        if return_stats:
            raw_int_map, stats = run_forward(
                compiled,
                _NonNegIntSemiring(),
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                query="dist",
                _scaled_int=scaled,
                return_stats=True,
            )
        else:
            raw_int_map = run_forward(
                compiled,
                _NonNegIntSemiring(),
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                query="dist",
                _scaled_int=scaled,
            )
        if not raw_int_map:
            return ({}, stats) if return_stats else {}
        total_int = sum(raw_int_map.values())
        if total_int == 0:
            return ({}, stats) if return_stats else {}
        out = {}
        out_is_const = compiled.output_nid in const_vals
        const_out = const_vals[compiled.output_nid] if out_is_const else None
        for k, w in raw_int_map.items():
            val = const_out if out_is_const else k[0]
            out[val] = Fraction(w, total_int) if exact else w / total_int
        return (out, stats) if return_stats else out

    if compiled.has_scans and not exact and _should_use_float_scan(compiled):
        if return_stats:
            raw_f_map, stats = run_forward(
                compiled,
                FloatSemiring(),
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                query="dist",
                return_stats=True,
                normalize_scan_priors=True,
            )
        else:
            raw_f_map = run_forward(
                compiled,
                FloatSemiring(),
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                query="dist",
                normalize_scan_priors=True,
            )
        if not raw_f_map:
            return ({}, stats) if return_stats else {}
        total_f = sum(raw_f_map.values())
        if total_f == 0.0:
            return ({}, stats) if return_stats else {}
        out = {}
        for k, w in raw_f_map.items():
            val = const_vals[compiled.output_nid] if compiled.output_nid in const_vals else k[0]
            out[val] = w / total_f
        return (out, stats) if return_stats else out

    if return_stats:
        raw, stats = run_forward(
            compiled,
            ProbabilitySemiring(),
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            query="dist",
            return_stats=True,
            normalize_scan_priors=compiled.has_scans,
        )
    else:
        raw = run_forward(
            compiled,
            ProbabilitySemiring(),
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            query="dist",
            normalize_scan_priors=compiled.has_scans,
        )
    if not raw:
        return ({}, stats) if return_stats else {}
    total_w = sum(raw.values(), Fraction(0))
    if total_w == 0:
        return ({}, stats) if return_stats else {}

    out = {}
    for k, w in raw.items():
        val = const_vals[compiled.output_nid] if compiled.output_nid in const_vals else k[0]
        prob_val = w / total_w
        out[val] = prob_val if exact else float(prob_val)
    return (out, stats) if return_stats else out


def _variables(prog: TracedProgram, *, decisions: bool = False) -> dict[str, int]:
    variables = {}
    for node in prog.nodes:
        if node.op not in ("CHOOSE", "DECIDE"):
            continue
        if node.op == "DECIDE" and not decisions:
            raise TypeError("Probability queries do not support decide(). Use best() instead.")
        name = node.name or f"choice_{len(variables)}"
        if name in variables:
            raise ValueError(f"Duplicate variable name {name!r}. Give each choice a unique name.")
        variables[name] = node.nid
    return variables


def joint(
    prog: Program,
    names: Sequence[str] | None = None,
    *,
    exact: bool = False,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    return_stats: bool = False,
) -> Distribution | tuple[Distribution, ExecutionStats]:
    """Posterior over a tuple of choices in the requested order (default trace order)."""
    traced = trace(prog)
    variables = _variables(traced)
    if names is None:
        names = tuple(variables)
    if isinstance(names, str):
        names = (names,)
    if len(set(names)) != len(names) or any(name not in variables for name in names):
        raise ValueError("joint() needs distinct known choice names")
    args = tuple(variables[name] for name in names)
    output = Node(len(traced.nodes), "TUPLE", args)
    projected = replace(
        traced,
        nodes=traced.nodes + (output,),
        output_nid=output.nid,
        output_structure=("TUPLE", tuple(("EXPR", i) for i in args)),
    )
    return dist(
        projected,
        exact=exact,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        return_stats=return_stats,
    )


def _collect_structure_nids(struct: Any) -> list[int]:
    out: list[int] = []
    seen: set[int] = set()

    def _walk(st: Any) -> None:
        if st is None:
            return
        tag, payload = st
        if tag == "EXPR":
            if payload not in seen:
                seen.add(payload)
                out.append(payload)
        elif tag in ("TUPLE", "LIST"):
            for sub in payload:
                _walk(sub)
        elif tag == "DICT":
            _, val_structs = payload
            for sub in val_structs:
                _walk(sub)

    _walk(struct)
    return out


def _extract_marginal_leaf(
    raw_dist: Mapping[Any, Fraction] | None,
    *,
    exact: bool,
    value: Any,
) -> Any:
    if raw_dist is None:
        d = Distribution({}, exact=exact)
    else:
        d = Distribution(
            {v: (p if exact else float(p)) for v, p in raw_dist.items()},
            exact=exact,
        )
    if value is _UNSET:
        return d
    return d.get(value, Fraction(0) if exact else 0.0)


def _build_structured_marginals(
    struct: Any,
    nid_dists: Mapping[int, Mapping[Any, Fraction]],
    *,
    is_sat: bool,
    exact: bool,
    value: Any,
) -> Any:
    if struct is None:
        none_dist = {None: Fraction(1)} if is_sat else {}
        return _extract_marginal_leaf(none_dist, exact=exact, value=value)
    tag, payload = struct
    if tag == "EXPR":
        return _extract_marginal_leaf(nid_dists.get(payload), exact=exact, value=value)
    if tag == "TUPLE":
        return tuple(
            _build_structured_marginals(s, nid_dists, is_sat=is_sat, exact=exact, value=value)
            for s in payload
        )
    if tag == "LIST":
        return [
            _build_structured_marginals(s, nid_dists, is_sat=is_sat, exact=exact, value=value)
            for s in payload
        ]
    if tag == "DICT":
        keys, val_structs = payload
        return {
            k: _build_structured_marginals(s, nid_dists, is_sat=is_sat, exact=exact, value=value)
            for k, s in zip(keys, val_structs)
        }
    raise ValueError(f"Unknown output structure tag: {tag!r}")


def marginals(
    prog: Program,
    *,
    of: Literal["choices", "output"] | Callable[[Any], Any] = "choices",
    value: Any = _UNSET,
    exact: bool = False,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    planner: str = "auto",
    return_stats: bool = False,
) -> Any:
    """Exact marginals in one shared forward-backward pass.

    - `of="choices"` (default): returns `{choice_name: Distribution}` over all choices.
    - `of="output"`: projects marginals onto the program's structured return value
      (`dict`, `tuple`, nested `list`/grid, or scalar), including derived `Expr`s.
    - `of=fn`: projects the symbolic output through `fn(output)` before computing
      structured marginals.
    - `value=...`: optional convenience extraction returning `P(leaf == value)` at every
      leaf (e.g. `value=1` for binary mine/indicator grids).
    """
    if of not in ("choices", "output") and not callable(of):
        raise ValueError("marginals() `of` must be 'choices', 'output', or a callable.")

    traced = trace(prog)
    if of == "choices":
        variables = _variables(traced)
        t_plan = time.perf_counter() if return_stats else 0.0
        mt = plan_matrix_tree(traced)
        if mt is not None:
            plan_dt = (time.perf_counter() - t_plan) if return_stats else 0.0
            t_exec = time.perf_counter() if return_stats else 0.0
            result = matrix_tree_marginals(traced, mt)
            out: dict[str, Any] = {
                name: _extract_marginal_leaf(result[nid], exact=exact, value=value)
                for name, nid in variables.items() if nid in result
            }
            if return_stats:
                return out, ExecutionStats(
                    query="marginals",
                    program_name=traced.name,
                    backend="matrix_tree",
                    planning_time_s=plan_dt,
                    execution_time_s=time.perf_counter() - t_exec,
                    peak_frontier_states=max(1, mt.num_vertices),
                    total_expanded_states=mt.num_vertices,
                    total_merged_states=0,
                    num_steps=mt.num_vertices,
                )
            return out
        forest = plan_forest(traced)
        if forest is not None:
            plan_dt = (time.perf_counter() - t_plan) if return_stats else 0.0
            tracker = _StatsTracker() if return_stats else None
            t_exec = time.perf_counter() if return_stats else 0.0
            result = marginals_forest(traced, forest, _stats=tracker)
            out = {
                name: _extract_marginal_leaf(result[nid], exact=exact, value=value)
                for name, nid in variables.items() if nid in result
            }
            if return_stats:
                assert tracker is not None
                return out, tracker.freeze(
                    query="marginals",
                    program_name=traced.name,
                    backend="forest",
                    planning_time_s=plan_dt,
                    execution_time_s=time.perf_counter() - t_exec,
                    num_steps=len(forest.order),
                )
            return out
        if return_stats:
            result, stats = run_marginals(
                traced,
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                planner=planner,
                return_stats=True,
            )
        else:
            result = run_marginals(
                traced,
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                planner=planner,
            )
        out = {
            name: _extract_marginal_leaf(result[nid], exact=exact, value=value)
            for name, nid in variables.items() if nid in result
        }
        return (out, stats) if return_stats else out

    # Structured output marginals (`of="output"` or `of=fn`)
    if callable(of):
        traced = extend_select(traced, of)
    if traced.output_nid is None:
        raise ValueError("marginals(..., of='output') requires the program to return a value.")
    _variables(traced)  # reject decide() cleanly
    leaf_nids = _collect_structure_nids(traced.output_structure)
    all_choice_or_const = all(
        traced.nodes[nid].op in ("CHOOSE", "CONST") for nid in leaf_nids
    )
    t_plan = time.perf_counter() if return_stats else 0.0
    stats_out: ExecutionStats | None = None
    raw_result: dict[int, dict[Any, Fraction]] | None = None

    if all_choice_or_const:
        mt = plan_matrix_tree(traced)
        if mt is not None:
            plan_dt = (time.perf_counter() - t_plan) if return_stats else 0.0
            t_exec = time.perf_counter() if return_stats else 0.0
            raw_result = dict(matrix_tree_marginals(traced, mt))
            if raw_result:
                for nid in leaf_nids:
                    if traced.nodes[nid].op == "CONST":
                        raw_result[nid] = {traced.nodes[nid].data: Fraction(1)}
            if return_stats:
                stats_out = ExecutionStats(
                    query="marginals",
                    program_name=traced.name,
                    backend="matrix_tree",
                    planning_time_s=plan_dt,
                    execution_time_s=time.perf_counter() - t_exec,
                    peak_frontier_states=max(1, mt.num_vertices),
                    total_expanded_states=mt.num_vertices,
                    total_merged_states=0,
                    num_steps=mt.num_vertices,
                )
        else:
            forest = plan_forest(traced)
            if forest is not None:
                plan_dt = (time.perf_counter() - t_plan) if return_stats else 0.0
                tracker = _StatsTracker() if return_stats else None
                t_exec = time.perf_counter() if return_stats else 0.0
                raw_result = dict(marginals_forest(traced, forest, _stats=tracker))
                if raw_result:
                    for nid in leaf_nids:
                        if traced.nodes[nid].op == "CONST":
                            raw_result[nid] = {traced.nodes[nid].data: Fraction(1)}
                if return_stats:
                    assert tracker is not None
                    stats_out = tracker.freeze(
                        query="marginals",
                        program_name=traced.name,
                        backend="forest",
                        planning_time_s=plan_dt,
                        execution_time_s=time.perf_counter() - t_exec,
                        num_steps=len(forest.order),
                    )

    if raw_result is None:
        if return_stats:
            raw_result, stats_out = run_marginals(
                traced,
                target_nids=leaf_nids,
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                planner=planner,
                return_stats=True,
            )
        else:
            raw_result = run_marginals(
                traced,
                target_nids=leaf_nids,
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                planner=planner,
            )

    if leaf_nids:
        is_sat = bool(raw_result)
    else:
        is_sat = bool(
            prob(
                traced,
                exact=True,
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                planner=planner,
            )
        )

    structured = _build_structured_marginals(
        traced.output_structure,
        raw_result,
        is_sat=is_sat,
        exact=exact,
        value=value,
    )
    if return_stats:
        assert stats_out is not None
        return structured, stats_out
    return structured


def sample(
    prog: Program,
    n: int = 1,
    *,
    replace: bool = True,
    seed: int | None = None,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    return_stats: bool = False,
) -> list[Any] | tuple[list[Any], ExecutionStats]:
    """Draw `n` exact samples from the program's valid execution paths.

    When `replace=True` (default), draws independent samples with replacement.
    When `replace=False`, draws `n` distinct valid paths without replacement
    (using distinct random ranks for uniform models and exact prefix-trie mass
    subtraction for weighted models — zero rejection sampling).
    """
    if type(n) is not int or n < 0:
        raise ValueError("sample() n must be a nonnegative integer")
    if n == 0:
        if return_stats:
            traced = trace(prog)
            return [], ExecutionStats(
                query="sample",
                program_name=traced.name,
                backend="forward_backward",
                planning_time_s=0.0,
                execution_time_s=0.0,
                peak_frontier_states=0,
                total_expanded_states=0,
                total_merged_states=0,
                num_steps=0,
            )
        return []
    traced = trace(prog)
    if replace:
        t_plan = time.perf_counter() if return_stats else 0.0
        forest = plan_forest(traced)
        if forest is not None:
            plan_dt = (time.perf_counter() - t_plan) if return_stats else 0.0
            tracker = _StatsTracker() if return_stats else None
            t_exec = time.perf_counter() if return_stats else 0.0
            samples = sample_forest(traced, forest, n=n, seed=seed, _stats=tracker)
            if return_stats:
                assert tracker is not None
                return samples, tracker.freeze(
                    query="sample",
                    program_name=traced.name,
                    backend="forest",
                    planning_time_s=plan_dt,
                    execution_time_s=time.perf_counter() - t_exec,
                    num_steps=len(forest.order),
                )
            return samples
    return run_sample(
        traced,
        n=n,
        replace=replace,
        seed=seed,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        return_stats=return_stats,
    )


def _get_or_build_ranker(
    prog: Program,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> CombinatorialRanker:
    if isinstance(prog, Model):
        if prog._ranker_cache is not None:
            return prog._ranker_cache
        orig = prog.trace()
        unweighted, _ = prog._get_unweighted_traced()
        ranker = build_ranker(
            orig,
            unweighted,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
        )
        prog._ranker_cache = ranker
        return ranker
    traced = trace(prog)
    unweighted = unweighted_program(traced)
    return build_ranker(
        traced,
        unweighted,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )


def unrank(
    prog: Program,
    k: int,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> Any:
    """Return the `k`-th valid outcome in canonical lexicographic trace order (0-indexed).

    Supports negative indices (`-1` is the last valid outcome) and huge indices
    (e.g. `k = 10**25`) in O(steps * |domain|) time using backward completion counts.
    """
    ranker = _get_or_build_ranker(
        prog,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )
    return ranker.unrank(k)


def nth(
    prog: Program,
    k: int,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> Any:
    """Alias for `unrank(prog, k)`: return the `k`-th valid outcome in canonical trace order."""
    return unrank(
        prog,
        k,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )


def _extract_choices_from_output(
    struct: Any,
    val: Any,
    nodes: Sequence[Node],
    assignment: dict[int, Any],
) -> bool:
    if struct is None:
        return val is None
    tag, payload = struct
    if tag == "EXPR":
        if nodes[payload].op == "CHOOSE":
            if payload in assignment and assignment[payload] != val:
                return False
            assignment[payload] = val
        return True
    if tag == "TUPLE":
        if not isinstance(val, tuple) or len(val) != len(payload):
            return False
        return all(_extract_choices_from_output(s, v, nodes, assignment) for s, v in zip(payload, val))
    if tag == "LIST":
        if not isinstance(val, list) or len(val) != len(payload):
            return False
        return all(_extract_choices_from_output(s, v, nodes, assignment) for s, v in zip(payload, val))
    if tag == "DICT":
        keys, val_structs = payload
        if not isinstance(val, Mapping) or len(val) != len(keys):
            return False
        for k, s in zip(keys, val_structs):
            if k not in val:
                return False
            if not _extract_choices_from_output(s, val[k], nodes, assignment):
                return False
        return True
    return False


def _values_equal_output(a: Any, b: Any) -> bool:
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if len(a) != len(b):
            return False
        return all(k in b and _values_equal_output(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_values_equal_output(x, y) for x, y in zip(a, b))
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(_values_equal_output(x, y) for x, y in zip(a, b))
    return bool(a == b)


def rank(
    prog: Program,
    target: Any,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> int:
    """Return the canonical trace-order 0-based index of a valid outcome or choice assignment.

    `target` may be:
    - a valid output value matching the program's return structure (when it exposes all choices),
    - a `{choice_name: value}` mapping of all choices, or
    - a sequence of choice values in trace order (for programs returning `None`).
    """
    ranker = _get_or_build_ranker(
        prog,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )
    orig = ranker.orig_prog
    if ranker.total == 0:
        raise ValueError("Program has zero valid paths.")

    choice_nids = ranker.choice_nids
    out_struct = orig.output_structure

    # Case 1: Dict output whose keys match target mapping
    if (
        out_struct is not None
        and out_struct[0] == "DICT"
        and isinstance(target, Mapping)
        and set(target.keys()) == set(out_struct[1][0])
    ):
        assignment: dict[int, Any] = {}
        if _extract_choices_from_output(out_struct, target, orig.nodes, assignment) and len(assignment) == len(choice_nids):
            r = ranker.rank_assignment(assignment)
            if not _values_equal_output(ranker.eval_assignment(assignment), target):
                raise ValueError("Target output does not match derived values for its choices.")
            return r

    # Case 2: Mapping of choice names -> values
    if isinstance(target, Mapping):
        variables = _variables(orig)
        if set(target.keys()) != set(variables.keys()):
            missing = sorted(set(variables.keys()) - set(target.keys()))
            extra = sorted(set(target.keys()) - set(variables.keys()))
            raise ValueError(
                f"rank() choice mapping keys do not match program choices "
                f"(missing={missing}, extra={extra})."
            )
        assignment = {variables[name]: target[name] for name in variables}
        return ranker.rank_assignment(assignment)

    # Case 3: Structured or scalar program output
    if orig.output_nid is not None:
        assignment = {}
        if not _extract_choices_from_output(out_struct, target, orig.nodes, assignment):
            raise ValueError("Target does not match the program's output structure.")
        if len(assignment) != len(choice_nids):
            raise ValueError(
                "rank() target does not uniquely determine all choices; "
                "pass a {choice_name: value} mapping or return all choices."
            )
        r = ranker.rank_assignment(assignment)
        if not _values_equal_output(ranker.eval_assignment(assignment), target):
            raise ValueError("Target output does not match the program's valid outcome.")
        return r

    # Case 4: Program returns None; accept a sequence of choice values in trace order
    if isinstance(target, Sequence) and not isinstance(target, (str, bytes)) and len(target) == len(choice_nids):
        assignment = dict(zip(choice_nids, target))
        return ranker.rank_assignment(assignment)
    raise ValueError(
        "rank() expects a {choice_name: value} mapping or a sequence of choice values in trace order."
    )


def _poly_mark_factor(name: str, val: Any) -> Poly:
    if isinstance(val, bool):
        power = int(val)
    elif type(val) is int:
        power = val
    else:
        raise TypeError(
            f"gf() mark {name!r} must evaluate to a nonnegative integer, got {type(val).__name__}"
        )
    if power < 0:
        raise ValueError(f"gf() mark {name!r} must evaluate to a nonnegative integer, got {power}")
    return Poly.var(name, power)


def _all_mark_names(prog: TracedProgram) -> set[str]:
    names = {name for name, _ in prog.marks}
    for nd in prog.nodes:
        if nd.op == "SCAN":
            names.update(nd.data.mark_names)
    return names


def _lower_marks_for_gf(
    prog: TracedProgram,
    marks: Sequence[str] | str | None,
) -> tuple[TracedProgram, bool]:
    available = _all_mark_names(prog)
    if not available:
        if marks is not None:
            req = (marks,) if isinstance(marks, str) else tuple(marks)
            if req:
                raise ValueError(f"Unknown mark {req[0]!r}; program defines no marks.")
        return prog, False

    if marks is None:
        selected = available
    else:
        req_names = (marks,) if isinstance(marks, str) else tuple(marks)
        missing = [m for m in req_names if m not in available]
        if missing:
            raise ValueError(
                f"Unknown mark {missing[0]!r}; available marks: {', '.join(sorted(available))}"
            )
        selected = set(req_names)
    if not selected:
        return prog, False

    nodes = list(prog.nodes)
    weights = list(prog.weights)
    changed = False
    for idx, nd in enumerate(nodes):
        if nd.op == "SCAN":
            spec: ScanSpec = nd.data
            sub_sel = [m for m in spec.mark_names if m in selected]
            if sub_sel:
                sub_lowered, sub_mod = _lower_marks_for_gf(spec.body_prog, sub_sel)
                if sub_mod:
                    new_spec = replace(spec, body_prog=sub_lowered)
                    nodes[idx] = replace(nd, data=new_spec)
                    changed = True
    for m_name, expr_nid in prog.marks:
        if m_name not in selected:
            continue
        changed = True
        enode = nodes[expr_nid]
        if enode.op == "CONST":
            p_val = _poly_mark_factor(m_name, enode.data)
            if p_val != Poly.constant(1):
                c_nid = len(nodes)
                nodes.append(Node(nid=c_nid, op="CONST", args=(), data=p_val))
                weights.append(c_nid)
        else:
            call_nid = len(nodes)
            nodes.append(
                Node(
                    nid=call_nid,
                    op="CALL",
                    args=(expr_nid,),
                    data=(lambda v, _n=m_name: _poly_mark_factor(_n, v)),
                )
            )
            weights.append(call_nid)
    if not changed:
        return prog, False
    return replace(prog, nodes=tuple(nodes), weights=tuple(weights), graph_constraints=()), True


def gf(
    prog: Program,
    *,
    marks: Sequence[str] | str | None = None,
    exact_rational: bool = False,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    planner: str = "auto",
    return_stats: bool = False,
    _plan_cache: dict[tuple[Any, ...], CompiledPlan] | None = None,
) -> Poly | tuple[Poly, ExecutionStats]:
    """Compute the exact multivariate generating function from `tw.mark()` and/or `weight(symbol(...))`."""
    traced = trace(prog)
    lowered, modified = _lower_marks_for_gf(traced, marks)
    compiled = _compile_cached(
        lowered,
        keep_output=False,
        planner=planner,
        _plan_cache=None if modified else _plan_cache,
    )
    if return_stats:
        res, stats = run_forward(
            compiled,
            PolySemiring(exact_rational=exact_rational),
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            query="gf",
            return_stats=True,
        )
        return res.get((), Poly({})), stats
    res = run_forward(
        compiled,
        PolySemiring(exact_rational=exact_rational),
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        query="gf",
    )
    return res.get((), Poly({}))


@dataclass(frozen=True)
class MomentsResult:
    """Exact moments computed in a single pass via the Dual-Number semiring Q[eps]/(eps^(k+1))."""

    raw: tuple[Fraction, ...]  # E[X^1], E[X^2], ..., E[X^order]
    mean: Fraction
    variance: Fraction | None
    std: float | None
    skewness: float | None
    kurtosis: float | None  # excess kurtosis


def _is_known_numeric_node(nodes: Sequence[Node], nid: int) -> bool:
    if _is_known_int_node(nodes, nid):
        return True
    node = nodes[nid]
    if node.op == "CONST":
        return isinstance(node.data, (int, bool, Fraction, float))
    if node.op in ("CHOOSE", "DECIDE"):
        dom = node.data[0]
        return bool(dom) and all(isinstance(v, (int, bool, Fraction, float)) for v in dom)
    return False


def _to_fraction_scalar(val: Any) -> Fraction:
    if isinstance(val, Fraction):
        return val
    if isinstance(val, bool):
        return Fraction(int(val))
    if isinstance(val, int):
        return Fraction(val)
    if isinstance(val, float):
        return Fraction(str(val))
    raise TypeError(f"Expected numeric value for moments/covariance, got {type(val).__name__}")


def _decompose_additive_terms(
    nodes: Sequence[Node],
    roots: Sequence[tuple[int, Fraction]],
) -> tuple[Fraction, dict[int, Fraction]]:
    """Decompose numeric linear combinations (`ADD`, `SUB`, `NEG`, const `MUL`) into `(const, {nid: coeff})`."""
    const_acc = Fraction(0)
    coeffs: dict[int, Fraction] = {}
    stack: list[tuple[int, Fraction]] = list(roots)
    while stack:
        nid, coeff = stack.pop()
        if coeff == 0:
            continue
        node = nodes[nid]
        op = node.op
        if op == "CONST":
            const_acc += coeff * _to_fraction_scalar(node.data)
            continue
        if op == "NEG" and _is_known_numeric_node(nodes, node.args[0]):
            stack.append((node.args[0], -coeff))
            continue
        if op == "ADD" and _is_known_numeric_node(nodes, node.args[0]) and _is_known_numeric_node(nodes, node.args[1]):
            stack.append((node.args[0], coeff))
            stack.append((node.args[1], coeff))
            continue
        if op == "SUB" and _is_known_numeric_node(nodes, node.args[0]) and _is_known_numeric_node(nodes, node.args[1]):
            stack.append((node.args[0], coeff))
            stack.append((node.args[1], -coeff))
            continue
        if op == "MUL":
            a0, a1 = node.args
            n0, n1 = nodes[a0], nodes[a1]
            if n0.op == "CONST" and isinstance(n0.data, (int, bool, Fraction, float)) and _is_known_numeric_node(nodes, a1):
                stack.append((a1, coeff * _to_fraction_scalar(n0.data)))
                continue
            if n1.op == "CONST" and isinstance(n1.data, (int, bool, Fraction, float)) and _is_known_numeric_node(nodes, a0):
                stack.append((a0, coeff * _to_fraction_scalar(n1.data)))
                continue
        new_c = coeffs.get(nid, Fraction(0)) + coeff
        if new_c == 0:
            coeffs.pop(nid, None)
        else:
            coeffs[nid] = new_c
    return const_acc, coeffs


def _dual_exp_term(val: Any, coeff: Fraction, order: int) -> Dual:
    if isinstance(val, bool):
        fv = Fraction(int(val))
    elif isinstance(val, (int, Fraction)):
        fv = Fraction(val)
    elif isinstance(val, float):
        fv = Fraction(str(val))
    else:
        raise TypeError(f"moments() requires numeric values, got {type(val).__name__}")
    return Dual.exp_linear(coeff * fv, order)


def _mark_root_nids(prog: TracedProgram, mark_name: str) -> list[int]:
    nids = [nid for name, nid in prog.marks if name == mark_name]
    has_in_scan = any(
        nd.op == "SCAN" and mark_name in nd.data.mark_names for nd in prog.nodes
    )
    if not nids and not has_in_scan:
        avail = sorted(_all_mark_names(prog))
        if avail:
            raise ValueError(f"Unknown mark {mark_name!r}; available marks: {', '.join(avail)}")
        raise ValueError(f"Unknown mark {mark_name!r}; program defines no marks.")
    return nids


def _lower_mark_dual(prog: TracedProgram, mark_name: str, order: int) -> TracedProgram:
    """Lower `mark_name` into DualSemiring weights across `prog` and any nested `SCAN` bodies."""
    nodes = list(prog.nodes)
    weights = list(prog.weights)
    for idx, nd in enumerate(nodes):
        if nd.op == "SCAN" and mark_name in nd.data.mark_names:
            sub_lowered = _lower_mark_dual(nd.data.body_prog, mark_name, order)
            nodes[idx] = replace(nd, data=replace(nd.data, body_prog=sub_lowered))
    roots = [(nid, Fraction(1)) for name, nid in prog.marks if name == mark_name]
    if roots:
        const_acc, term_coeffs = _decompose_additive_terms(nodes, roots)
        if const_acc != 0:
            c_nid = len(nodes)
            nodes.append(
                Node(nid=c_nid, op="CONST", args=(), data=Dual.exp_linear(const_acc, order))
            )
            weights.append(c_nid)
        for nid, coeff in sorted(term_coeffs.items()):
            call_nid = len(nodes)
            nodes.append(
                Node(
                    nid=call_nid,
                    op="CALL",
                    args=(nid,),
                    data=(lambda v, _c=coeff, _o=order: _dual_exp_term(v, _c, _o)),
                )
            )
            weights.append(call_nid)
    return replace(prog, nodes=tuple(nodes), weights=tuple(weights), graph_constraints=())


def _lower_marks_bivar(
    prog: TracedProgram,
    mark_x: str | None,
    mark_y: str | None,
) -> TracedProgram:
    """Recursively lower `mark_x` / `mark_y` inside `SCAN` bodies into BivariateDual weights."""
    if mark_x is None and mark_y is None:
        return prog
    nodes = list(prog.nodes)
    weights = list(prog.weights)
    for idx, nd in enumerate(nodes):
        if nd.op == "SCAN":
            m_set = set(nd.data.mark_names)
            sub_x = mark_x if (mark_x is not None and mark_x in m_set) else None
            sub_y = mark_y if (mark_y is not None and mark_y in m_set) else None
            if sub_x is not None or sub_y is not None:
                sub_lowered = _lower_marks_bivar(nd.data.body_prog, sub_x, sub_y)
                nodes[idx] = replace(nd, data=replace(nd.data, body_prog=sub_lowered))
    roots_x = [(nid, Fraction(1)) for name, nid in prog.marks if mark_x is not None and name == mark_x]
    roots_y = [(nid, Fraction(1)) for name, nid in prog.marks if mark_y is not None and name == mark_y]
    if roots_x or roots_y:
        const_x, terms_x = _decompose_additive_terms(nodes, roots_x)
        const_y, terms_y = _decompose_additive_terms(nodes, roots_y)
        if const_x != 0 or const_y != 0:
            c_nid = len(nodes)
            nodes.append(
                Node(nid=c_nid, op="CONST", args=(), data=BivariateDual.factor_xy(const_x, const_y))
            )
            weights.append(c_nid)
        for nid in sorted(set(terms_x) | set(terms_y)):
            cx = terms_x.get(nid, Fraction(0))
            cy = terms_y.get(nid, Fraction(0))
            call_nid = len(nodes)
            if cx != 0 and cy == 0:
                fn_w: Callable[[Any], BivariateDual] = lambda v, _cx=cx: _bivar_x(v, _cx)
            elif cx == 0 and cy != 0:
                fn_w = lambda v, _cy=cy: _bivar_y(v, _cy)
            else:
                fn_w = lambda v, _cx=cx, _cy=cy: _bivar_xy(v, _cx, _cy)
            nodes.append(Node(nid=call_nid, op="CALL", args=(nid,), data=fn_w))
            weights.append(call_nid)
    return replace(prog, nodes=tuple(nodes), weights=tuple(weights), graph_constraints=())


def _resolve_output_or_mark_spec(
    traced: TracedProgram,
    fn: Callable[[Any], Any] | str | None,
    mark: str | None,
) -> tuple[TracedProgram, str | None]:
    if mark is not None and fn is not None:
        raise ValueError("Pass at most one of `fn` or `mark`.")
    if mark is not None:
        return traced, mark
    if isinstance(fn, str):
        mark_names = _all_mark_names(traced)
        is_dict_key = (
            traced.output_structure is not None
            and traced.output_structure[0] == "DICT"
            and fn in traced.output_structure[1][0]
        )
        if fn in mark_names and not is_dict_key:
            return traced, fn
        if is_dict_key:
            return extend_select(traced, fn), None
        if fn in mark_names:
            return traced, fn
        raise ValueError(f"Unknown mark or dict output key {fn!r}.")
    if fn is not None:
        return extend_select(traced, fn), None
    return traced, None


def moments(
    prog: Program,
    *,
    order: int = 2,
    mark: str | None = None,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    planner: str = "auto",
    _plan_cache: dict[tuple[Any, ...], CompiledPlan] | None = None,
) -> MomentsResult:
    """Compute exact moments E[X], Var[X], skewness, kurtosis in a single pass via Q[eps]/(eps^(k+1)).

    When `mark` is given, computes moments of the named `tw.mark(name, expr)` additive
    statistic directly in `run_forward()`. Otherwise computes moments of the program's
    numeric return value without materializing `dist()`.
    """
    if type(order) is not int or order < 1:
        raise ValueError("moments() order must be a positive integer")
    traced = trace(prog)

    if mark is not None:
        root_nids = _mark_root_nids(traced, mark)
        roots = [(nid, Fraction(1)) for nid in root_nids]
    else:
        if traced.output_nid is None:
            raise ValueError("moments() requires the program to return a value (or pass mark=...).")
        if traced.output_structure is not None and traced.output_structure[0] != "EXPR":
            raise TypeError(
                "moments() requires a numeric scalar output (or pass mark=... / use .select(...))."
            )
        roots = [(traced.output_nid, Fraction(1))]

    cached_output_plan: CompiledPlan | None = None
    if mark is None and _plan_cache is not None:
        cached_output_plan = _plan_cache.get((True, False, True, True, planner))

    if cached_output_plan is not None:
        res_map = run_forward(
            cached_output_plan,
            DualSemiring(order, nonnegative_weights=True),
            terminal_weight_fn=(lambda v, _o=order: _dual_exp_term(v, Fraction(1), _o)),
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            query="moments",
        )
    else:
        cache_key = ("moments", mark, order, planner)
        compiled = _plan_cache.get(cache_key) if _plan_cache is not None else None
        if compiled is None:
            if mark is not None and any(
                nd.op == "SCAN" and mark in nd.data.mark_names for nd in traced.nodes
            ):
                lowered = _lower_mark_dual(traced, mark, order)
            else:
                const_acc, term_coeffs = _decompose_additive_terms(traced.nodes, roots)
                nodes = list(traced.nodes)
                weights = list(traced.weights)

                if const_acc != 0:
                    c_nid = len(nodes)
                    nodes.append(
                        Node(nid=c_nid, op="CONST", args=(), data=Dual.exp_linear(const_acc, order))
                    )
                    weights.append(c_nid)

                for nid, coeff in sorted(term_coeffs.items()):
                    call_nid = len(nodes)
                    nodes.append(
                        Node(
                            nid=call_nid,
                            op="CALL",
                            args=(nid,),
                            data=(lambda v, _c=coeff, _o=order: _dual_exp_term(v, _c, _o)),
                        )
                    )
                    weights.append(call_nid)

                lowered = replace(
                    traced,
                    nodes=tuple(nodes),
                    weights=tuple(weights),
                    graph_constraints=(),
                )
            compiled = compile_program(
                lowered,
                keep_output=False,
                planner=planner,
            )
            if _plan_cache is not None:
                _plan_cache[cache_key] = compiled
        res_map = run_forward(
            compiled,
            DualSemiring(order, nonnegative_weights=True),
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            query="moments",
        )
    total_dual = res_map.get(())
    if total_dual is None or total_dual.coeffs[0] == 0:
        raise ValueError("Cannot compute moments for a program with zero valid paths.")

    z0 = total_dual.coeffs[0]
    raw_list: list[Fraction] = []
    fact = 1
    for k in range(1, order + 1):
        fact *= k
        raw_list.append(total_dual.coeffs[k] * fact / z0)

    mean_val = raw_list[0]
    var_val: Fraction | None = None
    std_val: float | None = None
    skew_val: float | None = None
    kurt_val: float | None = None

    if order >= 2:
        var_val = raw_list[1] - mean_val * mean_val
        std_val = math.sqrt(max(0.0, float(var_val)))
    if order >= 3 and var_val is not None and var_val > 0:
        mu3 = raw_list[2] - 3 * mean_val * raw_list[1] + 2 * (mean_val**3)
        assert std_val is not None
        skew_val = float(mu3) / (std_val**3)
    if order >= 4 and var_val is not None and var_val > 0:
        mu4 = (
            raw_list[3]
            - 4 * mean_val * raw_list[2]
            + 6 * (mean_val**2) * raw_list[1]
            - 3 * (mean_val**4)
        )
        kurt_val = float(mu4) / (float(var_val) ** 2) - 3.0

    return MomentsResult(
        raw=tuple(raw_list),
        mean=mean_val,
        variance=var_val,
        std=std_val,
        skewness=skew_val,
        kurtosis=kurt_val,
    )


def expect(
    prog: Program,
    fn: Callable[[Any], Any] | str | None = None,
    *,
    mark: str | None = None,
    exact: bool = True,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    planner: str = "auto",
    _plan_cache: dict[tuple[Any, ...], CompiledPlan] | None = None,
) -> Fraction | float:
    """Exact conditional mean E[X | constraints] in a single pass via dual numbers."""
    traced = trace(prog)
    target, resolved_mark = _resolve_output_or_mark_spec(traced, fn, mark)
    m = moments(
        target,
        order=1,
        mark=resolved_mark,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        planner=planner,
        _plan_cache=None if (fn is not None or resolved_mark is not None) else _plan_cache,
    ).mean
    return m if exact else float(m)


def mean(
    prog: Program,
    fn: Callable[[Any], Any] | str | None = None,
    *,
    mark: str | None = None,
    exact: bool = True,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    planner: str = "auto",
    _plan_cache: dict[tuple[Any, ...], CompiledPlan] | None = None,
) -> Fraction | float:
    """Alias for `expect()`: exact single-pass conditional mean E[X | constraints]."""
    return expect(
        prog,
        fn,
        mark=mark,
        exact=exact,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        planner=planner,
        _plan_cache=_plan_cache,
    )


def variance(
    prog: Program,
    fn: Callable[[Any], Any] | str | None = None,
    *,
    mark: str | None = None,
    exact: bool = True,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    planner: str = "auto",
    _plan_cache: dict[tuple[Any, ...], CompiledPlan] | None = None,
) -> Fraction | float:
    """Exact conditional population variance in a single pass via dual numbers."""
    traced = trace(prog)
    target, resolved_mark = _resolve_output_or_mark_spec(traced, fn, mark)
    result = moments(
        target,
        order=2,
        mark=resolved_mark,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        planner=planner,
        _plan_cache=None if (fn is not None or resolved_mark is not None) else _plan_cache,
    ).variance
    assert result is not None
    return result if exact else float(result)


def _bivar_x(val: Any, cx: Fraction) -> BivariateDual:
    return BivariateDual.factor_x(cx * _to_fraction_scalar(val))


def _bivar_y(val: Any, cy: Fraction) -> BivariateDual:
    return BivariateDual.factor_y(cy * _to_fraction_scalar(val))


def _bivar_xy(val: Any, cx: Fraction, cy: Fraction) -> BivariateDual:
    fv = _to_fraction_scalar(val)
    return BivariateDual.factor_xy(cx * fv, cy * fv)


def covariance(
    prog: Program,
    x: Callable[[Any], Any] | str | None = None,
    y: Callable[[Any], Any] | str | None = None,
    *,
    exact: bool = True,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    planner: str = "auto",
) -> Fraction | float:
    """Exact conditional covariance Cov(X, Y | constraints) in a single pass via bivariate duals.

    `x` and `y` may each be:
    - a `tw.mark()` name (`str`),
    - a key in a dict-valued model output (`str`),
    - a callable `fn(output) -> numeric_expr`, or
    - both omitted (`None`) when the program returns a 2-tuple / 2-list `(X, Y)`.
    """
    if (x is None) != (y is None):
        raise ValueError("covariance() requires either both `x` and `y`, or neither (for a 2-tuple output).")
    traced = trace(prog)
    builder = ProgramBuilder.from_traced(traced)
    mark_names = _all_mark_names(traced)
    scan_mark_x: str | None = None
    scan_mark_y: str | None = None
    sym_out: Any = None
    has_sym_out = False

    def _get_sym_out() -> Any:
        nonlocal sym_out, has_sym_out
        if not has_sym_out:
            if traced.output_nid is None:
                raise ValueError("covariance() requires the program to return a value when projecting outputs.")
            sym_out = rebuild_symbolic_output(builder, traced.output_structure)
            has_sym_out = True
        return sym_out

    def _resolve_roots(spec: Callable[[Any], Any] | str, which: str) -> list[tuple[int, Fraction]]:
        nonlocal scan_mark_x, scan_mark_y
        if isinstance(spec, str):
            is_dict_key = (
                traced.output_structure is not None
                and traced.output_structure[0] == "DICT"
                and spec in traced.output_structure[1][0]
            )
            if spec in mark_names and not is_dict_key:
                if which == "x":
                    scan_mark_x = spec
                else:
                    scan_mark_y = spec
                return [(nid, Fraction(1)) for nid in _mark_root_nids(traced, spec)]
            if is_dict_key:
                val = _get_sym_out()[spec]
                nid, st = _extract_output(builder, val)
                if nid is None or (st is not None and st[0] != "EXPR"):
                    raise TypeError(f"covariance() target {spec!r} must be a numeric scalar expression.")
                return [(nid, Fraction(1))]
            if spec in mark_names:
                if which == "x":
                    scan_mark_x = spec
                else:
                    scan_mark_y = spec
                return [(nid, Fraction(1)) for nid in _mark_root_nids(traced, spec)]
            raise ValueError(f"Unknown mark or dict output key {spec!r}.")
        if callable(spec):
            val = spec(_get_sym_out())
            nid, st = _extract_output(builder, val)
            if nid is None or (st is not None and st[0] != "EXPR"):
                raise TypeError("covariance() callable must return a numeric scalar expression.")
            return [(nid, Fraction(1))]
        raise TypeError("covariance() targets must be mark names, dict keys, or callables.")

    token = _ACTIVE_BUILDER.set(builder)
    try:
        if x is None and y is None:
            if (
                traced.output_structure is None
                or traced.output_structure[0] not in ("TUPLE", "LIST")
                or len(traced.output_structure[1]) != 2
            ):
                raise ValueError(
                    "covariance() without explicit x, y requires the program to return a 2-tuple `(X, Y)`."
                )
            s0, s1 = traced.output_structure[1]
            if s0 is None or s0[0] != "EXPR" or s1 is None or s1[0] != "EXPR":
                raise TypeError("covariance() requires both elements of `(X, Y)` to be numeric scalars.")
            roots_x = [(s0[1], Fraction(1))]
            roots_y = [(s1[1], Fraction(1))]
        else:
            assert x is not None and y is not None
            roots_x = _resolve_roots(x, "x")
            roots_y = _resolve_roots(y, "y")
    finally:
        _ACTIVE_BUILDER.reset(token)

    const_x, terms_x = _decompose_additive_terms(builder.nodes, roots_x)
    const_y, terms_y = _decompose_additive_terms(builder.nodes, roots_y)

    nodes = list(builder.nodes)
    weights = list(builder.weights)

    if scan_mark_x is not None or scan_mark_y is not None:
        for idx, nd in enumerate(nodes):
            if nd.op == "SCAN":
                m_set = set(nd.data.mark_names)
                sx = scan_mark_x if (scan_mark_x is not None and scan_mark_x in m_set) else None
                sy = scan_mark_y if (scan_mark_y is not None and scan_mark_y in m_set) else None
                if sx is not None or sy is not None:
                    sub_low = _lower_marks_bivar(nd.data.body_prog, sx, sy)
                    nodes[idx] = replace(nd, data=replace(nd.data, body_prog=sub_low))

    if const_x != 0 or const_y != 0:
        c_nid = len(nodes)
        nodes.append(
            Node(nid=c_nid, op="CONST", args=(), data=BivariateDual.factor_xy(const_x, const_y))
        )
        weights.append(c_nid)

    all_nids = sorted(set(terms_x) | set(terms_y))
    for nid in all_nids:
        cx = terms_x.get(nid, Fraction(0))
        cy = terms_y.get(nid, Fraction(0))
        call_nid = len(nodes)
        if cx != 0 and cy == 0:
            fn_w: Callable[[Any], BivariateDual] = lambda v, _cx=cx: _bivar_x(v, _cx)
        elif cx == 0 and cy != 0:
            fn_w = lambda v, _cy=cy: _bivar_y(v, _cy)
        else:
            fn_w = lambda v, _cx=cx, _cy=cy: _bivar_xy(v, _cx, _cy)
        nodes.append(Node(nid=call_nid, op="CALL", args=(nid,), data=fn_w))
        weights.append(call_nid)

    lowered = replace(
        traced,
        nodes=tuple(nodes),
        requires=tuple(builder.requires),
        weights=tuple(weights),
        observations=tuple(builder.observations),
        graph_constraints=(),
    )
    compiled = compile_program(lowered, keep_output=False, planner=planner)
    res_map = run_forward(
        compiled,
        BivariateDualSemiring(nonnegative_weights=True),
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        query="covariance",
    )
    bd = res_map.get(())
    if bd is None or bd.c0 == 0:
        raise ValueError("Cannot compute covariance for a program with zero valid paths.")
    ex = bd.c1 / bd.c0
    ey = bd.c2 / bd.c0
    exy = bd.c12 / bd.c0
    cov = exy - ex * ey
    return cov if exact else float(cov)


def cdf(
    prog: Program,
    *,
    exact: bool = False,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    _plan_cache: dict[tuple[Any, ...], CompiledPlan] | None = None,
) -> dict[Any, Fraction | float]:
    """Cumulative probability P(X <= x) at each output, in ascending order."""
    result = {}
    total = Fraction(0)
    for x, p in sorted(
        dist(
            prog,
            exact=True,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            _plan_cache=_plan_cache,
        ).items()
    ):
        total += p
        result[x] = total if exact else float(total)
    return result


def quantile(
    prog: Program,
    q: float | Fraction,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    _plan_cache: dict[tuple[Any, ...], CompiledPlan] | None = None,
) -> Any:
    """Smallest supported value whose cumulative probability reaches q."""
    if not 0 <= q <= 1:
        raise ValueError("quantile() q must be in [0, 1]")
    target = Fraction(str(q)) if isinstance(q, float) else Fraction(q)
    for x, p in cdf(
        prog,
        exact=True,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        _plan_cache=_plan_cache,
    ).items():
        if p >= target:
            return x
    raise ValueError("Cannot compute a quantile with zero valid paths")


def _entropy(probs: Mapping[Any, Fraction | float]) -> float:
    return math.fsum(-float(p) * math.log2(float(p)) for p in probs.values() if float(p) > 0)


def entropy(
    prog: Program,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    _plan_cache: dict[tuple[Any, ...], CompiledPlan] | None = None,
) -> float:
    """Shannon entropy in bits of the conditional output distribution."""
    probs = dist(
        prog,
        exact=True,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        _plan_cache=_plan_cache,
    )
    if not probs:
        raise ValueError("Cannot compute entropy with zero valid paths")
    return _entropy(probs)


def best(
    prog: Program,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    return_stats: bool = False,
) -> BestResult | tuple[BestResult, ExecutionStats]:
    """Compute exact optimal value and strategy for programs using `decide()`."""
    traced = trace(prog)
    return run_expectimax(
        traced,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        return_stats=return_stats,
    )


@dataclass(frozen=True)
class LeakageReport:
    """Exact Quantitative Information Flow (QIF) leakage report in bits."""

    prior_entropy: float
    posterior_entropy: float
    shannon_leakage: float
    min_entropy_leakage: float
    prior_vulnerability: float
    bayes_vulnerability: float


def leakage(
    prog: Program,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> LeakageReport:
    """Exact Shannon & min-entropy leakage for a program returning `(secret, public)`.

    Computes exact mutual information I(S; O), posterior entropy H(S | O),
    Smith's multiplicative min-entropy leakage, and optimal Bayes guessing probability.
    """
    joint_dist = dist(
        prog,
        exact=True,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )
    if not joint_dist:
        raise ValueError("Cannot compute leakage for a program with zero valid paths.")

    p_secret: dict[Any, Fraction] = {}
    p_obs: dict[Any, Fraction] = {}
    max_joint_by_obs: dict[Any, Fraction] = {}

    for key, p in joint_dist.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError("leakage() expects the program to return a `(secret, public)` 2-tuple.")
        s, o = key
        p_secret[s] = p_secret.get(s, Fraction(0)) + p
        p_obs[o] = p_obs.get(o, Fraction(0)) + p
        prev_max = max_joint_by_obs.get(o)
        if prev_max is None or p > prev_max:
            max_joint_by_obs[o] = p

    h_s = _entropy(p_secret)
    h_o = _entropy(p_obs)
    h_so = _entropy(joint_dist)
    h_s_given_o = max(0.0, h_so - h_o)
    mi = max(0.0, h_s - h_s_given_o)

    prior_vuln = float(max(p_secret.values()))
    bayes_vuln = float(sum(max_joint_by_obs.values(), Fraction(0)))
    min_leak = math.log2(bayes_vuln / prior_vuln) if prior_vuln > 0 else 0.0

    return LeakageReport(
        prior_entropy=h_s,
        posterior_entropy=h_s_given_o,
        shannon_leakage=mi,
        min_entropy_leakage=max(0.0, min_leak),
        prior_vulnerability=prior_vuln,
        bayes_vulnerability=bayes_vuln,
    )


def _coerce_probability_param(val: int | float | Fraction, name: str) -> Fraction:
    if isinstance(val, bool) or not isinstance(val, (int, float, Fraction)):
        raise TypeError(f"what_if() probability for {name!r} must be a real number in [0, 1]")
    if isinstance(val, float) and not math.isfinite(val):
        raise ValueError(f"what_if() probability for {name!r} must be finite and in [0, 1]")
    fp = val if isinstance(val, Fraction) else Fraction(str(val)) if isinstance(val, float) else Fraction(val)
    if not 0 <= fp <= 1:
        raise ValueError(f"what_if() probability for {name!r} must be in [0, 1], got {val!r}")
    return fp


@dataclass(frozen=True)
class SensitivityEntry:
    """Exact marginal sensitivity of P(E) with respect to one independent Bernoulli choice."""

    name: str
    p: Fraction | float
    derivative: Fraction | float
    prob_if_1: Fraction | float
    prob_if_0: Fraction | float
    elasticity: Fraction | float | None
    _exact_p0: Fraction = Fraction(0)
    _exact_p1: Fraction = Fraction(0)
    _exact: bool = True

    def what_if(
        self,
        new_p: int | float | Fraction,
        *,
        exact: bool | None = None,
    ) -> Fraction | float:
        """Exact P(E) when this parameter is replaced by `new_p` (via multilinearity)."""
        fp = _coerce_probability_param(new_p, self.name)
        val = (1 - fp) * self._exact_p0 + fp * self._exact_p1
        use_exact = self._exact if exact is None else exact
        return val if use_exact else float(val)


class SensitivityReport(Mapping[str, Fraction | float]):
    """Exact single-pass parameter sensitivity report for independent Bernoulli choices.

    Mapping-compatible: `report[name]` returns the exact derivative
    `dP(E)/dp_name = P(E | X_name = 1) - P(E | X_name = 0)`.
    """

    __slots__ = ("_prob", "_entries", "_exact")

    def __init__(
        self,
        prob: Fraction,
        entries: Mapping[str, SensitivityEntry],
        *,
        exact: bool = True,
    ) -> None:
        self._prob: Fraction = prob
        self._entries: dict[str, SensitivityEntry] = dict(entries)
        self._exact: bool = exact

    @property
    def prob(self) -> Fraction | float:
        """Baseline probability P(E) under current parameter values."""
        return self._prob if self._exact else float(self._prob)

    @property
    def entries(self) -> dict[str, SensitivityEntry]:
        """Per-parameter `SensitivityEntry` details in trace order."""
        return dict(self._entries)

    @property
    def is_exact(self) -> bool:
        """Whether numeric values are returned as exact `Fraction`s (True) or `float`s."""
        return self._exact

    def __getitem__(self, name: str) -> Fraction | float:
        return self._entries[name].derivative

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def entry(self, name: str) -> SensitivityEntry:
        """Return full `SensitivityEntry` details for parameter `name`."""
        return self._entries[name]

    def what_if(
        self,
        *args: Any,
        exact: bool | None = None,
        **changes: int | float | Fraction,
    ) -> Fraction | float:
        """Exact P(E) after changing a single Bernoulli parameter via multilinearity.

        Accepts either `report.what_if(edge_0=0.95)` or `report.what_if("edge_0", 0.95)`.
        """
        if args:
            if len(args) != 2 or changes:
                raise ValueError(
                    "what_if() accepts either a single keyword `name=new_p` or positional `(name, new_p)`."
                )
            name, new_p = args
            if not isinstance(name, str):
                raise TypeError("what_if() parameter name must be a string")
        else:
            if len(changes) != 1:
                raise ValueError(
                    "what_if() computes exact single-parameter perturbations via multilinearity; "
                    f"pass exactly 1 parameter (got {len(changes)})."
                )
            (name, new_p), = changes.items()
        if name not in self._entries:
            raise KeyError(f"Unknown Bernoulli parameter {name!r}")
        return self._entries[name].what_if(new_p, exact=self._exact if exact is None else exact)

    def top(
        self,
        k: int | None = None,
        *,
        by: Literal["abs", "derivative", "elasticity"] = "abs",
    ) -> list[SensitivityEntry]:
        """Return parameters ranked by influence (most influential first)."""
        if by == "abs":
            key_fn = lambda e: (abs(e.derivative), e.name)
        elif by == "derivative":
            key_fn = lambda e: (e.derivative, e.name)
        elif by == "elasticity":
            key_fn = lambda e: (abs(e.elasticity) if e.elasticity is not None else -1.0, e.name)
        else:
            raise ValueError("top() `by` must be 'abs', 'derivative', or 'elasticity'")
        ranked = sorted(self._entries.values(), key=key_fn, reverse=True)
        if k is not None:
            return ranked[:k]
        return ranked

    def summary(self, *, top: int = 10) -> str:
        """Render a ranked plain-text sensitivity table."""
        p_str = str(self._prob) if self._exact and self._prob.denominator <= 10**6 else f"{float(self._prob):.6g}"
        lines = [f"SensitivityReport(P(E) = {p_str}, params = {len(self._entries)})"]
        ranked = self.top(top)
        if not ranked:
            lines.append("  (no independent Bernoulli parameters)")
            return "\n".join(lines)
        w_name = max(len("parameter"), max(len(e.name) for e in ranked))
        lines.append(f"  {'parameter':<{w_name}}  {'p':>8}  {'dP/dp':>11}  {'P(E|1)':>10}  {'P(E|0)':>10}")
        for e in ranked:
            lines.append(
                f"  {e.name:<{w_name}}  {float(e.p):>8.4g}  {float(e.derivative):>+11.6g}  "
                f"{float(e.prob_if_1):>10.6g}  {float(e.prob_if_0):>10.6g}"
            )
        if len(self._entries) > len(ranked):
            lines.append(f"  … +{len(self._entries) - len(ranked)} more parameters")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return f"SensitivityReport(prob={self.prob!r}, params={len(self._entries)})"


def sensitivity(
    prog: Program,
    *,
    exact: bool = False,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    planner: str = "auto",
    return_stats: bool = False,
) -> SensitivityReport | tuple[SensitivityReport, ExecutionStats]:
    """Compute exact marginal sensitivities `dP(E)/dp_i` for every Bernoulli choice in one pass."""
    traced = trace(prog)
    variables = _variables(traced)
    if return_stats:
        (base_prob, raw_map), stats = run_sensitivity(
            traced,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            planner=planner,
            return_stats=True,
        )
    else:
        base_prob, raw_map = run_sensitivity(
            traced,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            planner=planner,
        )

    entries: dict[str, SensitivityEntry] = {}
    for name, nid in variables.items():
        if nid not in raw_map:
            continue
        p_i, p0, p1 = raw_map[nid]
        deriv = p1 - p0
        elast_exact = (p_i * deriv / base_prob) if base_prob > 0 else None
        entries[name] = SensitivityEntry(
            name=name,
            p=p_i if exact else float(p_i),
            derivative=deriv if exact else float(deriv),
            prob_if_1=p1 if exact else float(p1),
            prob_if_0=p0 if exact else float(p0),
            elasticity=(
                None
                if elast_exact is None
                else (elast_exact if exact else float(elast_exact))
            ),
            _exact_p0=p0,
            _exact_p1=p1,
            _exact=exact,
        )
    report = SensitivityReport(base_prob, entries, exact=exact)
    return (report, stats) if return_stats else report
