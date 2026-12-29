"""Public exact queries on traced programs, `@tw.model` objects, and model functions."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, Literal

from twofoil.compiler import (
    CompiledPlan,
    _estimate_all_node_bits,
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
    ExecutionStats,
    _NonNegIntSemiring,
    _prepare_scaled_int_masses,
    _StatsTracker,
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
from twofoil.ir import Node, TracedProgram, trace
from twofoil.model import Model, extend_given, extend_select
from twofoil.semirings import (
    Dual,
    DualSemiring,
    ModPSemiring,
    Poly,
    PolySemiring,
    ProbabilitySemiring,
)

Program = Callable[[], Any] | TracedProgram | Model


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
    }
    if query not in strategies:
        raise ValueError(f"Unknown query. Choose from {', '.join(strategies)}")
    if query == "dist" and traced.output_nid is None:
        raise ValueError("dist() requires an output")
    if decisions and query in ("count", "prob", "dist", "sample", "marginals"):
        raise TypeError(f"{query}() does not support decide()")
    paths = math.prod(len(n.data[0]) for n in branches)
    model = f"Model: {len(branches) - decisions} choices, {decisions} decisions, {len(traced.requires)} constraints"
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
                f"Unconstrained paths: {_path_size(paths)}",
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
                f"Unconstrained paths: {_path_size(paths)}",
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
            use_abelian_pass=query != "best",
            use_geometric_planner=query != "best",
            keep_assignments=query == "marginals",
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
        f"Unconstrained paths: {_path_size(paths)}",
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

    if return_stats:
        raw, stats = run_forward(
            compiled,
            ProbabilitySemiring(),
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            query="dist",
            return_stats=True,
        )
    else:
        raw = run_forward(
            compiled,
            ProbabilitySemiring(),
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            query="dist",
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


def marginals(
    prog: Program,
    *,
    exact: bool = False,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    return_stats: bool = False,
) -> dict[str, Distribution] | tuple[dict[str, Distribution], ExecutionStats]:
    """All choice posteriors using one shared forward-backward computation."""
    traced = trace(prog)
    variables = _variables(traced)
    t_plan = time.perf_counter() if return_stats else 0.0
    mt = plan_matrix_tree(traced)
    if mt is not None:
        plan_dt = (time.perf_counter() - t_plan) if return_stats else 0.0
        t_exec = time.perf_counter() if return_stats else 0.0
        result = matrix_tree_marginals(traced, mt)
        out = _wrap_marginals(
            {
                name: {v: p if exact else float(p) for v, p in result[nid].items()}
                for name, nid in variables.items() if nid in result
            },
            exact=exact,
        )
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
        out = _wrap_marginals(
            {
                name: {v: p if exact else float(p) for v, p in result[nid].items()}
                for name, nid in variables.items() if nid in result
            },
            exact=exact,
        )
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
            return_stats=True,
        )
    else:
        result = run_marginals(
            traced,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
        )
    out = _wrap_marginals(
        {
            name: {v: p if exact else float(p) for v, p in result[nid].items()}
            for name, nid in variables.items() if nid in result
        },
        exact=exact,
    )
    return (out, stats) if return_stats else out


def sample(
    prog: Program,
    n: int = 1,
    *,
    seed: int | None = None,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    return_stats: bool = False,
) -> list[Any] | tuple[list[Any], ExecutionStats]:
    """Draw `n` exact, independent samples from the program's valid execution paths."""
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
        seed=seed,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        return_stats=return_stats,
    )


def gf(
    prog: Program,
    *,
    exact_rational: bool = False,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    planner: str = "auto",
    return_stats: bool = False,
    _plan_cache: dict[tuple[Any, ...], CompiledPlan] | None = None,
) -> Poly | tuple[Poly, ExecutionStats]:
    """Compute the exact multivariate generating function accumulated by `weight(symbol(...))`."""
    traced = trace(prog)
    compiled = _compile_cached(
        traced,
        keep_output=False,
        planner=planner,
        _plan_cache=_plan_cache,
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


def moments(
    prog: Program,
    *,
    order: int = 2,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    _plan_cache: dict[tuple[Any, ...], CompiledPlan] | None = None,
) -> MomentsResult:
    """Compute exact moments E[X], Var[X], skewness, kurtosis via dual numbers Q[eps]/(eps^(k+1))."""
    if order < 1:
        raise ValueError("moments() order must be >= 1")
    d = dist(
        prog,
        exact=True,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        _plan_cache=_plan_cache,
    )
    if not d:
        raise ValueError("Cannot compute moments for a program with zero valid paths.")

    semiring = DualSemiring(order)
    total_dual = semiring.zero
    for x, p in d.items():
        px = Dual.constant(p, order)
        total_dual = semiring.add(total_dual, semiring.mul(px, Dual.exp_linear(x, order)))

    z0 = total_dual.coeffs[0]
    if z0 == 0:
        raise ValueError("Cannot compute moments for a program with zero valid paths.")

    raw_list: list[Fraction] = []
    fact = 1
    for k in range(1, order + 1):
        fact *= k
        raw_list.append(total_dual.coeffs[k] * fact / z0)

    mean = raw_list[0]
    variance: Fraction | None = None
    std: float | None = None
    skewness: float | None = None
    kurtosis: float | None = None

    if order >= 2:
        variance = raw_list[1] - mean * mean
        std = math.sqrt(max(0.0, float(variance)))
    if order >= 3 and variance is not None and variance > 0:
        mu3 = raw_list[2] - 3 * mean * raw_list[1] + 2 * (mean**3)
        skewness = float(mu3) / (std**3)
    if order >= 4 and variance is not None and variance > 0:
        mu4 = (
            raw_list[3]
            - 4 * mean * raw_list[2]
            + 6 * (mean**2) * raw_list[1]
            - 3 * (mean**4)
        )
        kurtosis = float(mu4) / (float(variance) ** 2) - 3.0

    return MomentsResult(
        raw=tuple(raw_list),
        mean=mean,
        variance=variance,
        std=std,
        skewness=skewness,
        kurtosis=kurtosis,
    )


def expect(
    prog: Program,
    fn: Callable[[Any], Any] | str | None = None,
    *,
    exact: bool = True,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    _plan_cache: dict[tuple[Any, ...], CompiledPlan] | None = None,
) -> Fraction | float:
    """Exact conditional mean E[fn(output) | constraints] (or E[output | constraints])."""
    target: Program = prog
    cache = _plan_cache
    if fn is not None:
        target = extend_select(trace(prog), fn)
        cache = None
    m = moments(
        target,
        order=1,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        _plan_cache=cache,
    ).mean
    return m if exact else float(m)


def variance(
    prog: Program,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    _plan_cache: dict[tuple[Any, ...], CompiledPlan] | None = None,
) -> Fraction:
    """Exact conditional population variance of the numeric output."""
    result = moments(
        prog,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        _plan_cache=_plan_cache,
    ).variance
    assert result is not None
    return result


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
