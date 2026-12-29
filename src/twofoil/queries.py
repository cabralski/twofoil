"""Public queries on traced programs and zero-argument model functions."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, Literal

from twofoil.compiler import (
    VALID_BACKENDS,
    BackendCandidate,
    CompiledPlan,
    _estimate_all_node_bits,
    compile_program,
)
from twofoil.compress import run_factored_forward
from twofoil.engine import (
    DEFAULT_MAX_FRONTIER_STATES,
    ApproxResult,
    BestResult,
    CutCompressionEvent,
    ExecutionStats,
    FrontierTooWideError,
    _NonNegIntSemiring,
    _prepare_scaled_int_masses,
    _StatsTracker,
    check_plan_budget,
    count_blocks,
    count_bound,
    repeated_blocks,
    resolve_frontier_limit,
    run_approx_forward,
    run_crt_count,
    run_expectimax,
    run_extreme,
    run_forward,
    run_marginals,
    run_ntt_fastpath_dist,
    run_sample,
    run_sliced_count,
    run_sliced_dist,
    run_sliced_gf,
    run_sliced_prob,
    run_solutions,
)
from twofoil.forest import (
    contract_forest,
    dist_forest,
    marginals_forest,
    plan_forest,
    prob_forest,
    sample_forest,
)
from twofoil.geometry import assess_cut_compression
from twofoil.graph import (
    diagnose_graph_constraint,
    matrix_tree_count,
    matrix_tree_marginals,
    matrix_tree_prob,
    plan_matrix_tree,
)
from twofoil.ir import Node, TracedProgram, trace
from twofoil.semirings import (
    Dual,
    DualSemiring,
    ExactIntSemiring,
    FractionSemiring,
    ModPSemiring,
    Poly,
    PolySemiring,
    ProbabilitySemiring,
)
from twofoil.native import (
    is_native_enabled,
    native_available,
)
from twofoil.tensor import (
    compile_dense_plan,
    run_dense_count,
    run_dense_dist,
    run_dense_prob,
)
from twofoil.treecompiler import compile_tree_program
from twofoil.treeengine import (
    run_tree_count,
    run_tree_dist,
    run_tree_gf,
    run_tree_marginals,
    run_tree_prob,
    run_tree_sample,
)

Program = Callable[[], Any] | TracedProgram


def plan(
    prog: Program,
    *,
    keep_output: bool = True,
    planner: str = "auto",
    backend: str = "auto",
    preprocess: bool | str = "auto",
    trials: int = 64,
    radius: int = 3,
    seed: int = 0,
    planning_budget_ms: float | None = None,
) -> CompiledPlan:
    """Compile a program and return its sweep / unified backend plan and diagnostics.

    Supported ``backend`` modes:
    - ``"auto"`` (default): evaluates frontier DP, tree decomposition, and dynamic
      factored frontier side-by-side and automatically selects the best exact backend.
    - ``"frontier"``: linear frontier DP.
    - ``"tree"``: general bounded-treewidth junction-tree contraction.
    - ``"factored"``: dynamic sparse factored frontier contraction.
    - ``"native"``: require Rust frontier execution for count, prob or dist.
    - ``"dense"``: contract dense factors for count, prob or dist.
    - ``"circuit"``: knowledge compilation into a canonical smooth d-DNNF / BDD circuit.

    Supported ``planner`` modes:
    - ``"auto"`` (default): combines trace, 2D spectral/perimeter sweep,
      Abelian trellis, greedy, min-fill, correlated Gaussian sweeps, and
      bounded local refinement (or time-budgeted optimization when
      ``planning_budget_ms`` is set).
    - ``"light"`` / ``"heavy"``: ArcTN-inspired time-budgeted linear-order
      optimization tiers (default budgets 40 ms / 500 ms via
      ``planning_budget_ms``).
    - ``"gaussian"``: correlated neighborhood Gaussian sweep planner
      (controlled by ``trials``, ``radius``, and ``seed``).
    - ``"geometric"``, ``"greedy"``, ``"min_fill"``, ``"trace"`` / ``"none"``.
    """
    traced = trace(prog)
    return compile_program(
        traced,
        keep_output=keep_output,
        planner=planner,
        backend=backend,
        preprocess=preprocess,
        trials=trials,
        radius=radius,
        seed=seed,
        planning_budget_ms=planning_budget_ms,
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
    """Check whether linear repeated blocks have a tiny transition table (<= 2^10 entries)
    so skipping the multi-start planner is strictly faster than re-ordering.
    """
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
    backend: str = "auto",
    trials: int = 64,
    radius: int = 3,
    seed: int = 0,
    planning_budget_ms: float | None = None,
):
    # A small repeating frontier rarely benefits from the multi-start planner.
    if (
        planner == "auto"
        and backend in ("auto", "frontier")
        and planning_budget_ms is None
        and len(prog.requires) >= 2
        and not prog.weights
        and sum(n.op == "CHOOSE" for n in prog.nodes) >= 2
    ):
        linear = compile_program(
            prog,
            keep_output=False,
            use_geometric_planner=False,
            backend="frontier",
            preprocess=False,
        )
        blocks = repeated_blocks(linear)
        if blocks and _repeated_blocks_eligible(linear, blocks):
            if backend == "auto":
                node_bits = _estimate_all_node_bits(linear.nodes)
                max_block_bits = max(
                    sum(node_bits.get(v, 2.0) for v in st.live_in)
                    + math.log2(max(1, len(blk.actions)))
                    for st, blk in blocks
                )
                if max_block_bits > 6.0:
                    tp = compile_tree_program(prog, keep_output=False)
                    if (
                        tp is not None
                        and len(tp.choice_nids) >= 4
                        and tp.treewidth < len(tp.choice_nids) - 1
                        and tp.peak_bag_bits <= max_block_bits - 1.5
                    ):
                        blocks = None
            if blocks:
                return linear, blocks
    compiled = compile_program(
        prog,
        keep_output=False,
        planner=planner,
        backend=backend,
        trials=trials,
        radius=radius,
        seed=seed,
        planning_budget_ms=planning_budget_ms,
    )
    return compiled, repeated_blocks(compiled) if compiled.selected_backend == "frontier" else None


def _check_backend(backend: str, query: str, *, sliced: bool = False) -> None:
    if backend not in VALID_BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}. Choose from {', '.join(VALID_BACKENDS)}")
    if backend in ("native", "dense"):
        if query not in ("count", "prob", "dist"):
            raise ValueError(f"{query}() does not support backend={backend!r}")
        if sliced and backend == "dense":
            raise ValueError(f"Use backend='auto' for slicing instead of backend={backend!r}")
    if backend == "circuit":
        if query not in ("count", "prob", "dist", "marginals", "sample", "leakage"):
            raise ValueError(f"{query}() does not support backend={backend!r}")
        if sliced:
            raise ValueError("Use backend='auto' for slicing instead of backend='circuit'")


def explain(
    prog: Program,
    *,
    query: str | None = None,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    compare_planners: bool = True,
    planner: str = "auto",
    backend: str = "auto",
    trials: int = 64,
    radius: int = 3,
    seed: int = 0,
    planning_budget_ms: float | None = None,
    eps: float | None = None,
    frac_bits: int = 0,
    mod_bits: int = 64,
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
        "solve": "Depth-first search with eager pruning",
        "minimize": "Frontier DP with minimum-score backtracking",
        "maximize": "Frontier DP with maximum-score backtracking",
    }
    _check_backend(backend, query)
    if query not in strategies:
        raise ValueError(f"Unknown query. Choose from {', '.join(strategies)}")
    if query in ("dist", "minimize", "maximize") and traced.output_nid is None:
        raise ValueError(f"{query}() requires an output")
    if decisions and query in ("count", "prob", "dist", "sample", "marginals"):
        raise TypeError(f"{query}() does not support decide()")
    paths = math.prod(len(n.data[0]) for n in branches)
    model = f"Model: {len(branches) - decisions} choices, {decisions} decisions, {len(traced.requires)} constraints"
    if backend == "auto" and query in ("count", "prob", "marginals"):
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
                f"ATG graphic matroid capacity (Thm B.1): {diag.matroid_capacity_bits:.1f} bits",
            ])
    if backend == "auto" and query in ("count", "prob", "marginals", "sample", "dist"):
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
            backend=backend,
            trials=trials,
            radius=radius,
            seed=seed,
            planning_budget_ms=planning_budget_ms,
        )
    else:
        compiled = compile_program(
            traced, keep_output=query in ("dist", "best", "minimize", "maximize"),
            use_abelian_pass=query != "best", use_geometric_planner=query != "best",
            keep_assignments=query in ("marginals", "solve", "minimize", "maximize"),
            planner="trace" if query == "best" else planner,
            backend="frontier" if query in ("best", "solve", "minimize", "maximize") else backend,
            trials=trials,
            radius=radius,
            seed=seed,
            planning_budget_ms=planning_budget_ms,
        )
        blocks = repeated_blocks(compiled) if query == "best" else None
    strategy = strategies[query]
    details = []
    if query == "dist" and compiled.ntt_fastpath and backend not in ("native", "dense"):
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
        elif compiled.selected_backend == "tree" and compiled.tree_plan is not None:
            tp = compiled.tree_plan
            strategy = f"Tree decomposition / junction-tree contraction (treewidth {tp.treewidth})"
            details.append(
                f"Tree decomposition: {len(tp.bags)} bags, {tp.decomposition.num_components} component(s), "
                f"peak bag {tp.peak_bag_bits:.1f} bits, total work {tp.total_work_bits:.1f} bits ({tp.method})"
            )
        elif compiled.selected_backend == "dense" and compiled.tree_plan is not None:
            dplan = compile_dense_plan(compiled.tree_plan, keep_output=(query == "dist"))
            if dplan is not None:
                strategy = "Dense multidimensional tensor-network contraction (faer f64 / parallel CRT GEMM)"
                details.append(
                    f"Dense tensor network: {len(dplan.tensor_specs)} tensors, {len(dplan.contractions)} contractions, "
                    f"peak {dplan.peak_entries:,} entries ({dplan.peak_bits:.1f} bits, ~{dplan.estimate_memory_mb():.2f} MiB f64)"
                )
        elif compiled.selected_backend == "native":
            strategy = "Native Rust Frontier DP (bit-packed SwissTable / 4x62-bit SIMD parallel CRT)"
            details.append(
                f"Native Rust extension: {'available & enabled' if is_native_enabled() else ('available (disabled)' if native_available() else 'not installed')}"
            )
        elif compiled.selected_backend == "factored":
            strategy = "Dynamic factored frontier DP (exact independent-component compression)"
        elif compiled.selected_backend == "circuit":
            strategy = "Knowledge compilation to canonical smooth d-DNNF / BDD circuit (O(|C|) repeated queries)"
        elif query == "count":
            strategy += (
                " with exact integer arithmetic"
                if count_bound(compiled) is not None
                else " with direct rational arithmetic"
            )
        if compiled.preprocess_summary:
            details.append(compiled.preprocess_summary)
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
        if compare_planners and len(compiled.backend_candidates) > 1:
            details.append("Candidate backends (peak / work bits, est RAM):")
            for bc in compiled.backend_candidates:
                marker = "*" if bc.selected else " "
                det = f" — {bc.details}" if bc.details else ""
                details.append(
                    f"  {marker} {bc.name}: {bc.peak_width_bits:.2f} / "
                    f"{bc.total_work_bits:.2f} bits (~{bc.estimated_memory_mb:.2f} MiB){det}"
                )
        if compare_planners and len(compiled.candidate_plans) > 1:
            details.append("Candidate planners (peak / work / rent bits):")
            for cand in compiled.candidate_plans[:6]:
                marker = "*" if cand.selected else " "
                details.append(
                    f"  {marker} {cand.name}: {cand.peak_cut_bits:.2f} / "
                    f"{cand.total_work_bits:.2f} / {cand.total_bit_rent:.2f} "
                    f"({cand.peak_live_vars} vars)"
                )
        if compiled.perimeter_lower_bound > 0:
            geom_part = (
                f" (Cauchy-Crofton geometric cut ~{compiled.geometric_cut_bits:.1f} bits)"
                if compiled.geometric_cut_bits > 0
                else ""
            )
            details.append(f"ATG perimeter bound: {compiled.perimeter_lower_bound:.1f} bits{geom_part}")
        if compiled.abelian_blocks > 0:
            details.append(
                f"Abelian trellis (Thm A.1): {compiled.abelian_blocks} decoupled block(s), "
                f"peak cut rank {compiled.abelian_peak_cut_rank}"
            )
        for gspec in traced.graph_constraints:
            gdiag = diagnose_graph_constraint(gspec, traced.nodes)
            details.append(
                f"ATG graphic matroid capacity (Thm B.1, {gdiag.kind}): "
                f"{gdiag.matroid_capacity_bits:.1f} bits "
                f"({gdiag.num_vertices} vertices, {gdiag.num_edges} edges, "
                f"active vertex frontier {gdiag.edge_order_score.peak_active_vertices}, "
                f"Bell bound {gdiag.edge_order_score.peak_bell_bits:.1f} bits)"
            )
        if eps is not None and compiled.peak_cut_bits > 0:
            est_cut_rank = 2.0 ** min(compiled.peak_cut_bits * 0.5, 40.0)
            comp = assess_cut_compression(
                est_cut_rank,
                eps,
                frac_bits=frac_bits,
                mod_bits=mod_bits,
            )
            details.append(
                f"ATG Theorem 2.1 compressibility (eps={eps}, frac_bits={frac_bits}, mod_bits={mod_bits}): "
                f"min rank >= {comp.min_rank:.2f}/{comp.cut_rank:.2f} "
                f"({comp.retention_ratio * 100:.1f}% retained, recommendation={comp.recommendation})"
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
        if limit is not None and query != "solve":
            limit_bits = math.log2(limit)
            warned = False
            if compiled.unconstrained_cut_bits > limit_bits + 1e-9:
                details.append(
                    f"Warning: proven unconstrained cut {compiled.unconstrained_cut_bits:.1f} bits "
                    f"exceeds budget ({limit:,} states); frontier DP will raise FrontierTooWideError "
                    f"(try solve()/solutions(), slicing='auto', or raise max_frontier_states)"
                )
                warned = True
            elif compiled.geometric_cut_bits > limit_bits + 1e-9:
                details.append(
                    f"Warning: ATG geometric cut estimate {compiled.geometric_cut_bits:.1f} bits "
                    f"exceeds budget ({limit:,} states); linear sweep likely exceeds memory "
                    f"(try slicing='auto', solve()/solutions(), or raise max_frontier_states)"
                )
                warned = True
            elif compiled.peak_cut_bits > limit_bits + 1e-9:
                details.append(
                    f"Warning: estimated width {compiled.peak_cut_bits:.1f} bits exceeds budget "
                    f"({limit:,} states); execution will raise FrontierTooWideError if the live frontier exceeds the cap"
                )
                warned = True
            if warned and compiled.slicing_candidates:
                top_s = ", ".join(
                    f"{c.name or f'choose#{c.nid}'} (-{c.perimeter_drop:.2f} perim)"
                    for c in compiled.slicing_candidates[:3]
                )
                details.append(f"Suggested ATG perimeter slicing variables: {top_s}")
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


def _resolve_slice_nids(traced: TracedProgram, slice_vars: Sequence[str]) -> tuple[int, ...]:
    if not slice_vars:
        return ()
    if isinstance(slice_vars, str):
        slice_vars = (slice_vars,)
    variables = _variables(traced)
    unknown = [name for name in slice_vars if name not in variables]
    if unknown:
        raise ValueError(f"Unknown slice variable(s): {', '.join(unknown)}")
    return tuple(variables[name] for name in slice_vars)


def count(
    prog: Callable[[], Any] | TracedProgram,
    *,
    mod: int | None = None,
    use_crt: bool | Literal["auto"] = "auto",
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    slicing: Literal["off", "auto"] = "off",
    slice_vars: Sequence[str] = (),
    planner: str = "auto",
    backend: str = "auto",
    trials: int = 64,
    radius: int = 3,
    seed: int = 0,
    planning_budget_ms: float | None = None,
    workers: int = 1,
    return_stats: bool = False,
) -> int | Fraction | tuple[int | Fraction, ExecutionStats]:
    """Exact sum of valid path weights (or exact count modulo `mod`).

    Supports backend="auto", "frontier", "tree", "factored", "native" or "dense",
    Kirchhoff Matrix-Tree and treewidth-1 forest fastpaths, general bounded-treewidth
    junction-tree contraction, dynamic factored frontiers, exact integer/CRT arithmetic,
    and ATG-perimeter-guided index slicing (`slicing="auto"` / `slice_vars=(...)` / `workers=...`).
    """
    traced = trace(prog)
    if mod is not None and (type(mod) is not int or mod <= 0):
        raise ValueError("count() mod must be a positive integer")
    if slicing not in ("off", "auto"):
        raise ValueError("slicing must be 'off' or 'auto'")
    _check_backend(backend, "count", sliced=slicing != "off" or bool(slice_vars))
    if use_crt not in (True, False, "auto"):
        raise ValueError("use_crt must be True, False, or 'auto'")
    t_plan = time.perf_counter() if return_stats else 0.0
    if slicing == "off" and not slice_vars and backend == "auto":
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
    if slicing != "off" or slice_vars:
        explicit_nids = _resolve_slice_nids(traced, slice_vars)
        return run_sliced_count(
            traced,
            require_native=backend == "native",
            mod=mod,
            use_crt=use_crt,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            slice_nids=explicit_nids,
            planner=planner,
            trials=trials,
            radius=radius,
            seed=seed,
            planning_budget_ms=planning_budget_ms,
            workers=workers,
            return_stats=return_stats,
        )
    if backend == "dense":
        dplan = compile_dense_plan(traced, keep_output=False)
        if dplan is None:
            raise TypeError("Dense tensor backend does not support decide(), polynomials, or unhashable domains")
        return run_dense_count(
            dplan,
            mod=mod,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            return_stats=return_stats,
        )
    if backend == "circuit":
        from twofoil.kc import compile_circuit

        circ = compile_circuit(
            traced,
            keep_output=False,
            planner=planner,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
        )
        t_exec = time.perf_counter()
        ans = circ.count(mod=mod)
        if return_stats:
            return ans, ExecutionStats(
                query="count",
                program_name=traced.name,
                backend="circuit",
                planning_time_s=circ.stats.compilation_time_s,
                execution_time_s=time.perf_counter() - t_exec,
                peak_frontier_states=circ.stats.peak_compilation_states,
                total_expanded_states=circ.stats.num_edges,
                total_merged_states=max(0, circ.stats.raw_frontier_states - circ.stats.num_nodes),
                num_steps=circ.stats.num_nodes,
            )
        return ans
    if backend == "tree":
        tp = compile_tree_program(traced, keep_output=False)
        if tp is None:
            raise TypeError("Tree decomposition backend does not support decide() or unhashable domains")
        return run_tree_count(
            tp,
            mod=mod,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            return_stats=return_stats,
        )
    compiled, blocks = _count_sweep(
        traced,
        planner=planner,
        backend=backend,
        trials=trials,
        radius=radius,
        seed=seed,
        planning_budget_ms=planning_budget_ms,
    )
    if compiled.selected_backend == "tree" and compiled.tree_plan is not None:
        return run_tree_count(
            compiled.tree_plan,
            mod=mod,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            return_stats=return_stats,
        )
    if compiled.selected_backend == "factored":
        sem: Any = (
            ModPSemiring(mod)
            if mod is not None
            else (ExactIntSemiring() if count_bound(compiled) is not None else FractionSemiring())
        )
        if return_stats:
            res, stats = run_factored_forward(
                compiled,
                sem,
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                query="count",
                return_stats=True,
            )
            val = res.get((), sem.zero)
            if isinstance(val, Fraction) and val.denominator == 1:
                val = val.numerator
            return val, stats
        res = run_factored_forward(
            compiled,
            sem,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            query="count",
        )
        val = res.get((), sem.zero)
        if isinstance(val, Fraction) and val.denominator == 1:
            val = val.numerator
        return val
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


def prob(
    prog: Callable[[], Any] | TracedProgram,
    *,
    exact: bool = False,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    slicing: Literal["off", "auto"] = "off",
    slice_vars: Sequence[str] = (),
    planner: str = "auto",
    backend: str = "auto",
    trials: int = 64,
    radius: int = 3,
    seed: int = 0,
    planning_budget_ms: float | None = None,
    workers: int = 1,
    return_stats: bool = False,
) -> Fraction | float | tuple[Fraction | float, ExecutionStats]:
    """Exact probability that all `require(...)` constraints hold.

    Supports backend="auto", "frontier", "tree", "factored", "native" or "dense",
    Kirchhoff Matrix-Tree / forest fastpaths, exact index slicing, and `ExecutionStats`.
    """
    traced = trace(prog)
    if slicing not in ("off", "auto"):
        raise ValueError("slicing must be 'off' or 'auto'")
    _check_backend(backend, "prob", sliced=slicing != "off" or bool(slice_vars))
    t_plan = time.perf_counter() if return_stats else 0.0
    if slicing == "off" and not slice_vars and backend == "auto":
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
    if slicing != "off" or slice_vars:
        explicit_nids = _resolve_slice_nids(traced, slice_vars)
        if return_stats:
            p, st = run_sliced_prob(
                traced,
                require_native=backend == "native",
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                slice_nids=explicit_nids,
                planner=planner,
                trials=trials,
                radius=radius,
                seed=seed,
                planning_budget_ms=planning_budget_ms,
                workers=workers,
                return_stats=True,
            )
            return (p if exact else float(p)), st
        p = run_sliced_prob(
            traced,
            require_native=backend == "native",
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            slice_nids=explicit_nids,
            planner=planner,
            trials=trials,
            radius=radius,
            seed=seed,
            planning_budget_ms=planning_budget_ms,
            workers=workers,
        )
        return p if exact else float(p)
    if backend == "dense":
        dplan = compile_dense_plan(traced, keep_output=False)
        if dplan is None:
            raise TypeError("Dense tensor backend does not support decide(), polynomials, or unhashable domains")
        return run_dense_prob(
            dplan,
            exact=exact,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            return_stats=return_stats,
        )
    if backend == "circuit":
        from twofoil.kc import compile_circuit

        circ = compile_circuit(
            traced,
            keep_output=False,
            planner=planner,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
        )
        t_exec = time.perf_counter()
        ans = circ.prob(exact=exact)
        if return_stats:
            return ans, ExecutionStats(
                query="prob",
                program_name=traced.name,
                backend="circuit",
                planning_time_s=circ.stats.compilation_time_s,
                execution_time_s=time.perf_counter() - t_exec,
                peak_frontier_states=circ.stats.peak_compilation_states,
                total_expanded_states=circ.stats.num_edges,
                total_merged_states=max(0, circ.stats.raw_frontier_states - circ.stats.num_nodes),
                num_steps=circ.stats.num_nodes,
            )
        return ans
    if backend == "tree":
        tp = compile_tree_program(traced, keep_output=False)
        if tp is None:
            raise TypeError("Tree decomposition backend does not support decide() or unhashable domains")
        if return_stats:
            p, st = run_tree_prob(
                tp,
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                return_stats=True,
            )
            return (p if exact else float(p)), st
        p = run_tree_prob(
            tp,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
        )
        return p if exact else float(p)
    compiled = compile_program(
        traced,
        keep_output=False,
        planner=planner,
        backend=backend,
        trials=trials,
        radius=radius,
        seed=seed,
        planning_budget_ms=planning_budget_ms,
    )
    if compiled.selected_backend == "tree" and compiled.tree_plan is not None:
        if return_stats:
            p, st = run_tree_prob(
                compiled.tree_plan,
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                return_stats=True,
            )
            return (p if exact else float(p)), st
        p = run_tree_prob(
            compiled.tree_plan,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
        )
        return p if exact else float(p)
    if compiled.selected_backend == "factored":
        semiring_f = ProbabilitySemiring()
        if return_stats:
            res_map, stats = run_factored_forward(
                compiled,
                semiring_f,
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                query="prob",
                return_stats=True,
            )
            raw_f = res_map.get((), Fraction(0))
        else:
            raw_f = run_factored_forward(
                compiled,
                semiring_f,
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                query="prob",
            ).get((), Fraction(0))
        denom_f = Fraction(math.prod(compiled.eliminated_uniform_domain_sizes))
        for step in compiled.steps:
            if step.kind == "CHOOSE":
                dom, wts = step.node.data
                if wts is None:
                    denom_f *= len(dom)
                    continue
            elif step.kind == "NTT_FOLD":
                denom_f *= step.node.data.prior_product
                continue
            elif step.kind == "OP" and step.node.op == "PRIOR":
                wts = step.node.data
            else:
                continue
            denom_f *= sum((semiring_f.coerce(w) for w in wts), Fraction(0))
        p_f = raw_f / denom_f if denom_f != 0 else Fraction(0)
        if compiled.preprocess_prior_ratio != 1:
            p_f = p_f / compiled.preprocess_prior_ratio
        out_f = p_f if exact else float(p_f)
        return (out_f, stats) if return_stats else out_f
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
        # The prior includes eliminated choices, but never explicit weight() factors.
        # Scaling factors on CHOOSE/PRIOR cancel between raw_int and denom_int;
        # constant explicit WEIGHT denominators multiply denom_int via extra_denom_scale.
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
        if compiled.preprocess_prior_ratio != 1:
            p = p / compiled.preprocess_prior_ratio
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
    # The prior includes eliminated choices, but never explicit weight() factors.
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
    if compiled.preprocess_prior_ratio != 1:
        p = p / compiled.preprocess_prior_ratio
    out = p if exact else float(p)
    return (out, stats) if return_stats else out


def dist(
    prog: Callable[[], Any] | TracedProgram,
    *,
    exact: bool = False,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    slicing: Literal["off", "auto"] = "off",
    slice_vars: Sequence[str] = (),
    planner: str = "auto",
    backend: str = "auto",
    trials: int = 64,
    radius: int = 3,
    seed: int = 0,
    planning_budget_ms: float | None = None,
    workers: int = 1,
    return_stats: bool = False,
) -> dict[Any, Fraction | float] | tuple[dict[Any, Fraction | float], ExecutionStats]:
    """Exact probability distribution over the program's return value.

    Supports backend="auto", "frontier", "tree", "factored", "native" or "dense",
    exact ATG-perimeter-guided index slicing, and optional `ExecutionStats`.
    """
    traced = trace(prog)
    if traced.output_nid is None:
        raise ValueError("dist() requires the program to return a value.")
    if slicing not in ("off", "auto"):
        raise ValueError("slicing must be 'off' or 'auto'")
    _check_backend(backend, "dist", sliced=slicing != "off" or bool(slice_vars))
    t_plan = time.perf_counter() if return_stats else 0.0
    if slicing != "off" or slice_vars:
        explicit_nids = _resolve_slice_nids(traced, slice_vars)
        return run_sliced_dist(
            traced,
            require_native=backend == "native",
            exact=exact,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            slice_nids=explicit_nids,
            planner=planner,
            trials=trials,
            radius=radius,
            seed=seed,
            planning_budget_ms=planning_budget_ms,
            workers=workers,
            return_stats=return_stats,
        )
    if backend == "auto":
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
    if backend == "dense":
        dplan = compile_dense_plan(traced, keep_output=True)
        if dplan is None:
            raise TypeError("Dense tensor backend does not support decide(), polynomials, or unhashable domains")
        return run_dense_dist(
            dplan,
            exact=exact,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            return_stats=return_stats,
        )
    if backend == "circuit":
        from twofoil.kc import compile_circuit

        circ = compile_circuit(
            traced,
            keep_output=True,
            planner=planner,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
        )
        t_exec = time.perf_counter()
        ans = circ.dist(exact=exact)
        if return_stats:
            return ans, ExecutionStats(
                query="dist",
                program_name=traced.name,
                backend="circuit",
                planning_time_s=circ.stats.compilation_time_s,
                execution_time_s=time.perf_counter() - t_exec,
                peak_frontier_states=circ.stats.peak_compilation_states,
                total_expanded_states=circ.stats.num_edges,
                total_merged_states=max(0, circ.stats.raw_frontier_states - circ.stats.num_nodes),
                num_steps=circ.stats.num_nodes,
            )
        return ans
    if backend == "tree":
        tp = compile_tree_program(traced, keep_output=True)
        if tp is None:
            raise TypeError("Tree decomposition backend does not support decide() or unhashable domains")
        if return_stats:
            exact_dist, st = run_tree_dist(
                tp,
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                return_stats=True,
            )
            out = exact_dist if exact else {k: float(v) for k, v in exact_dist.items()}
            return out, st
        exact_dist = run_tree_dist(
            tp,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
        )
        return exact_dist if exact else {k: float(v) for k, v in exact_dist.items()}
    compiled = compile_program(
        traced,
        keep_output=True,
        planner=planner,
        backend=backend,
        trials=trials,
        radius=radius,
        seed=seed,
        planning_budget_ms=planning_budget_ms,
    )
    if compiled.selected_backend == "tree" and compiled.tree_plan is not None:
        if return_stats:
            exact_dist, st = run_tree_dist(
                compiled.tree_plan,
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                return_stats=True,
            )
            out = exact_dist if exact else {k: float(v) for k, v in exact_dist.items()}
            return out, st
        exact_dist = run_tree_dist(
            compiled.tree_plan,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
        )
        return exact_dist if exact else {k: float(v) for k, v in exact_dist.items()}
    if compiled.selected_backend == "factored":
        const_vals = {n.nid: n.data for n in compiled.nodes if n.op == "CONST"}
        if return_stats:
            raw_f, stats = run_factored_forward(
                compiled,
                ProbabilitySemiring(),
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                query="dist",
                return_stats=True,
            )
        else:
            raw_f = run_factored_forward(
                compiled,
                ProbabilitySemiring(),
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                query="dist",
            )
        if not raw_f:
            return ({}, stats) if return_stats else {}
        total_wf = sum(raw_f.values(), Fraction(0))
        if total_wf == 0:
            return ({}, stats) if return_stats else {}
        out_df: dict[Any, Fraction | float] = {}
        for k, w in raw_f.items():
            val = const_vals[compiled.output_nid] if compiled.output_nid in const_vals else k[0]
            pv = w / total_wf
            out_df[val] = pv if exact else float(pv)
        return (out_df, stats) if return_stats else out_df

    if compiled.ntt_fastpath is not None and backend != "native":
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
        # The IR packs nested lists and tuples into immutable tuples for keys.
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
) -> dict[tuple[Any, ...], Fraction | float] | tuple[dict[tuple[Any, ...], Fraction | float], ExecutionStats]:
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
        traced, nodes=traced.nodes + (output,), output_nid=output.nid,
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
    backend: str = "auto",
    return_stats: bool = False,
) -> dict[str, dict[Any, Fraction | float]] | tuple[dict[str, dict[Any, Fraction | float]], ExecutionStats]:
    """All choice posteriors using one shared forward-backward or junction-tree BP computation."""
    _check_backend(backend, "marginals")
    traced = trace(prog)
    variables = _variables(traced)
    t_plan = time.perf_counter() if return_stats else 0.0
    if backend == "auto":
        mt = plan_matrix_tree(traced)
        if mt is not None:
            plan_dt = (time.perf_counter() - t_plan) if return_stats else 0.0
            t_exec = time.perf_counter() if return_stats else 0.0
            result = matrix_tree_marginals(traced, mt)
            out = {
                name: {v: p if exact else float(p) for v, p in result[nid].items()}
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
                name: {v: p if exact else float(p) for v, p in result[nid].items()}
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
    if backend == "circuit":
        from twofoil.kc import compile_circuit

        circ = compile_circuit(
            traced,
            keep_output=False,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
        )
        t_exec = time.perf_counter()
        out = circ.marginals(exact=exact)
        if return_stats:
            return out, ExecutionStats(
                query="marginals",
                program_name=traced.name,
                backend="circuit",
                planning_time_s=circ.stats.compilation_time_s,
                execution_time_s=time.perf_counter() - t_exec,
                peak_frontier_states=circ.stats.peak_compilation_states,
                total_expanded_states=circ.stats.num_edges,
                total_merged_states=max(0, circ.stats.raw_frontier_states - circ.stats.num_nodes),
                num_steps=circ.stats.num_nodes,
            )
        return out
    if backend == "tree":
        tp = compile_tree_program(traced, keep_output=False, keep_assignments=True)
        if tp is None:
            raise TypeError("Tree decomposition backend does not support decide() or unhashable domains")
        if return_stats:
            result, stats = run_tree_marginals(
                tp,
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                return_stats=True,
            )
        else:
            result = run_tree_marginals(
                tp,
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
            )
        out = {
            name: {v: p if exact else float(p) for v, p in result[nid].items()}
            for name, nid in variables.items() if nid in result
        }
        return (out, stats) if return_stats else out
    if backend == "auto" and 3 <= len(variables) <= 400:
        compiled_check = compile_program(traced, keep_output=False, keep_assignments=True, backend="auto")
        if compiled_check.selected_backend == "tree" and compiled_check.tree_plan is not None:
            if return_stats:
                result, stats = run_tree_marginals(
                    compiled_check.tree_plan,
                    max_frontier_states=max_frontier_states,
                    memory_budget_mb=memory_budget_mb,
                    max_cut_bits=max_cut_bits,
                    return_stats=True,
                )
            else:
                result = run_tree_marginals(
                    compiled_check.tree_plan,
                    max_frontier_states=max_frontier_states,
                    memory_budget_mb=memory_budget_mb,
                    max_cut_bits=max_cut_bits,
                )
            out = {
                name: {v: p if exact else float(p) for v, p in result[nid].items()}
                for name, nid in variables.items() if nid in result
            }
            return (out, stats) if return_stats else out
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
    out = {
        name: {v: p if exact else float(p) for v, p in result[nid].items()}
        for name, nid in variables.items() if nid in result
    }
    return (out, stats) if return_stats else out


def solutions(
    prog: Program,
    limit: int | None = None,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
) -> Iterator[dict[str, Any]]:
    """Lazily enumerate distinct positive-mass assignments, including decisions."""
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("limit must be a nonnegative integer or None")
    if limit == 0:
        return
    traced = trace(prog)
    variables = _variables(traced, decisions=True)
    for i, assignment in enumerate(
        run_solutions(
            traced,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
        ),
        start=1,
    ):
        yield {name: assignment[nid] for name, nid in variables.items()}
        if i == limit:
            return


def solve(
    prog: Program,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
) -> dict[str, Any] | None:
    """Return one feasible assignment, or None if no such assignment exists."""
    return next(
        solutions(
            prog,
            limit=1,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
        ),
        None,
    )


@dataclass(frozen=True)
class Optimum:
    """An extremal return value and a complete assignment attaining it."""

    value: Fraction
    assignment: dict[str, Any]


def _optimize(
    prog: Program,
    maximize: bool,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    return_stats: bool = False,
) -> Optimum | tuple[Optimum, ExecutionStats]:
    traced = trace(prog)
    if traced.output_nid is None:
        raise ValueError("Optimization requires a numeric return value")
    variables = _variables(traced, decisions=True)
    if return_stats:
        (score, assignment), stats = run_extreme(
            traced,
            maximize=maximize,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            return_stats=True,
        )
        return Optimum(score, {name: assignment[nid] for name, nid in variables.items()}), stats
    score, assignment = run_extreme(
        traced,
        maximize=maximize,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )
    return Optimum(score, {name: assignment[nid] for name, nid in variables.items()})


def minimize(
    prog: Program,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    return_stats: bool = False,
) -> Optimum | tuple[Optimum, ExecutionStats]:
    """Minimize the numeric output over all feasible choices and decisions."""
    return _optimize(
        prog,
        False,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        return_stats=return_stats,
    )


def maximize(
    prog: Program,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    return_stats: bool = False,
) -> Optimum | tuple[Optimum, ExecutionStats]:
    """Maximize the numeric output over all feasible choices and decisions."""
    return _optimize(
        prog,
        True,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        return_stats=return_stats,
    )


def sample(
    prog: Callable[[], Any] | TracedProgram,
    n: int = 1,
    *,
    seed: int | None = None,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    backend: str = "auto",
    return_stats: bool = False,
) -> list[Any] | tuple[list[Any], ExecutionStats]:
    """Draw `n` exact, independent samples from the program's valid execution paths."""
    if type(n) is not int or n < 0:
        raise ValueError("sample() n must be a nonnegative integer")
    _check_backend(backend, "sample")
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
    if backend == "auto":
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
    if backend == "circuit":
        from twofoil.kc import compile_circuit

        circ = compile_circuit(
            traced,
            keep_output=traced.output_nid is not None,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
        )
        t_exec = time.perf_counter()
        samples = circ.sample(n=n, seed=seed)
        if return_stats:
            return samples, ExecutionStats(
                query="sample",
                program_name=traced.name,
                backend="circuit",
                planning_time_s=circ.stats.compilation_time_s,
                execution_time_s=time.perf_counter() - t_exec,
                peak_frontier_states=circ.stats.peak_compilation_states,
                total_expanded_states=circ.stats.num_edges,
                total_merged_states=max(0, circ.stats.raw_frontier_states - circ.stats.num_nodes),
                num_steps=circ.stats.num_nodes,
            )
        return samples
    if backend == "tree":
        tp = compile_tree_program(traced, keep_output=False, keep_assignments=True)
        if tp is None:
            raise TypeError("Tree decomposition backend does not support decide() or unhashable domains")
        return run_tree_sample(
            traced,
            tp,
            n=n,
            seed=seed,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            return_stats=return_stats,
        )
    if backend == "auto":
        n_choices = sum(1 for nd in traced.nodes if nd.op == "CHOOSE")
        if 3 <= n_choices <= 400 and not any(nd.op == "DECIDE" for nd in traced.nodes):
            compiled_check = compile_program(traced, keep_output=False, keep_assignments=True, backend="auto")
            if compiled_check.selected_backend == "tree" and compiled_check.tree_plan is not None:
                return run_tree_sample(
                    traced,
                    compiled_check.tree_plan,
                    n=n,
                    seed=seed,
                    max_frontier_states=max_frontier_states,
                    memory_budget_mb=memory_budget_mb,
                    max_cut_bits=max_cut_bits,
                    return_stats=return_stats,
                )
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
    prog: Callable[[], Any] | TracedProgram,
    *,
    exact_rational: bool = False,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    slicing: Literal["off", "auto"] = "off",
    slice_vars: Sequence[str] = (),
    planner: str = "auto",
    backend: str = "auto",
    trials: int = 64,
    radius: int = 3,
    seed: int = 0,
    planning_budget_ms: float | None = None,
    workers: int = 1,
    return_stats: bool = False,
) -> Poly | tuple[Poly, ExecutionStats]:
    """Compute the exact multivariate generating function accumulated by `weight(symbol(...))`."""
    traced = trace(prog)
    if slicing not in ("off", "auto"):
        raise ValueError("slicing must be 'off' or 'auto'")
    _check_backend(backend, "gf", sliced=slicing != "off" or bool(slice_vars))
    if slicing != "off" or slice_vars:
        explicit_nids = _resolve_slice_nids(traced, slice_vars)
        return run_sliced_gf(
            traced,
            exact_rational=exact_rational,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            slice_nids=explicit_nids,
            planner=planner,
            trials=trials,
            radius=radius,
            seed=seed,
            planning_budget_ms=planning_budget_ms,
            workers=workers,
            return_stats=return_stats,
        )
    if backend == "tree":
        tp = compile_tree_program(traced, keep_output=False)
        if tp is None:
            raise TypeError("Tree decomposition backend does not support decide() or unhashable domains")
        return run_tree_gf(
            tp,
            exact_rational=exact_rational,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            return_stats=return_stats,
        )
    compiled = compile_program(
        traced,
        keep_output=False,
        planner=planner,
        backend=backend,
        trials=trials,
        radius=radius,
        seed=seed,
        planning_budget_ms=planning_budget_ms,
    )
    if compiled.selected_backend == "tree" and compiled.tree_plan is not None:
        return run_tree_gf(
            compiled.tree_plan,
            exact_rational=exact_rational,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            return_stats=return_stats,
        )
    if compiled.selected_backend == "factored":
        if return_stats:
            res, stats = run_factored_forward(
                compiled,
                PolySemiring(exact_rational=exact_rational),
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                query="gf",
                return_stats=True,
            )
            return res.get((), Poly({})), stats
        res = run_factored_forward(
            compiled,
            PolySemiring(exact_rational=exact_rational),
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            query="gf",
        )
        return res.get((), Poly({}))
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
    prog: Callable[[], Any] | TracedProgram,
    *,
    order: int = 2,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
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
    )
    if not d:
        raise ValueError("Cannot compute moments for a program with zero valid paths.")

    semiring = DualSemiring(order)
    total_dual = semiring.zero
    for x, p in d.items():
        # Exact dual accumulation: sum_x P(X=x) * exp(eps * x) mod eps^(order+1)
        px = Dual.constant(p, order)
        total_dual = semiring.add(total_dual, semiring.mul(px, Dual.exp_linear(x, order)))

    z0 = total_dual.coeffs[0]
    if z0 == 0:
        raise ValueError("Cannot compute moments for a program with zero valid paths.")

    # Coeff of eps^k is E[X^k] * Z0 / k!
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
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> Fraction:
    """Exact conditional mean of the numeric output."""
    return moments(
        prog,
        order=1,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    ).mean


def variance(
    prog: Program,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> Fraction:
    """Exact conditional population variance of the numeric output."""
    result = moments(
        prog,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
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
) -> dict[Any, Fraction | float]:
    """Cumulative probability P(X <= x) at each output, in ascending order."""
    result = {}
    total = Fraction(0)
    for x, mass in sorted(
        dist(
            prog,
            exact=True,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
        ).items()
    ):
        total += mass
        result[x] = total if exact else float(total)
    return result


def quantile(
    prog: Program,
    q: float | Fraction,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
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
) -> float:
    """Shannon entropy in bits of the conditional output distribution."""
    probs = dist(
        prog,
        exact=True,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )
    if not probs:
        raise ValueError("Cannot compute entropy with zero valid paths")
    return _entropy(probs)


def best(
    prog: Callable[[], Any] | TracedProgram,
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
    prog: Callable[[], Any] | TracedProgram,
    *,
    backend: str = "auto",
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> LeakageReport:
    """Exact Shannon & min-entropy leakage for a program returning `(secret, public)`.

    Computes exact mutual information I(S; O), posterior entropy H(S | O),
    Smith's multiplicative min-entropy leakage, and optimal Bayes guessing probability.
    """
    _check_backend(backend, "leakage")
    if backend == "circuit":
        from twofoil.kc import compile_circuit

        circ = compile_circuit(
            prog,
            keep_output=True,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
        )
        return circ.leakage()
    joint = dist(
        prog,
        exact=True,
        backend=backend,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )
    if not joint:
        raise ValueError("Cannot compute leakage for a program with zero valid paths.")

    p_secret: dict[Any, Fraction] = {}
    p_obs: dict[Any, Fraction] = {}
    max_joint_by_obs: dict[Any, Fraction] = {}

    for key, p in joint.items():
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
    h_so = _entropy(joint)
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


# ---------------------------------------------------------------------------
# Opt-in approximate / quantized / SVD-truncated queries (ATG Theorem 2.1)
# ---------------------------------------------------------------------------


def approx_count(
    prog: Program,
    *,
    method: str = "svd",
    eps: float = 0.05,
    frac_bits: int = 0,
    mod_bits: int | None = None,
    max_rank: int | None = None,
    max_bond: int | None = None,
    svd_threshold: int = 16,
    min_compression_ratio: float = 0.85,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    num_particles: int = 256,
    max_exact_treewidth: int = 4,
    sample_vars: Sequence[str] | None = None,
    seed: int | None = None,
) -> Any:
    """Opt-in approximate count (`method="svd" | "mps" | "rb_is" | "rb_smc"`)."""
    if method == "mps":
        from twofoil.approx import mps_count

        return mps_count(
            prog,
            eps=eps,
            max_bond=max_bond if max_bond is not None else max_rank,
            frac_bits=frac_bits,
            mod_bits=64 if mod_bits is None else mod_bits,
            min_compression_ratio=min_compression_ratio,
        )
    if method == "rb_is":
        from twofoil.approx import rb_importance_sample

        return rb_importance_sample(
            prog,
            num_particles=num_particles,
            max_exact_treewidth=max_exact_treewidth,
            sample_vars=sample_vars,
            seed=seed,
            compute_marginals=False,
        )
    if method == "rb_smc":
        from twofoil.approx import rb_smc

        return rb_smc(
            prog,
            num_particles=num_particles,
            max_exact_treewidth=max_exact_treewidth,
            sample_vars=sample_vars,
            seed=seed,
            compute_marginals=False,
        )
    if method != "svd":
        raise ValueError(f"Unknown approx method {method!r}. Choose from 'svd', 'mps', 'rb_is', 'rb_smc'")
    traced = trace(prog)
    compiled = compile_program(traced, keep_output=False)
    frontier, report = run_approx_forward(
        compiled,
        eps=eps,
        frac_bits=frac_bits,
        mod_bits=mod_bits,
        max_rank=max_rank,
        svd_threshold=svd_threshold,
        min_compression_ratio=min_compression_ratio,
        max_frontier_states=max_frontier_states,
        query="approx_count",
    )
    return replace(report, value=float(frontier.get((), 0.0)))


def approx_prob(
    prog: Program,
    *,
    method: str = "svd",
    eps: float = 0.05,
    frac_bits: int = 0,
    mod_bits: int | None = None,
    max_rank: int | None = None,
    max_bond: int | None = None,
    svd_threshold: int = 16,
    min_compression_ratio: float = 0.85,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    num_particles: int = 256,
    max_exact_treewidth: int = 4,
    sample_vars: Sequence[str] | None = None,
    seed: int | None = None,
) -> Any:
    """Opt-in approximate probability (`method="svd" | "mps" | "rb_is" | "rb_smc"`)."""
    if method == "mps":
        from twofoil.approx import mps_prob

        return mps_prob(
            prog,
            eps=eps,
            max_bond=max_bond if max_bond is not None else max_rank,
            frac_bits=frac_bits,
            mod_bits=64 if mod_bits is None else mod_bits,
            min_compression_ratio=min_compression_ratio,
        )
    if method == "rb_is":
        from twofoil.approx import rb_importance_sample

        return rb_importance_sample(
            prog,
            num_particles=num_particles,
            max_exact_treewidth=max_exact_treewidth,
            sample_vars=sample_vars,
            seed=seed,
            compute_marginals=False,
        )
    if method == "rb_smc":
        from twofoil.approx import rb_smc

        return rb_smc(
            prog,
            num_particles=num_particles,
            max_exact_treewidth=max_exact_treewidth,
            sample_vars=sample_vars,
            seed=seed,
            compute_marginals=False,
        )
    if method != "svd":
        raise ValueError(f"Unknown approx method {method!r}. Choose from 'svd', 'mps', 'rb_is', 'rb_smc'")
    traced = trace(prog)
    compiled = compile_program(traced, keep_output=False)
    frontier, report = run_approx_forward(
        compiled,
        eps=eps,
        frac_bits=frac_bits,
        mod_bits=mod_bits,
        max_rank=max_rank,
        svd_threshold=svd_threshold,
        min_compression_ratio=min_compression_ratio,
        max_frontier_states=max_frontier_states,
        query="approx_prob",
    )
    raw = float(frontier.get((), 0.0))
    sem = ProbabilitySemiring()
    denom = float(math.prod(compiled.eliminated_uniform_domain_sizes))
    for step in compiled.steps:
        if step.kind == "CHOOSE":
            dom, wts = step.node.data
            if wts is None:
                denom *= float(len(dom))
            else:
                denom *= float(sum((sem.coerce(w) for w in wts), Fraction(0)))
        elif step.kind == "NTT_FOLD":
            denom *= float(step.node.data.prior_product)
        elif step.kind == "OP" and step.node.op == "PRIOR":
            denom *= float(sum((sem.coerce(w) for w in step.node.data), Fraction(0)))
    val = raw / denom if denom != 0.0 else 0.0
    return replace(report, value=val)


def approx_dist(
    prog: Program,
    *,
    method: str = "svd",
    eps: float = 0.05,
    frac_bits: int = 0,
    mod_bits: int | None = None,
    max_rank: int | None = None,
    max_bond: int | None = None,
    svd_threshold: int = 16,
    min_compression_ratio: float = 0.85,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    num_particles: int = 256,
    max_exact_treewidth: int = 4,
    sample_vars: Sequence[str] | None = None,
    seed: int | None = None,
) -> Any:
    """Opt-in approximate output distribution (`method="svd" | "mps" | "rb_is" | "rb_smc"`)."""
    if method == "mps":
        from twofoil.approx import mps_dist

        return mps_dist(
            prog,
            eps=eps,
            max_bond=max_bond if max_bond is not None else max_rank,
            frac_bits=frac_bits,
            mod_bits=64 if mod_bits is None else mod_bits,
            min_compression_ratio=min_compression_ratio,
        )
    if method == "rb_is":
        from twofoil.approx import rb_importance_sample

        return rb_importance_sample(
            prog,
            num_particles=num_particles,
            max_exact_treewidth=max_exact_treewidth,
            sample_vars=sample_vars,
            seed=seed,
            compute_marginals=False,
            keep_output=True,
        )
    if method == "rb_smc":
        from twofoil.approx import rb_smc

        return rb_smc(
            prog,
            num_particles=num_particles,
            max_exact_treewidth=max_exact_treewidth,
            sample_vars=sample_vars,
            seed=seed,
            compute_marginals=False,
            keep_output=True,
        )
    if method != "svd":
        raise ValueError(f"Unknown approx method {method!r}. Choose from 'svd', 'mps', 'rb_is', 'rb_smc'")
    traced = trace(prog)
    if traced.output_nid is None:
        raise ValueError("approx_dist() requires the program to return a value.")
    compiled = compile_program(traced, keep_output=True)
    frontier, report = run_approx_forward(
        compiled,
        eps=eps,
        frac_bits=frac_bits,
        mod_bits=mod_bits,
        max_rank=max_rank,
        svd_threshold=svd_threshold,
        min_compression_ratio=min_compression_ratio,
        max_frontier_states=max_frontier_states,
        query="approx_dist",
    )
    const_vals = {n.nid: n.data for n in compiled.nodes if n.op == "CONST"}
    raw_out: dict[Any, float] = {}
    out_is_const = compiled.output_nid in const_vals
    const_out = const_vals[compiled.output_nid] if out_is_const else None
    for k, w in frontier.items():
        if w == 0.0:
            continue
        v = const_out if out_is_const else k[0]
        raw_out[v] = raw_out.get(v, 0.0) + w
    total = sum(raw_out.values())
    norm = {k: v / total for k, v in raw_out.items()} if total != 0.0 else {}
    return replace(report, value=norm)
