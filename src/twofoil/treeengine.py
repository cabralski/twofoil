"""Exact junction-tree / tree-decomposition execution engine for Twofoil.

Executes `TreePlan`s via exact sparse factor joins and Shenoy-Shafer message
passing over arbitrary semirings:
  - Upward contraction: `run_tree_count()`, `run_tree_prob()`, `run_tree_gf()`
  - Output marginalization: `run_tree_dist()` (upward + single-pass downward)
  - Division-free two-pass belief propagation: `run_tree_marginals()`
  - Exact ancestral junction-tree sampling: `run_tree_sample()`
"""

from __future__ import annotations

import bisect
import math
import random
import time
from collections.abc import Mapping, Sequence
from fractions import Fraction
from itertools import product
from typing import Any

from twofoil.compiler import dependency_order
from twofoil.engine import (
    DEFAULT_MAX_FRONTIER_STATES,
    ExecutionStats,
    FrontierTooWideError,
    _eval_op,
    _NonNegIntSemiring,
    _StatsTracker,
    eval_concrete,
)
from twofoil.factors import Factor, FactorTooLargeError, multiply_factors
from twofoil.ir import Node, TracedProgram
from twofoil.semirings import (
    ExactIntSemiring,
    FractionSemiring,
    ModPSemiring,
    Poly,
    PolySemiring,
    ProbabilitySemiring,
    Semiring,
)
from twofoil.treecompiler import TreeBag, TreeFactorSpec, TreePlan


def _resolve_tree_limit(
    plan: TreePlan,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    semiring_kind: str = "int",
    query: str | None = None,
) -> int | None:
    if max_frontier_states is not None:
        if type(max_frontier_states) is not int or max_frontier_states <= 0:
            raise ValueError("max_frontier_states must be a positive integer or None")
    mem_cap: int | None = None
    if memory_budget_mb is not None:
        if (
            isinstance(memory_budget_mb, bool)
            or not isinstance(memory_budget_mb, (int, float))
            or not math.isfinite(memory_budget_mb)
            or memory_budget_mb <= 0
        ):
            raise ValueError("memory_budget_mb must be a positive finite number or None")
        mem_cap = plan.estimate_states_for_memory(float(memory_budget_mb), semiring_kind=semiring_kind)
    limit = max_frontier_states if mem_cap is None else (
        mem_cap if max_frontier_states is None else min(max_frontier_states, mem_cap)
    )
    if max_cut_bits is not None:
        if (
            isinstance(max_cut_bits, bool)
            or not isinstance(max_cut_bits, (int, float))
            or not math.isfinite(max_cut_bits)
            or max_cut_bits <= 0
        ):
            raise ValueError("max_cut_bits must be a positive finite number or None")
        if plan.peak_bag_bits > max_cut_bits:
            raise _tree_frontier_error(
                plan,
                query=query,
                max_frontier_states=limit,
                max_cut_bits=float(max_cut_bits),
            )
    return limit


def _tree_frontier_error(
    plan: TreePlan,
    *,
    query: str | None = None,
    actual_entries: int | None = None,
    max_frontier_states: int | None = None,
    max_cut_bits: float | None = None,
    scope: tuple[int, ...] = (),
) -> FrontierTooWideError:
    header = f"{query}({plan.program_name})" if query else plan.program_name
    labels = tuple(
        plan.nodes[v].name or f"choose#{v}" for v in scope[:8]
    ) if scope else ()
    if actual_entries is not None and max_frontier_states is not None:
        msg = (
            f"Tree-decomposition factor for {header} exceeded max_frontier_states={max_frontier_states:,} "
            f"(reached {actual_entries:,} entries, treewidth={plan.treewidth})."
        )
    else:
        msg = (
            f"Pre-flight tree-decomposition guard for {header}: estimated peak bag width "
            f"{plan.peak_bag_bits:.1f} bits (treewidth={plan.treewidth}) exceeds "
            f"max_cut_bits={max_cut_bits:.1f}."
        )
    return FrontierTooWideError(
        msg,
        program_name=plan.program_name,
        query=query,
        estimated_cut_bits=plan.peak_bag_bits,
        peak_live_vars=plan.treewidth + 1,
        bottleneck_vars=labels,
        actual_frontier_states=actual_entries,
        max_frontier_states=max_frontier_states,
        max_cut_bits=max_cut_bits,
    )


def _eval_nodes_env(nodes: Sequence[Node], env: dict[int, Any]) -> None:
    for node in nodes:
        if node.op != "CHOOSE" and node.nid not in env:
            env[node.nid] = _eval_op(node, [env[i] for i in node.args])


def _eval_spec_on_env(
    spec: TreeFactorSpec,
    env: dict[int, Any],
    semiring: Semiring[Any],
) -> tuple[bool, Any]:
    """Evaluate a `TreeFactorSpec` under `env`; returns `(passed_requires, weight)`."""
    for r, r_nodes in spec.req_checks:
        _eval_nodes_env(r_nodes, env)
        if not env[r]:
            return False, semiring.zero
    if not spec.wt_roots:
        return True, semiring.one
    _eval_nodes_env(spec.wt_nodes, env)
    acc = semiring.one
    mul = semiring.mul
    coerce = semiring.coerce
    is_zero = semiring.is_zero
    for w_nid in spec.wt_roots:
        w = coerce(env[w_nid])
        if is_zero(w):
            return True, semiring.zero
        acc = mul(acc, w)
        if is_zero(acc):
            return True, semiring.zero
    return True, acc


def _materialize_unary_potentials(
    plan: TreePlan,
    semiring: Semiring[Any],
    *,
    stats: _StatsTracker | None = None,
) -> tuple[Any, dict[int, Factor[Any]], dict[int, tuple[Any, ...]]] | None:
    """Evaluate 0-arity spec and all unary choice potentials.

    Returns `(global_const, phi_by_var, active_domains)` or `None` if UNSAT / zero mass.
    """
    ok0, global_const = _eval_spec_on_env(plan.const_factor, {}, semiring)
    if not ok0 or semiring.is_zero(global_const):
        return None

    phi: dict[int, Factor[Any]] = {}
    active_domains: dict[int, tuple[Any, ...]] = {}
    add = semiring.add
    mul = semiring.mul
    coerce = semiring.coerce
    is_zero = semiring.is_zero
    one = semiring.one

    for v in plan.choice_nids:
        dom, wts = plan.nodes[v].data
        u_spec = plan.unary_factors.get(v)
        entries: dict[tuple[Any, ...], Any] = {}
        expanded = 0
        merged = 0
        for idx, val in enumerate(dom):
            w_prior = one if wts is None else coerce(wts[idx])
            if is_zero(w_prior):
                continue
            if u_spec is not None:
                ok, w_extra = _eval_spec_on_env(u_spec, {v: val}, semiring)
                if not ok or is_zero(w_extra):
                    continue
                w = mul(w_prior, w_extra)
                if is_zero(w):
                    continue
            else:
                w = w_prior
            k = (val,)
            if stats is not None:
                expanded += 1
                if k in entries:
                    merged += 1
            prev = entries.get(k)
            entries[k] = w if prev is None else add(prev, w)
        entries = {k: val_w for k, val_w in entries.items() if not is_zero(val_w)}
        if stats is not None:
            stats.record_step(expanded, merged, len(entries))
        if not entries:
            return None
        phi[v] = Factor((v,), entries)
        active_domains[v] = tuple(k[0] for k in entries)

    return global_const, phi, active_domains


def _materialize_multi_spec(
    spec: TreeFactorSpec,
    active_domains: Mapping[int, tuple[Any, ...]],
    semiring: Semiring[Any],
    *,
    max_entries: int | None,
    stats: _StatsTracker | None = None,
) -> Factor[Any]:
    """Materialize a multi-variable `TreeFactorSpec` over surviving unary domains."""
    scope = spec.scope
    doms = [active_domains[v] for v in scope]
    entries: dict[tuple[Any, ...], Any] = {}
    is_zero = semiring.is_zero
    expanded = 0
    for vals in product(*doms):
        expanded += 1
        env = dict(zip(scope, vals))
        ok, w = _eval_spec_on_env(spec, env, semiring)
        if not ok or is_zero(w):
            continue
        entries[vals] = w
        if max_entries is not None and len(entries) > max_entries:
            raise FactorTooLargeError(len(entries), max_entries, scope)
    if stats is not None:
        stats.record_step(expanded, 0, len(entries))
    return Factor(scope, entries)


def _materialize_bag_potential(
    bag: TreeBag,
    phi: Mapping[int, Factor[Any]],
    active_domains: Mapping[int, tuple[Any, ...]],
    semiring: Semiring[Any],
    *,
    max_entries: int | None,
    stats: _StatsTracker | None = None,
) -> Factor[Any]:
    """Build local bag potential `psi_b` = owned unary factors * assigned multi-var factors."""
    factors: list[Factor[Any]] = [phi[v] for v in bag.owned_vars]
    # Evaluate smaller-scope specs first so joins stay sparse
    ordered_specs = sorted(bag.factor_specs, key=lambda s: (len(s.scope), len(s.wt_roots) > 0))
    for spec in ordered_specs:
        f = _materialize_multi_spec(
            spec,
            active_domains,
            semiring,
            max_entries=max_entries,
            stats=stats,
        )
        if f.is_zero:
            return Factor.zero()
        factors.append(f)
    if not factors:
        return Factor.one(semiring)
    prod = multiply_factors(factors, semiring, max_entries=max_entries)
    if stats is not None:
        stats.observe_frontier(prod.support_size)
    return prod


def _run_tree_upward(
    plan: TreePlan,
    semiring: Semiring[Any],
    *,
    max_entries: int | None,
    keep_messages: bool = False,
    stats: _StatsTracker | None = None,
    query: str | None = None,
) -> tuple[
    Any,
    dict[int, Factor[Any]],
    dict[int, Factor[Any]],
    dict[int, Factor[Any]],
    dict[int, Any],
] | None:
    """Run Shenoy-Shafer upward collect pass on the junction forest.

    Returns `(global_const, psi, comb, msg_up, comp_z)` or `None` if zero valid mass:
      - `psi[b]`: local bag potential (only populated if `keep_messages`)
      - `comb[b]`: upward combined bag factor `psi[b] * prod_{c in ch(b)} msg_up[c]`
        (only populated if `keep_messages`)
      - `msg_up[b]`: message from `b` to `parent[b]` (only populated if `keep_messages`)
      - `comp_z[r]`: scalar partition function of component rooted at bag `r`
    """
    try:
        unary_res = _materialize_unary_potentials(plan, semiring, stats=stats)
        if unary_res is None:
            return None
        global_const, phi, active_domains = unary_res

        psi_store: dict[int, Factor[Any]] = {}
        comb_store: dict[int, Factor[Any]] = {}
        msg_up: dict[int, Factor[Any]] = {}
        comp_z: dict[int, Any] = {}

        for b_idx in plan.decomposition.postorder:
            bag = plan.bags[b_idx]
            psi_b = _materialize_bag_potential(
                bag,
                phi,
                active_domains,
                semiring,
                max_entries=max_entries,
                stats=stats,
            )
            if psi_b.is_zero:
                return None

            parts: list[Factor[Any]] = [psi_b]
            for c_idx in bag.children:
                parts.append(msg_up[c_idx])
                if not keep_messages:
                    del msg_up[c_idx]

            comb_b = multiply_factors(parts, semiring, max_entries=max_entries)
            if stats is not None:
                stats.observe_frontier(comb_b.support_size)
            if comb_b.is_zero:
                return None

            if keep_messages:
                psi_store[b_idx] = psi_b
                comb_store[b_idx] = comb_b

            if bag.parent is None:
                z_f = comb_b.eliminate(comb_b.scope, semiring)
                z_val = z_f.scalar_value(semiring)
                if semiring.is_zero(z_val):
                    return None
                if stats is not None:
                    stats.record_step(comb_b.support_size, max(0, comb_b.support_size - 1), 1)
                comp_z[b_idx] = z_val
            else:
                msg = comb_b.project(bag.separator, semiring)
                if stats is not None:
                    merged = max(0, comb_b.support_size - msg.support_size)
                    stats.record_step(comb_b.support_size, merged, msg.support_size)
                if msg.is_zero:
                    return None
                msg_up[b_idx] = msg

        return global_const, psi_store, comb_store, msg_up, comp_z
    except FactorTooLargeError as exc:
        raise _tree_frontier_error(
            plan,
            query=query,
            actual_entries=exc.actual_entries,
            max_frontier_states=exc.max_entries,
            scope=exc.scope,
        ) from exc


def _run_tree_downward(
    plan: TreePlan,
    semiring: Semiring[Any],
    psi: Mapping[int, Factor[Any]],
    comb: Mapping[int, Factor[Any]],
    msg_up: Mapping[int, Factor[Any]],
    *,
    max_entries: int | None,
    stats: _StatsTracker | None = None,
    query: str | None = None,
) -> dict[int, Factor[Any]]:
    """Division-free Shenoy-Shafer prefix-suffix downward distribute pass.

    Returns exact unnormalized marginal bag belief `beliefs[b]` (within `b`'s component)
    for every bag `b`.
    """
    beliefs: dict[int, Factor[Any]] = {}
    msg_down: dict[int, Factor[Any]] = {}
    try:
        for p_idx in reversed(plan.decomposition.postorder):
            bag = plan.bags[p_idx]
            if bag.parent is None:
                beliefs[p_idx] = comb[p_idx]
                base_p = psi[p_idx]
            else:
                m_in = msg_down[p_idx]
                beliefs[p_idx] = comb[p_idx].multiply(m_in, semiring, max_entries=max_entries)
                base_p = psi[p_idx].multiply(m_in, semiring, max_entries=max_entries)
                if stats is not None:
                    stats.observe_frontier(beliefs[p_idx].support_size)

            kids = bag.children
            if not kids:
                continue

            k = len(kids)
            # Prefix products: prefix[i] = base_p * prod_{j < i} msg_up[kids[j]]
            prefix: list[Factor[Any]] = [base_p]
            for i in range(k - 1):
                nxt = prefix[-1].multiply(msg_up[kids[i]], semiring, max_entries=max_entries)
                prefix.append(nxt)

            # Suffix products: suffix[i] = prod_{j > i} msg_up[kids[j]]
            suffix: list[Factor[Any]] = [Factor.one(semiring)] * k
            cur = Factor.one(semiring)
            for i in range(k - 2, -1, -1):
                cur = cur.multiply(msg_up[kids[i + 1]], semiring, max_entries=max_entries)
                suffix[i] = cur

            for i, c_idx in enumerate(kids):
                cav = prefix[i].multiply(suffix[i], semiring, max_entries=max_entries)
                c_sep = plan.bags[c_idx].separator
                m_p_to_c = cav.project(c_sep, semiring)
                if stats is not None:
                    stats.observe_frontier(m_p_to_c.support_size)
                msg_down[c_idx] = m_p_to_c
    except FactorTooLargeError as exc:
        raise _tree_frontier_error(
            plan,
            query=query,
            actual_entries=exc.actual_entries,
            max_frontier_states=exc.max_entries,
            scope=exc.scope,
        ) from exc
    return beliefs


def _select_count_semiring(plan: TreePlan, mod: int | None) -> tuple[Semiring[Any], str]:
    if mod is not None:
        return ModPSemiring(mod), "int"
    if plan.has_rational:
        return FractionSemiring(), "fraction"
    return ExactIntSemiring(), "int"


def run_tree_count(
    plan: TreePlan,
    *,
    mod: int | None = None,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    return_stats: bool = False,
) -> int | Fraction | tuple[int | Fraction, ExecutionStats]:
    """Exact count / sum of valid path weights via Shenoy-Shafer junction-tree contraction."""
    t0 = time.perf_counter() if return_stats else 0.0
    semiring, sem_kind = _select_count_semiring(plan, mod)
    limit = _resolve_tree_limit(
        plan,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        semiring_kind=sem_kind,
        query="count",
    )
    tracker = _StatsTracker() if return_stats else None
    up = _run_tree_upward(plan, semiring, max_entries=limit, keep_messages=False, stats=tracker, query="count")
    if up is None:
        ans: int | Fraction = 0
    else:
        global_const, _, _, _, comp_z = up
        total = global_const
        for z_r in comp_z.values():
            total = semiring.mul(total, z_r)
        if isinstance(total, Fraction) and total.denominator == 1:
            ans = total.numerator
        else:
            ans = total
    if return_stats:
        assert tracker is not None
        return ans, ExecutionStats(
            query="count",
            program_name=plan.program_name,
            backend="tree",
            planning_time_s=plan.planning_time_s,
            execution_time_s=time.perf_counter() - t0,
            peak_frontier_states=tracker.peak_frontier_states,
            total_expanded_states=tracker.total_expanded_states,
            total_merged_states=tracker.total_merged_states,
            num_steps=len(plan.bags),
            estimated_peak_cut_bits=plan.peak_bag_bits,
            estimated_total_work_bits=plan.total_work_bits,
            selected_planner=f"tree:{plan.method}",
            estimated_memory_mb=plan.estimate_memory_mb(semiring_kind=sem_kind),
        )
    return ans


def run_tree_prob(
    plan: TreePlan,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    return_stats: bool = False,
) -> Fraction | tuple[Fraction, ExecutionStats]:
    """Exact constraint-satisfaction probability via junction-tree contraction."""
    t0 = time.perf_counter() if return_stats else 0.0
    sem_kind = "fraction" if plan.has_rational else "int"
    semiring: Semiring[Any] = ProbabilitySemiring() if plan.has_rational else _NonNegIntSemiring()
    limit = _resolve_tree_limit(
        plan,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        semiring_kind=sem_kind,
        query="prob",
    )
    tracker = _StatsTracker() if return_stats else None
    up = _run_tree_upward(plan, semiring, max_entries=limit, keep_messages=False, stats=tracker, query="prob")
    if up is None:
        p = Fraction(0)
    else:
        global_const, _, _, _, comp_z = up
        total = global_const
        for z_r in comp_z.values():
            total = semiring.mul(total, z_r)
        prior_sem = ProbabilitySemiring()
        prior: Any = 1 if not plan.has_rational else Fraction(1)
        for v in plan.choice_nids:
            dom, wts = plan.nodes[v].data
            if wts is None:
                prior = prior * len(dom)
            elif not plan.has_rational:
                prior = prior * sum(wts)
            else:
                prior = prior * sum((prior_sem.coerce(w) for w in wts), Fraction(0))
        if prior == 0:
            p = Fraction(0)
        elif type(total) is int and type(prior) is int:
            p = Fraction(total, prior)
        else:
            p = Fraction(total) / Fraction(prior)
        if plan.preprocess_prior_ratio != 1:
            p = p / plan.preprocess_prior_ratio
    if return_stats:
        assert tracker is not None
        return p, ExecutionStats(
            query="prob",
            program_name=plan.program_name,
            backend="tree",
            planning_time_s=plan.planning_time_s,
            execution_time_s=time.perf_counter() - t0,
            peak_frontier_states=tracker.peak_frontier_states,
            total_expanded_states=tracker.total_expanded_states,
            total_merged_states=tracker.total_merged_states,
            num_steps=len(plan.bags),
            estimated_peak_cut_bits=plan.peak_bag_bits,
            estimated_total_work_bits=plan.total_work_bits,
            selected_planner=f"tree:{plan.method}",
            estimated_memory_mb=plan.estimate_memory_mb(semiring_kind=sem_kind),
        )
    return p


def run_tree_gf(
    plan: TreePlan,
    *,
    exact_rational: bool = False,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    return_stats: bool = False,
) -> Poly | tuple[Poly, ExecutionStats]:
    """Exact multivariate generating function via junction-tree contraction over `PolySemiring`."""
    t0 = time.perf_counter() if return_stats else 0.0
    semiring = PolySemiring(exact_rational=exact_rational)
    limit = _resolve_tree_limit(
        plan,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        semiring_kind="poly",
        query="gf",
    )
    tracker = _StatsTracker() if return_stats else None
    up = _run_tree_upward(plan, semiring, max_entries=limit, keep_messages=False, stats=tracker, query="gf")
    if up is None:
        ans = Poly({})
    else:
        global_const, _, _, _, comp_z = up
        total = global_const
        for z_r in comp_z.values():
            total = semiring.mul(total, z_r)
        ans = total
    if return_stats:
        assert tracker is not None
        return ans, ExecutionStats(
            query="gf",
            program_name=plan.program_name,
            backend="tree",
            planning_time_s=plan.planning_time_s,
            execution_time_s=time.perf_counter() - t0,
            peak_frontier_states=tracker.peak_frontier_states,
            total_expanded_states=tracker.total_expanded_states,
            total_merged_states=tracker.total_merged_states,
            num_steps=len(plan.bags),
            estimated_peak_cut_bits=plan.peak_bag_bits,
            estimated_total_work_bits=plan.total_work_bits,
            selected_planner=f"tree:{plan.method}",
            estimated_memory_mb=plan.estimate_memory_mb(semiring_kind="poly"),
        )
    return ans


def run_tree_dist(
    plan: TreePlan,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    return_stats: bool = False,
) -> dict[Any, Fraction] | tuple[dict[Any, Fraction], ExecutionStats]:
    """Exact conditional distribution over `plan.output_nid` via junction-tree BP."""
    if plan.output_nid is None:
        raise ValueError("dist() requires the program to return a value.")
    t0 = time.perf_counter() if return_stats else 0.0
    use_int = not plan.has_rational
    sem_kind = "int" if use_int else "fraction"
    semiring: Semiring[Any] = _NonNegIntSemiring() if use_int else ProbabilitySemiring()
    limit = _resolve_tree_limit(
        plan,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        semiring_kind=sem_kind,
        query="dist",
    )
    tracker = _StatsTracker() if return_stats else None
    need_downward = plan.output_bag is not None and plan.bags[plan.output_bag].parent is not None
    up = _run_tree_upward(
        plan,
        semiring,
        max_entries=limit,
        keep_messages=need_downward or (plan.output_bag is not None),
        stats=tracker,
        query="dist",
    )
    out: dict[Any, Fraction] = {}
    if up is not None:
        _, psi, comb, msg_up, comp_z = up
        if not plan.output_scope:
            env: dict[int, Any] = {}
            _eval_nodes_env(plan.output_nodes, env)
            out = {env[plan.output_nid]: Fraction(1)}
        else:
            assert plan.output_bag is not None
            if need_downward:
                beliefs = _run_tree_downward(
                    plan, semiring, psi, comb, msg_up, max_entries=limit, stats=tracker, query="dist"
                )
                bag_belief = beliefs[plan.output_bag]
            else:
                bag_belief = comb[plan.output_bag]
            out_factor = bag_belief.project(plan.output_scope, semiring)
            z_comp = comp_z[plan.bag_component[plan.output_bag]]
            raw: dict[Any, Any] = {}
            zero = semiring.zero
            for key, w in out_factor.entries.items():
                env = dict(zip(out_factor.scope, key))
                _eval_nodes_env(plan.output_nodes, env)
                val = env[plan.output_nid]
                raw[val] = raw.get(val, zero) + w
            if use_int:
                out = {k: Fraction(v, z_comp) for k, v in raw.items() if v != 0}
            else:
                out = {k: Fraction(v) / Fraction(z_comp) for k, v in raw.items() if v != 0}

    if return_stats:
        assert tracker is not None
        return out, ExecutionStats(
            query="dist",
            program_name=plan.program_name,
            backend="tree",
            planning_time_s=plan.planning_time_s,
            execution_time_s=time.perf_counter() - t0,
            peak_frontier_states=tracker.peak_frontier_states,
            total_expanded_states=tracker.total_expanded_states,
            total_merged_states=tracker.total_merged_states,
            num_steps=len(plan.bags),
            estimated_peak_cut_bits=plan.peak_bag_bits,
            estimated_total_work_bits=plan.total_work_bits,
            selected_planner=f"tree:{plan.method}",
            estimated_memory_mb=plan.estimate_memory_mb(semiring_kind=sem_kind),
        )
    return out


def run_tree_marginals(
    plan: TreePlan,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    return_stats: bool = False,
) -> dict[int, dict[Any, Fraction]] | tuple[dict[int, dict[Any, Fraction]], ExecutionStats]:
    """Exact posterior marginals for every choice via two-pass Shenoy-Shafer junction-tree BP."""
    t0 = time.perf_counter() if return_stats else 0.0
    use_int = not plan.has_rational
    sem_kind = "int" if use_int else "fraction"
    semiring: Semiring[Any] = _NonNegIntSemiring() if use_int else ProbabilitySemiring()
    limit = _resolve_tree_limit(
        plan,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        semiring_kind=sem_kind,
        query="marginals",
    )
    tracker = _StatsTracker() if return_stats else None
    up = _run_tree_upward(
        plan, semiring, max_entries=limit, keep_messages=True, stats=tracker, query="marginals"
    )
    result: dict[int, dict[Any, Fraction]] = {}
    if up is not None:
        _, psi, comb, msg_up, comp_z = up
        beliefs = _run_tree_downward(
            plan, semiring, psi, comb, msg_up, max_entries=limit, stats=tracker, query="marginals"
        )
        for v in plan.choice_nids:
            b_idx = plan.unary_owner[v]
            z_comp = comp_z[plan.bag_component[b_idx]]
            marg = beliefs[b_idx].project((v,), semiring)
            if use_int:
                result[v] = {k[0]: Fraction(w, z_comp) for k, w in marg.entries.items() if w != 0}
            else:
                result[v] = {k[0]: Fraction(w) / Fraction(z_comp) for k, w in marg.entries.items() if w != 0}

    if return_stats:
        assert tracker is not None
        return result, ExecutionStats(
            query="marginals",
            program_name=plan.program_name,
            backend="tree",
            planning_time_s=plan.planning_time_s,
            execution_time_s=time.perf_counter() - t0,
            peak_frontier_states=tracker.peak_frontier_states,
            total_expanded_states=tracker.total_expanded_states,
            total_merged_states=tracker.total_merged_states,
            num_steps=len(plan.bags) * 2,
            estimated_peak_cut_bits=plan.peak_bag_bits,
            estimated_total_work_bits=plan.total_work_bits,
            selected_planner=f"tree:{plan.method}",
            estimated_memory_mb=plan.estimate_memory_mb(semiring_kind=sem_kind),
        )
    return result


def _build_exact_cdf(items: list[tuple[tuple[Any, ...], Any]], *, use_int: bool) -> tuple[list[tuple[Any, ...]], list[int], int]:
    """Convert `(values_tuple, mass)` pairs into exact integer cumulative tickets for O(log k) sampling."""
    keys = [k for k, _ in items]
    if use_int:
        cum: list[int] = []
        total = 0
        for _, w in items:
            total += int(w)
            cum.append(total)
        return keys, cum, total
    scale = math.lcm(*(Fraction(w).denominator for _, w in items))
    cum = []
    total = 0
    for _, w in items:
        fw = Fraction(w)
        total += fw.numerator * (scale // fw.denominator)
        cum.append(total)
    return keys, cum, total


def run_tree_sample(
    prog: TracedProgram,
    plan: TreePlan,
    *,
    n: int = 1,
    seed: int | None = None,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    return_stats: bool = False,
) -> list[Any] | tuple[list[Any], ExecutionStats]:
    """Exact independent ancestral samples via upward contraction + top-down junction-tree sampling."""
    if type(n) is not int or n < 0:
        raise ValueError("sample() n must be a nonnegative integer")
    t0 = time.perf_counter() if return_stats else 0.0
    use_int = not plan.has_rational
    sem_kind = "int" if use_int else "fraction"
    semiring: Semiring[Any] = _NonNegIntSemiring() if use_int else ProbabilitySemiring()
    limit = _resolve_tree_limit(
        plan,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        semiring_kind=sem_kind,
        query="sample",
    )
    tracker = _StatsTracker() if return_stats else None
    up = _run_tree_upward(
        plan, semiring, max_entries=limit, keep_messages=True, stats=tracker, query="sample"
    )
    if up is None:
        raise ValueError("Cannot sample from a program with zero valid paths.")
    _, _, comb, _, _ = up

    # Precompute conditional sampling tables top-down across the junction forest
    top_down = list(reversed(plan.decomposition.postorder))
    sampled_so_far: set[int] = set()
    # Each step: (cond_vars, new_vars, table: dict[cond_key -> (val_tuples, cum_tickets, total)])
    sampling_steps: list[
        tuple[tuple[int, ...], tuple[int, ...], dict[tuple[Any, ...], tuple[list[tuple[Any, ...]], list[int], int]]]
    ] = []

    for b_idx in top_down:
        f = comb[b_idx]
        cond_idx: list[int] = []
        cond_vars: list[int] = []
        new_idx: list[int] = []
        new_vars: list[int] = []
        for pos, v in enumerate(f.scope):
            if v in sampled_so_far:
                cond_idx.append(pos)
                cond_vars.append(v)
            else:
                new_idx.append(pos)
                new_vars.append(v)
        if not new_vars:
            continue
        sampled_so_far.update(new_vars)
        grouped: dict[tuple[Any, ...], list[tuple[tuple[Any, ...], Any]]] = {}
        c_t = tuple(cond_idx)
        n_t = tuple(new_idx)
        for k, w in f.entries.items():
            ck = tuple(k[i] for i in c_t)
            nk = tuple(k[i] for i in n_t)
            lst = grouped.get(ck)
            if lst is None:
                grouped[ck] = [(nk, w)]
            else:
                lst.append((nk, w))
        cdf_map = {ck: _build_exact_cdf(items, use_int=use_int) for ck, items in grouped.items()}
        sampling_steps.append((tuple(cond_vars), tuple(new_vars), cdf_map))

    output_nodes = dependency_order(prog.nodes, [] if prog.output_nid is None else [prog.output_nid])
    rng = random.Random(seed)
    samples: list[Any] = []
    for _ in range(n):
        assignment: dict[int, Any] = {}
        for cond_vars, new_vars, cdf_map in sampling_steps:
            ck = tuple(assignment[v] for v in cond_vars)
            keys, cum, total = cdf_map[ck]
            if len(keys) == 1:
                chosen = keys[0]
            else:
                ticket = rng.randrange(total)
                idx = bisect.bisect_right(cum, ticket)
                chosen = keys[idx]
            for v, val in zip(new_vars, chosen):
                assignment[v] = val
        samples.append(eval_concrete(output_nodes, prog.output_nid, prog.output_structure, assignment))

    if return_stats:
        assert tracker is not None
        return samples, ExecutionStats(
            query="sample",
            program_name=plan.program_name,
            backend="tree",
            planning_time_s=plan.planning_time_s,
            execution_time_s=time.perf_counter() - t0,
            peak_frontier_states=tracker.peak_frontier_states,
            total_expanded_states=tracker.total_expanded_states,
            total_merged_states=tracker.total_merged_states,
            num_steps=len(plan.bags),
            estimated_peak_cut_bits=plan.peak_bag_bits,
            estimated_total_work_bits=plan.total_work_bits,
            selected_planner=f"tree:{plan.method}",
            estimated_memory_mb=plan.estimate_memory_mb(semiring_kind=sem_kind),
        )
    return samples
