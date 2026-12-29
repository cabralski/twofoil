"""Exact structural frontier compression & canonical sharing (v0.8).

Implements three strictly exact structural compression primitives inspired by
boundary-MPS compression (`arXiv:2610.06574`, exact only):
  1. **Dynamic factored frontier contraction** (`FactoredFrontier`, `try_factor_split`,
     `run_factored_forward`): maintains the frontier as a product of disjoint sparse
     factors `F(a,b,c,d) = G(a,b) * H(c,d)` instead of materializing Cartesian products
     of independent live variable groups, plus exact Gauss-Lemma rank-1 re-factorization.
  2. **Exact Hopcroft DFA / transition-table minimization** (`MinimizedAutomaton`,
     `minimize_dfa`, `minimize_transition_table`): reduces finite automata to minimal
     canonical state spaces before tracing or streaming execution.
  3. **Canonical hash-consed Multi-Terminal Decision Diagram (`MTBDD`)**: shares
     identical substructures across sparse factors and frontier tables with exact
     `from_factor`, `to_factor`, `apply`, `restrict`, and `sum_out`.
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Generic, TypeVar

from twofoil.compiler import CompiledPlan, Step
from twofoil.engine import (
    DEFAULT_MAX_FRONTIER_STATES,
    ExecutionStats,
    FrontierTooWideError,
    _eval_op,
    _format_frontier_error,
    _get_fold_distribution,
    _StatsTracker,
    check_plan_budget,
    eval_ntt_fold,
)
from twofoil.factors import Factor, FactorTooLargeError, multiply_factors
from twofoil.semirings import (
    ExactIntSemiring,
    FractionSemiring,
    ModPSemiring,
    Semiring,
)

T = TypeVar("T")


# ---------------------------------------------------------------------------
# 1. Dynamic Exact Factored Frontier Execution (F(A, B) = G(A) * H(B))
# ---------------------------------------------------------------------------


def try_factor_split(
    factor: Factor[T],
    semiring: Semiring[T],
) -> tuple[Factor[T], Factor[T]] | None:
    """Attempt an EXACT rank-1 decoupling `F(v, rest) = G(v) * H(rest)` over `semiring`.

    Uses exact cross-multiplication (no floating-point rounding) and Gauss's Lemma
    GCD normalization for `ExactIntSemiring`, exact rational division for
    `FractionSemiring`, and modular inverse for prime-modulus `ModPSemiring`.
    Returns `(G, H)` if `factor` decouples cleanly, else `None`.
    """
    if factor.arity < 2 or factor.support_size < 2:
        return None
    is_int = isinstance(semiring, ExactIntSemiring)
    is_frac = isinstance(semiring, FractionSemiring)
    is_mod = isinstance(semiring, ModPSemiring)
    if not (is_int or is_frac or is_mod):
        return None

    scope = factor.scope
    entries = factor.entries
    n_vars = len(scope)

    for axis in range(n_vars):
        var = scope[axis]
        rest_scope = scope[:axis] + scope[axis + 1 :]
        # Group entries by value of `var`
        slices: dict[Any, dict[tuple[Any, ...], Any]] = {}
        for k, w in entries.items():
            v_val = k[axis]
            r_key = k[:axis] + k[axis + 1 :]
            sl = slices.get(v_val)
            if sl is None:
                slices[v_val] = {r_key: w}
            else:
                sl[r_key] = w

        if len(slices) == 1:
            # Degenerate constant variable: always splits trivially!
            (v_only, sl_only), = slices.items()
            return (
                Factor((var,), {(v_only,): semiring.one}),
                Factor(rest_scope, sl_only),
            )

        # Quick necessary condition: support must be a Cartesian product
        it = iter(slices.items())
        v0, sl0 = next(it)
        m_rest = len(sl0)
        if m_rest * len(slices) != len(entries):
            continue
        if any(len(sl) != m_rest for _, sl in slices.items()):
            continue

        # Verify exact proportionality of every slice to sl0 via cross-multiplication
        r_pivot, w0_piv = next(iter(sl0.items()))
        if semiring.is_zero(w0_piv):
            continue

        if is_int:
            proportional = True
            for v_val, sl in slices.items():
                if v_val == v0:
                    continue
                wi_piv = sl.get(r_pivot)
                if wi_piv is None:
                    proportional = False
                    break
                for rk, w0_r in sl0.items():
                    wi_r = sl.get(rk)
                    if wi_r is None or wi_r * w0_piv != w0_r * wi_piv:
                        proportional = False
                        break
                if not proportional:
                    break
            if not proportional:
                continue
            # Gauss's Lemma: divide sl0 by its exact GCD -> primitive integer vector H;
            # every G(v) = sl[r_pivot] // H[r_pivot] is guaranteed to be an exact int!
            g = 0
            for w0_r in sl0.values():
                g = math.gcd(g, abs(int(w0_r)))
            if g == 0:
                continue
            h_entries = {rk: int(w0_r) // g for rk, w0_r in sl0.items()}
            h_piv = h_entries[r_pivot]
            g_entries = {(v_val,): int(sl[r_pivot]) // h_piv for v_val, sl in slices.items()}
            return Factor((var,), g_entries), Factor(rest_scope, h_entries)  # type: ignore[arg-type]

        if is_frac:
            proportional = True
            g_entries_f: dict[tuple[Any, ...], Any] = {(v0,): Fraction(1)}
            for v_val, sl in slices.items():
                if v_val == v0:
                    continue
                wi_piv = sl.get(r_pivot)
                if wi_piv is None:
                    proportional = False
                    break
                ratio = wi_piv / w0_piv
                for rk, w0_r in sl0.items():
                    wi_r = sl.get(rk)
                    if wi_r is None or wi_r != w0_r * ratio:
                        proportional = False
                        break
                if not proportional:
                    break
                g_entries_f[(v_val,)] = ratio
            if not proportional:
                continue
            return Factor((var,), g_entries_f), Factor(rest_scope, sl0)

        if is_mod:
            mod = semiring.mod
            if math.gcd(int(w0_piv), mod) != 1:
                continue
            inv_w0 = pow(int(w0_piv), -1, mod)
            proportional = True
            g_entries_m: dict[tuple[Any, ...], Any] = {(v0,): 1 % mod}
            for v_val, sl in slices.items():
                if v_val == v0:
                    continue
                wi_piv = sl.get(r_pivot)
                if wi_piv is None:
                    proportional = False
                    break
                ratio_m = (int(wi_piv) * inv_w0) % mod
                for rk, w0_r in sl0.items():
                    wi_r = sl.get(rk)
                    if wi_r is None or (int(wi_r) % mod) != (int(w0_r) * ratio_m) % mod:
                        proportional = False
                        break
                if not proportional:
                    break
                g_entries_m[(v_val,)] = ratio_m
            if not proportional:
                continue
            return Factor((var,), g_entries_m), Factor(rest_scope, sl0)

    return None


class FactoredFrontier(Generic[T]):
    """Exact dynamically factored frontier `scale * prod_i factors[i]` over disjoint scopes."""

    def __init__(self, semiring: Semiring[T]) -> None:
        self.semiring = semiring
        self.scale: T = semiring.one
        self.factors: list[Factor[T]] = []
        self._var_to_idx: dict[int, int] = {}
        self.is_zero: bool = False

    def _rebuild_index(self) -> None:
        self._var_to_idx = {}
        for idx, f in enumerate(self.factors):
            for v in f.scope:
                self._var_to_idx[v] = idx

    @property
    def total_entries(self) -> int:
        if self.is_zero:
            return 0
        return sum(f.support_size for f in self.factors) if self.factors else 1

    @property
    def num_components(self) -> int:
        return len(self.factors)

    def clear_zero(self) -> None:
        self.is_zero = True
        self.scale = self.semiring.zero
        self.factors = []
        self._var_to_idx = {}

    def multiply_scalar(self, val: T) -> None:
        if self.is_zero:
            return
        if self.semiring.is_zero(val):
            self.clear_zero()
            return
        self.scale = self.semiring.mul(self.scale, val)
        if self.semiring.is_zero(self.scale):
            self.clear_zero()

    def add_independent_factor(self, factor: Factor[T]) -> None:
        """Add a factor whose scope is disjoint from all existing frontier variables."""
        if self.is_zero:
            return
        if factor.is_zero:
            self.clear_zero()
            return
        if not factor.scope:
            self.multiply_scalar(factor.entries[()])
            return
        idx = len(self.factors)
        self.factors.append(factor)
        for v in factor.scope:
            self._var_to_idx[v] = idx

    def pop_touching(self, vars_needed: Iterable[int], *, max_entries: int | None = None) -> Factor[T]:
        """Extract and join ONLY the factors containing any variable in `vars_needed`."""
        idxs = sorted({self._var_to_idx[v] for v in vars_needed if v in self._var_to_idx})
        if not idxs:
            return Factor.one(self.semiring)
        if len(idxs) == 1:
            f = self.factors.pop(idxs[0])
            self._rebuild_index()
            return f
        picked = [self.factors[i] for i in idxs]
        for i in reversed(idxs):
            self.factors.pop(i)
        self._rebuild_index()
        return multiply_factors(picked, self.semiring, max_entries=max_entries)

    def put_factor(self, factor: Factor[T], *, try_split: bool = False) -> None:
        """Insert an updated factor back into the frontier, optionally rank-1 splitting it."""
        if self.is_zero:
            return
        if factor.is_zero:
            self.clear_zero()
            return
        if not factor.scope:
            self.multiply_scalar(factor.entries[()])
            return
        if try_split and factor.arity >= 2 and factor.support_size >= 2:
            queue = [factor]
            while queue:
                cur = queue.pop()
                split = try_factor_split(cur, self.semiring)
                if split is not None:
                    g, h = split
                    queue.append(g)
                    queue.append(h)
                else:
                    self.add_independent_factor(cur)
            return
        self.add_independent_factor(factor)

    def drop_variables(self, drop_vars: Sequence[int], *, try_split: bool = True) -> None:
        """Eliminate (sum out) each variable in `drop_vars` inside its local factor only."""
        if self.is_zero or not drop_vars:
            return
        by_idx: dict[int, list[int]] = {}
        for v in drop_vars:
            idx = self._var_to_idx.get(v)
            if idx is not None:
                by_idx.setdefault(idx, []).append(v)
        if not by_idx:
            return
        updated: list[Factor[T]] = []
        for idx in sorted(by_idx, reverse=True):
            f = self.factors.pop(idx)
            reduced = f.eliminate(by_idx[idx], self.semiring)
            if reduced.is_zero:
                self.clear_zero()
                return
            updated.append(reduced)
        self._rebuild_index()
        for f in updated:
            self.put_factor(f, try_split=try_split)

    def materialize(
        self,
        keep_order: Sequence[int] = (),
        *,
        max_entries: int | None = None,
    ) -> dict[tuple[Any, ...], T]:
        """Materialize the final factored frontier into a standard flat dict."""
        if self.is_zero:
            return {}
        if not self.factors:
            return {(): self.scale} if not self.semiring.is_zero(self.scale) else {}
        prod = multiply_factors(self.factors, self.semiring, max_entries=max_entries)
        if prod.is_zero:
            return {}
        if self.scale != self.semiring.one:
            prod = prod.scale(self.scale, self.semiring)
        if keep_order:
            ordered = tuple(v for v in keep_order if v in prod.scope)
            if ordered:
                prod = prod.align(ordered)
        return prod.entries


def run_factored_forward(
    plan: CompiledPlan,
    semiring: Semiring[Any],
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    query: str | None = None,
    try_rank1_split: bool = True,
    return_stats: bool = False,
) -> dict[tuple[Any, ...], Any] | tuple[dict[tuple[Any, ...], Any], ExecutionStats]:
    """Execute a `CompiledPlan` with exact dynamic sparse frontier factorization.

    Instead of multiplying independent live variables into a single flat dictionary,
    maintains disjoint sparse factors `F = scale * prod_i F_i(S_i)`, joining only
    the factors touched by each `OP` / `REQUIRE` / `WEIGHT` step and re-factoring
    decoupled blocks via exact Gauss-Lemma rank-1 splitting.
    """
    t0 = time.perf_counter() if return_stats else 0.0
    tracker = _StatsTracker() if return_stats else None
    # Note: do NOT run pre-flight unconstrained cut rejection here because factored
    # frontiers can compress wide unconstrained Cartesian products down to O(n * d)!
    from twofoil.engine import resolve_frontier_limit

    limit = resolve_frontier_limit(
        plan,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
    )
    if max_cut_bits is not None:
        if (
            isinstance(max_cut_bits, bool)
            or not isinstance(max_cut_bits, (int, float))
            or not math.isfinite(max_cut_bits)
            or max_cut_bits <= 0
        ):
            raise ValueError("max_cut_bits must be a positive finite number or None")

    const_vals: dict[int, Any] = {n.nid: n.data for n in plan.nodes if n.op == "CONST"}
    fold_cache: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] | None = (
        {} if plan.ntt_folds else None
    )
    ff = FactoredFrontier(semiring)
    if tracker is not None:
        tracker.observe_frontier(1)

    is_zero = semiring.is_zero
    mul = semiring.mul
    coerce = semiring.coerce

    try:
        for step_idx, step in enumerate(plan.steps):
            if ff.is_zero:
                break
            kind = step.kind
            if kind == "CONST":
                continue

            if kind == "CHOOSE":
                dom, wts = step.node.data
                f = Factor.from_unary(step.nid, dom, wts, semiring)
                if step.nid in step.drop_after:
                    f = f.eliminate((step.nid,), semiring)
                ff.add_independent_factor(f)
                if tracker is not None:
                    tracker.record_step(len(dom), max(0, len(dom) - f.support_size), ff.total_entries)

            elif kind == "NTT_FOLD":
                dom_f, wts_f = _get_fold_distribution(step.nid, step.node.data, fold_cache)
                f = Factor.from_unary(step.nid, dom_f, wts_f, semiring)
                if step.nid in step.drop_after:
                    f = f.eliminate((step.nid,), semiring)
                ff.add_independent_factor(f)
                if tracker is not None:
                    tracker.record_step(len(dom_f), 0, ff.total_entries)

            elif kind == "OP":
                node = step.node
                non_const_args = [a for a in node.args if a not in const_vals]
                local = ff.pop_touching(non_const_args, max_entries=limit)
                arg_pos = {v: i for i, v in enumerate(local.scope)}
                keep_self = step.nid not in step.drop_after
                out_scope = local.scope + ((step.nid,) if keep_self else ())
                new_entries: dict[tuple[Any, ...], Any] = {}
                expanded = 0
                for k, mass in local.entries.items():
                    arg_vals = [
                        const_vals[a] if a in const_vals else k[arg_pos[a]]
                        for a in node.args
                    ]
                    val = _eval_op(node, arg_vals)
                    expanded += 1
                    nk = k + (val,) if keep_self else k
                    new_entries[nk] = mass
                out_f = Factor(out_scope, new_entries)
                # Drop any dead inputs inside this local factor
                local_drops = [v for v in step.drop_after if v in out_f.scope]
                if local_drops:
                    out_f = out_f.eliminate(local_drops, semiring)
                ff.put_factor(out_f, try_split=try_rank1_split and bool(local_drops))
                # Also drop any remaining dead vars in other factors (if any)
                rem_drops = [v for v in step.drop_after if v not in local_drops and v != step.nid]
                if rem_drops:
                    ff.drop_variables(rem_drops, try_split=try_rank1_split)
                if tracker is not None:
                    merged = max(0, expanded - out_f.support_size)
                    tracker.record_step(expanded, merged, ff.total_entries)

            elif kind == "REQUIRE":
                if step.nid in const_vals:
                    if not const_vals[step.nid]:
                        ff.clear_zero()
                else:
                    local = ff.pop_touching((step.nid,), max_entries=limit)
                    pos = local.scope.index(step.nid)
                    kept = {k: m for k, m in local.entries.items() if k[pos]}
                    out_f = Factor(local.scope, kept)
                    local_drops = [v for v in step.drop_after if v in out_f.scope]
                    if local_drops:
                        out_f = out_f.eliminate(local_drops, semiring)
                    ff.put_factor(out_f, try_split=try_rank1_split and bool(local_drops))
                rem_drops = [v for v in step.drop_after if v in ff._var_to_idx]
                if rem_drops:
                    ff.drop_variables(rem_drops, try_split=try_rank1_split)
                if tracker is not None:
                    tracker.observe_frontier(ff.total_entries)

            elif kind == "WEIGHT":
                if step.nid in const_vals:
                    ff.multiply_scalar(coerce(const_vals[step.nid]))
                else:
                    local = ff.pop_touching((step.nid,), max_entries=limit)
                    pos = local.scope.index(step.nid)
                    weighted: dict[tuple[Any, ...], Any] = {}
                    for k, m in local.entries.items():
                        w = coerce(k[pos])
                        if not is_zero(w):
                            nm = mul(m, w)
                            if not is_zero(nm):
                                weighted[k] = nm
                    out_f = Factor(local.scope, weighted)
                    local_drops = [v for v in step.drop_after if v in out_f.scope]
                    if local_drops:
                        out_f = out_f.eliminate(local_drops, semiring)
                    ff.put_factor(out_f, try_split=try_rank1_split and bool(local_drops))
                rem_drops = [v for v in step.drop_after if v in ff._var_to_idx]
                if rem_drops:
                    ff.drop_variables(rem_drops, try_split=try_rank1_split)
                if tracker is not None:
                    tracker.observe_frontier(ff.total_entries)

            else:
                raise TypeError(f"Factored frontier execution does not support step kind {kind!r}")

            if limit is not None and ff.total_entries > limit:
                raise _format_frontier_error(
                    plan,
                    query=query,
                    actual_frontier_states=ff.total_entries,
                    max_frontier_states=limit,
                    step_index=step_idx,
                )

        final_keep = (
            (plan.output_nid,)
            if (plan.keep_output and plan.output_nid is not None and plan.output_nid not in const_vals)
            else ()
        )
        result = ff.materialize(keep_order=final_keep, max_entries=limit)
    except FactorTooLargeError as exc:
        raise _format_frontier_error(
            plan,
            query=query,
            actual_frontier_states=exc.actual_entries,
            max_frontier_states=exc.max_entries,
        ) from exc

    if return_stats:
        assert tracker is not None
        exec_stats = tracker.freeze(
            query=query or "forward",
            program_name=plan.program_name,
            backend="factored_dp",
            planning_time_s=plan.planning_time_s,
            execution_time_s=time.perf_counter() - t0,
            num_steps=len(plan.steps),
            plan=plan,
        )
        return result, exec_stats
    return result


# ---------------------------------------------------------------------------
# 2. Exact Hopcroft Automaton / DFA / Transition-Table Minimization
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MinimizedAutomaton:
    """Minimal canonical DFA / Moore transition table from Hopcroft partition refinement."""

    start: int
    accept: frozenset[int]
    transitions: dict[tuple[int, Any], int]
    alphabet: frozenset[Any]
    state_map: dict[Any, int]
    original_states: int
    minimal_states: int


def minimize_transition_table(
    start: Any,
    alphabet: Sequence[Any],
    transitions: Mapping[tuple[Any, Any], Any],
    *,
    accept: Iterable[Any] = (),
    state_outputs: Mapping[Any, Any] | None = None,
    dead_state: Any = None,
) -> MinimizedAutomaton:
    """Exact Hopcroft partition-refinement minimization of a finite automaton or Moore table.

    Removes unreachable states (and dead states if `accept` is specified without
    `state_outputs`), merges all Myhill-Nerode equivalent states in
    O(|alphabet| * |Q| log |Q|) time, and renumbers surviving states canonically
    starting from `0` (the start state).
    """
    alpha = tuple(dict.fromkeys(alphabet))
    accept_set = set(accept)

    # 1. BFS from `start` to find all reachable states
    reachable: list[Any] = [start]
    seen: set[Any] = {start}
    q = deque([start])
    while q:
        s = q.popleft()
        for sym in alpha:
            nxt = transitions.get((s, sym), dead_state)
            if nxt is not None and nxt != dead_state and nxt not in seen:
                seen.add(nxt)
                reachable.append(nxt)
                q.append(nxt)

    orig_count = len(reachable)

    # Add an explicit sink sentinel for missing/dead transitions during refinement
    sink = object()
    all_states = reachable + [sink]

    # 2. Initial partition by output signature (accept/reject or Moore state output)
    sig_groups: dict[Any, set[Any]] = {}
    if state_outputs is not None:
        for s in reachable:
            sig = state_outputs.get(s)
            sig_groups.setdefault(sig, set()).add(s)
        sig_groups.setdefault(sink, set()).add(sink)
    else:
        acc_grp = {s for s in reachable if s in accept_set}
        non_grp = {s for s in reachable if s not in accept_set}
        non_grp.add(sink)
        if acc_grp:
            sig_groups[True] = acc_grp
        if non_grp:
            sig_groups[False] = non_grp

    partitions: list[set[Any]] = [g for g in sig_groups.values() if g]

    # Build inverse transition map: (target_state, sym) -> set of predecessor states
    inv_trans: dict[tuple[Any, Any], set[Any]] = {}
    for s in all_states:
        for sym in alpha:
            if s is sink:
                nxt = sink
            else:
                raw_nxt = transitions.get((s, sym), dead_state)
                nxt = sink if (raw_nxt is None or raw_nxt == dead_state or raw_nxt not in seen) else raw_nxt
            inv_trans.setdefault((nxt, sym), set()).add(s)

    # 3. Hopcroft worklist refinement
    worklist: deque[frozenset[Any]] = deque(frozenset(p) for p in partitions)
    while worklist:
        splitter = worklist.popleft()
        for sym in alpha:
            preds: set[Any] = set()
            for tgt in splitter:
                p_set = inv_trans.get((tgt, sym))
                if p_set:
                    preds.update(p_set)
            if not preds:
                continue
            new_partitions: list[set[Any]] = []
            for block in partitions:
                inter = block & preds
                if inter and len(inter) < len(block):
                    diff = block - preds
                    new_partitions.append(inter)
                    new_partitions.append(diff)
                    # Push smaller half (or both if block was already queued)
                    smaller = inter if len(inter) <= len(diff) else diff
                    worklist.append(frozenset(smaller))
                else:
                    new_partitions.append(block)
            partitions = new_partitions

    # 4. Identify sink block (all states equivalent to sink cannot reach accept)
    sink_block_idx: int | None = None
    for idx, block in enumerate(partitions):
        if sink in block:
            sink_block_idx = idx
            break

    # Map original reachable states -> block index
    raw_block_of: dict[Any, int] = {}
    for idx, block in enumerate(partitions):
        for s in block:
            if s is not sink:
                raw_block_of[s] = idx

    # Drop states equivalent to sink (unless start itself is dead — keep start as 0)
    start_block = raw_block_of[start]
    # Canonical BFS numbering starting at `start_block -> 0`
    block_to_id: dict[int, int] = {start_block: 0}
    bfs_q = deque([start_block])
    block_rep: dict[int, Any] = {}
    for s in reachable:
        b = raw_block_of[s]
        if b not in block_rep:
            block_rep[b] = s

    min_trans: dict[tuple[int, Any], int] = {}
    min_accept: set[int] = set()
    if start in accept_set:
        min_accept.add(0)

    while bfs_q:
        b = bfs_q.popleft()
        bid = block_to_id[b]
        rep_s = block_rep[b]
        if rep_s in accept_set:
            min_accept.add(bid)
        if b == sink_block_idx and state_outputs is None:
            continue
        for sym in alpha:
            raw_nxt = transitions.get((rep_s, sym), dead_state)
            if raw_nxt is None or raw_nxt == dead_state or raw_nxt not in seen:
                continue
            nb = raw_block_of[raw_nxt]
            if nb == sink_block_idx and state_outputs is None:
                continue
            if nb not in block_to_id:
                block_to_id[nb] = len(block_to_id)
                bfs_q.append(nb)
            min_trans[(bid, sym)] = block_to_id[nb]

    state_map = {s: block_to_id[b] for s, b in raw_block_of.items() if b in block_to_id}
    return MinimizedAutomaton(
        start=0,
        accept=frozenset(min_accept),
        transitions=min_trans,
        alphabet=frozenset(alpha),
        state_map=state_map,
        original_states=orig_count,
        minimal_states=len(block_to_id),
    )


def minimize_dfa(dfa: Any) -> Any:
    """Minimize a `twofoil.regex.DFA` in place (returning a minimal `DFA`)."""
    from twofoil.regex import DFA

    mini = minimize_transition_table(
        dfa.start,
        sorted(dfa.alphabet),
        dfa.transitions,
        accept=dfa.accept,
    )
    return DFA(
        start=mini.start,
        accept=mini.accept,
        transitions=mini.transitions,
        alphabet=mini.alphabet,
    )


# ---------------------------------------------------------------------------
# 3. Canonical Hash-Consed Multi-Terminal Decision Diagram (MTBDD / ADD)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MTBDDNode:
    """Canonical hash-consed node in a Multi-Terminal Decision Diagram."""

    node_id: int
    # None for terminal leaf; otherwise level index into `MTBDD.variables`
    level: int | None
    # For terminal: semiring value; for internal: tuple of (domain_value, child_node_id)
    value: Any = None
    children: tuple[tuple[Any, int], ...] = ()

    @property
    def is_terminal(self) -> bool:
        return self.level is None


class MTBDD(Generic[T]):
    """Canonical reduced Multi-Terminal Decision Diagram with hash-consed structural sharing.

    Represents an exact function `f: D_0 x ... x D_{k-1} -> T` over a semiring `T`,
    deduplicating identical sub-tables (hash-consing) and collapsing redundant
    decision variables whose branches all point to the same child node.
    """

    def __init__(
        self,
        variables: Sequence[int],
        domains: Mapping[int, Sequence[Any]],
        semiring: Semiring[T],
    ) -> None:
        self.variables = tuple(variables)
        self.domains = {v: tuple(dict.fromkeys(domains[v])) for v in self.variables}
        self.semiring = semiring
        self._nodes: list[MTBDDNode] = []
        self._term_table: dict[Any, int] = {}
        self._unique_table: dict[tuple[int, tuple[tuple[Any, int], ...]], int] = {}
        self.zero_id = self.terminal(semiring.zero)
        self.root_id = self.zero_id

    def terminal(self, val: T) -> int:
        key = (type(val), val)
        nid = self._term_table.get(key)
        if nid is not None:
            return nid
        nid = len(self._nodes)
        self._nodes.append(MTBDDNode(node_id=nid, level=None, value=val))
        self._term_table[key] = nid
        return nid

    def make_node(self, level: int, children: Sequence[tuple[Any, int]]) -> int:
        """Hash-cons an internal node, applying the canonical reduction rule."""
        ch_t = tuple(children)
        if not ch_t:
            return self.zero_id
        # Reduction rule: if every branch leads to the exact same child, collapse!
        first_cid = ch_t[0][1]
        if all(cid == first_cid for _, cid in ch_t):
            return first_cid
        key = (level, ch_t)
        nid = self._unique_table.get(key)
        if nid is not None:
            return nid
        nid = len(self._nodes)
        self._nodes.append(MTBDDNode(node_id=nid, level=level, children=ch_t))
        self._unique_table[key] = nid
        return nid

    def node(self, nid: int) -> MTBDDNode:
        return self._nodes[nid]

    @property
    def node_count(self) -> int:
        """Number of unique reachable nodes from `self.root_id`."""
        seen: set[int] = set()
        stack = [self.root_id]
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            nd = self._nodes[u]
            if not nd.is_terminal:
                for _, cid in nd.children:
                    stack.append(cid)
        return len(seen)

    @classmethod
    def from_factor(
        cls,
        factor: Factor[T],
        semiring: Semiring[T],
        *,
        domains: Mapping[int, Sequence[Any]] | None = None,
    ) -> "MTBDD[T]":
        """Compile a sparse `Factor` into a canonical hash-consed `MTBDD`."""
        scope = factor.scope
        inferred_doms: dict[int, tuple[Any, ...]] = {}
        for idx, v in enumerate(scope):
            if domains is not None and v in domains:
                inferred_doms[v] = tuple(dict.fromkeys(domains[v]))
            else:
                vals = list(dict.fromkeys(k[idx] for k in factor.entries))
                inferred_doms[v] = tuple(vals)
        dd = cls(scope, inferred_doms, semiring)
        if factor.is_zero:
            dd.root_id = dd.zero_id
            return dd
        if not scope:
            dd.root_id = dd.terminal(factor.entries[()])
            return dd

        def _build(level: int, sub_entries: dict[tuple[Any, ...], T]) -> int:
            if not sub_entries:
                return dd.zero_id
            if level == len(scope):
                return dd.terminal(sub_entries[()])
            v = scope[level]
            by_val: dict[Any, dict[tuple[Any, ...], T]] = {}
            for k, w in sub_entries.items():
                head = k[0]
                tail = k[1:]
                grp = by_val.get(head)
                if grp is None:
                    by_val[head] = {tail: w}
                else:
                    grp[tail] = w
            children: list[tuple[Any, int]] = []
            for dval in dd.domains[v]:
                sub = by_val.get(dval)
                cid = dd.zero_id if sub is None else _build(level + 1, sub)
                children.append((dval, cid))
            return dd.make_node(level, children)

        dd.root_id = _build(0, factor.entries)
        return dd

    def to_factor(self) -> Factor[T]:
        """Materialize this `MTBDD` back into an exact sparse `Factor`."""
        entries: dict[tuple[Any, ...], T] = {}
        n_vars = len(self.variables)
        is_zero = self.semiring.is_zero

        def _walk(nid: int, level: int, prefix: tuple[Any, ...]) -> None:
            nd = self._nodes[nid]
            if nd.is_terminal:
                if is_zero(nd.value):
                    return
                if level == n_vars:
                    entries[prefix] = nd.value
                    return
                # Expanded skipped (reduced) variables
                v = self.variables[level]
                for dval in self.domains[v]:
                    _walk(nid, level + 1, prefix + (dval,))
                return
            if nd.level > level:
                v = self.variables[level]
                for dval in self.domains[v]:
                    _walk(nid, level + 1, prefix + (dval,))
                return
            for dval, cid in nd.children:
                if cid != self.zero_id:
                    _walk(cid, level + 1, prefix + (dval,))

        _walk(self.root_id, 0, ())
        return Factor(self.variables, entries)

    def restrict(self, assignment: Mapping[int, Any]) -> "MTBDD[T]":
        """Restrict variables in `assignment` directly on the hash-consed DAG."""
        keep_vars = [v for v in self.variables if v not in assignment]
        out = MTBDD(keep_vars, {v: self.domains[v] for v in keep_vars}, self.semiring)
        new_level_of = {v: i for i, v in enumerate(keep_vars)}
        memo: dict[int, int] = {}

        def _rec(nid: int) -> int:
            cached = memo.get(nid)
            if cached is not None:
                return cached
            nd = self._nodes[nid]
            if nd.is_terminal:
                res = out.terminal(nd.value)
            else:
                v = self.variables[nd.level]
                if v in assignment:
                    target = assignment[v]
                    matched = self.zero_id
                    for dval, cid in nd.children:
                        if dval == target:
                            matched = cid
                            break
                    res = _rec(matched)
                else:
                    ch = [(dval, _rec(cid)) for dval, cid in nd.children]
                    res = out.make_node(new_level_of[v], ch)
            memo[nid] = res
            return res

        out.root_id = _rec(self.root_id)
        return out

    def sum_out(self, var: int) -> "MTBDD[T]":
        """Exact variable elimination (marginalization) directly on the MTBDD DAG."""
        if var not in self.domains:
            return self
        keep_vars = [v for v in self.variables if v != var]
        out = MTBDD(keep_vars, {v: self.domains[v] for v in keep_vars}, self.semiring)
        new_level_of = {v: i for i, v in enumerate(keep_vars)}
        target_level = self.variables.index(var)
        dom_len = len(self.domains[var])
        add = self.semiring.add
        mul = self.semiring.mul
        coerce = self.semiring.coerce

        add_memo: dict[tuple[int, int], int] = {}

        def _add_nodes(a: int, b: int) -> int:
            if a == out.zero_id:
                return b
            if b == out.zero_id:
                return a
            key = (a, b) if a <= b else (b, a)
            cached = add_memo.get(key)
            if cached is not None:
                return cached
            na = out.node(a)
            nb = out.node(b)
            if na.is_terminal and nb.is_terminal:
                res = out.terminal(add(na.value, nb.value))
            elif na.is_terminal or (not nb.is_terminal and nb.level < na.level):
                res = out.make_node(nb.level, [(dv, _add_nodes(a, c)) for dv, c in nb.children])
            elif nb.is_terminal or na.level < nb.level:
                res = out.make_node(na.level, [(dv, _add_nodes(c, b)) for dv, c in na.children])
            else:
                res = out.make_node(
                    na.level,
                    [(dv, _add_nodes(ca, cb)) for (dv, ca), (_, cb) in zip(na.children, nb.children)],
                )
            add_memo[key] = res
            return res

        scale_memo: dict[tuple[int, int], int] = {}

        def _scale_node(nid: int, factor_int: int) -> int:
            if nid == out.zero_id or factor_int == 1:
                return nid
            key = (nid, factor_int)
            cached = scale_memo.get(key)
            if cached is not None:
                return cached
            nd = out.node(nid)
            if nd.is_terminal:
                res = out.terminal(mul(nd.value, coerce(factor_int)))
            else:
                res = out.make_node(nd.level, [(dv, _scale_node(c, factor_int)) for dv, c in nd.children])
            scale_memo[key] = res
            return res

        copy_memo: dict[int, int] = {}

        def _copy(nid: int) -> int:
            cached = copy_memo.get(nid)
            if cached is not None:
                return cached
            nd = self._nodes[nid]
            if nd.is_terminal:
                res = out.terminal(nd.value)
            else:
                v = self.variables[nd.level]
                res = out.make_node(new_level_of[v], [(dv, _copy(c)) for dv, c in nd.children])
            copy_memo[nid] = res
            return res

        elim_memo: dict[int, int] = {}

        def _elim(nid: int) -> int:
            cached = elim_memo.get(nid)
            if cached is not None:
                return cached
            nd = self._nodes[nid]
            if nd.is_terminal:
                res = _scale_node(out.terminal(nd.value), dom_len)
            elif nd.level > target_level:
                res = _scale_node(_copy(nid), dom_len)
            elif nd.level == target_level:
                acc = out.zero_id
                for _, cid in nd.children:
                    acc = _add_nodes(acc, _copy(cid))
                res = acc
            else:
                v = self.variables[nd.level]
                res = out.make_node(new_level_of[v], [(dv, _elim(c)) for dv, c in nd.children])
            elim_memo[nid] = res
            return res

        out.root_id = _elim(self.root_id)
        return out

    def apply(self, other: "MTBDD[T]", op: Callable[[T, T], T]) -> "MTBDD[T]":
        """Exact binary apply (`op` on terminals) of two MTBDDs sharing a compatible variable order."""
        if self.variables != other.variables:
            raise ValueError("MTBDD.apply requires matching variable ordering")
        out = MTBDD(self.variables, self.domains, self.semiring)
        memo: dict[tuple[int, int], int] = {}

        def _rec(a: int, b: int) -> int:
            key = (a, b)
            cached = memo.get(key)
            if cached is not None:
                return cached
            na = self._nodes[a]
            nb = other._nodes[b]
            if na.is_terminal and nb.is_terminal:
                res = out.terminal(op(na.value, nb.value))
            elif na.is_terminal or (not nb.is_terminal and nb.level < na.level):
                res = out.make_node(nb.level, [(dv, _rec(a, c)) for dv, c in nb.children])
            elif nb.is_terminal or na.level < nb.level:
                res = out.make_node(na.level, [(dv, _rec(c, b)) for dv, c in na.children])
            else:
                res = out.make_node(
                    na.level,
                    [(dv, _rec(ca, cb)) for (dv, ca), (_, cb) in zip(na.children, nb.children)],
                )
            memo[key] = res
            return res

        out.root_id = _rec(self.root_id, other.root_id)
        return out
