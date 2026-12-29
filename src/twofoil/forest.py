"""Exact treewidth-1 sum-product belief propagation for forests.

Handles acyclic unary/pairwise factor graphs (with optional choice weights and
explicit 0/1/2-variable `weight()` expressions) across `count()`, `prob()`,
`dist()`, `marginals()`, and `sample()` in O(n * d^2) time.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from twofoil.compiler import dependency_order
from twofoil.engine import (
    TOTAL_INT_OPS,
    _eval_op,
    _StatsTracker,
    eval_concrete,
)
from twofoil.ir import Node, TracedProgram
from twofoil.semirings import (
    FractionSemiring,
    ModPSemiring,
    Poly,
    ProbabilitySemiring,
)

# Operations that are total on any Python values without raising TypeError.
_UNIVERSAL_TOTAL_OPS = frozenset({"EQ", "NE", "LAND", "LOR", "LNOT", "WHERE", "TUPLE"})
_NUMERIC_ARITH_OPS = frozenset({"ADD", "SUB", "MUL", "NEG", "LT", "LE", "GT", "GE"})
_BITWISE_INT_OPS = frozenset({"BAND", "BOR", "XOR"})


@dataclass
class ForestPlan:
    # Children precede parents. A root with no neighbors has parent=None.
    order: list[tuple[int, int | None]]
    req_factors: dict[tuple[int, ...], list[Node]]
    wt_factors: dict[tuple[int, ...], tuple[list[Node], list[int]]]
    requires: set[int]
    has_weights: bool
    has_rational: bool
    output_scope: tuple[int, ...] | None = None
    output_nodes: list[Node] | None = None
    output_nid: int | None = None
    # True when output_scope has 2 variables that share a tree edge.
    output_is_edge: bool = False


def _is_hashable(value: Any) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return True


def _is_numeric_scalar(value: Any) -> bool:
    return type(value) in (int, bool, Fraction, float)


def _analyze_cone(
    prog: TracedProgram,
    root: int,
    int_choices: set[int],
    numeric_choices: set[int],
    *,
    allow_output_ops: bool = False,
) -> tuple[tuple[int, ...], set[int], bool] | None:
    """Inspect ancestor cone of `root`; return `(sorted_scope, seen_nids, has_rational)` or None."""
    pending = [root]
    seen: set[int] = set()
    scope: set[int] = set()
    has_rational = False
    used_arith = False
    used_bitwise = False
    const_non_int = False
    const_non_numeric = False

    while pending:
        nid = pending.pop()
        if nid in seen:
            continue
        seen.add(nid)
        node = prog.nodes[nid]
        op = node.op
        if op == "CHOOSE":
            scope.add(nid)
            if len(scope) > 2:
                return None
        elif op == "CONST":
            val = node.data
            if isinstance(val, Poly):
                return None
            if type(val) in (Fraction, float):
                has_rational = True
                const_non_int = True
            elif type(val) not in (int, bool):
                const_non_int = True
                const_non_numeric = True
        elif op in _UNIVERSAL_TOTAL_OPS:
            if op == "TUPLE" and not allow_output_ops:
                return None
            pending.extend(node.args)
        elif op in _NUMERIC_ARITH_OPS:
            used_arith = True
            pending.extend(node.args)
        elif op in _BITWISE_INT_OPS:
            used_bitwise = True
            pending.extend(node.args)
        else:
            return None

    if used_bitwise:
        if const_non_int or any(v not in int_choices for v in scope):
            return None
    if used_arith:
        if const_non_numeric or any(v not in numeric_choices for v in scope):
            return None
    return tuple(sorted(scope)), seen, has_rational


def plan_forest(prog: TracedProgram, *, for_dist: bool = False) -> ForestPlan | None:
    """Return a treewidth-1 `ForestPlan` if all requires/weights form a pairwise forest."""
    if not prog.requires and not prog.weights:
        return None

    neighbors: dict[int, set[int]] = {}
    int_choices: set[int] = set()
    numeric_choices: set[int] = set()
    has_rational = False

    for node in prog.nodes:
        if node.op in ("DECIDE", "SCAN", "INPUT"):
            return None
        if node.op == "CHOOSE":
            domain, weights = node.data
            if not all(_is_hashable(v) for v in domain):
                return None
            if weights is not None:
                for w in weights:
                    if isinstance(w, Poly):
                        return None
                    if type(w) in (Fraction, float):
                        has_rational = True
                    elif type(w) is not int:
                        return None
            if all(type(v) in (int, bool) for v in domain):
                int_choices.add(node.nid)
                numeric_choices.add(node.nid)
            elif all(_is_numeric_scalar(v) for v in domain):
                numeric_choices.add(node.nid)
            neighbors[node.nid] = set()

    if not neighbors:
        return None

    req_groups: dict[tuple[int, ...], set[int]] = {}
    for root in prog.requires:
        parsed = _analyze_cone(prog, root, int_choices, numeric_choices)
        if parsed is None:
            return None
        key, seen, rat = parsed
        has_rational = has_rational or rat
        req_groups.setdefault(key, set()).update(seen)
        if len(key) == 2:
            a, b = key
            neighbors[a].add(b)
            neighbors[b].add(a)

    wt_groups: dict[tuple[int, ...], set[int]] = {}
    wt_roots: dict[tuple[int, ...], list[int]] = {}
    for root in prog.weights:
        parsed = _analyze_cone(prog, root, int_choices, numeric_choices)
        if parsed is None:
            return None
        key, seen, rat = parsed
        has_rational = has_rational or rat
        wt_groups.setdefault(key, set()).update(seen)
        wt_roots.setdefault(key, []).append(root)
        if len(key) == 2:
            a, b = key
            neighbors[a].add(b)
            neighbors[b].add(a)

    if not any(neighbors.values()):
        return None

    # Save edge set before leaf peeling mutates `neighbors`.
    edge_set: set[tuple[int, int]] = set()
    for a, adj in neighbors.items():
        for b in adj:
            if a < b:
                edge_set.add((a, b))

    leaves = [v for v, adjacent in neighbors.items() if len(adjacent) <= 1]
    order: list[tuple[int, int | None]] = []
    for v in leaves:
        parent = next(iter(neighbors[v]), None)
        order.append((v, parent))
        if parent is not None:
            neighbors[parent].remove(v)
            if len(neighbors[parent]) == 1:
                leaves.append(parent)
    if len(order) != len(neighbors):
        return None  # A cycle needs a wider separator.

    req_factors = {
        key: [prog.nodes[i] for i in sorted(ids)]
        for key, ids in req_groups.items()
    }
    wt_factors = {
        key: ([prog.nodes[i] for i in sorted(wt_groups[key])], roots)
        for key, roots in wt_roots.items()
    }

    output_scope: tuple[int, ...] | None = None
    output_nodes: list[Node] | None = None
    output_is_edge = False
    if for_dist:
        if prog.output_nid is None:
            return None
        parsed_out = _analyze_cone(
            prog, prog.output_nid, int_choices, numeric_choices, allow_output_ops=True
        )
        if parsed_out is None:
            return None
        out_scope, out_seen, _ = parsed_out
        if len(out_scope) == 2:
            if out_scope in edge_set:
                output_is_edge = True
            else:
                # Non-adjacent pair: only eligible if they are in different components
                # and their domain product is modest.
                comp = _component_ids(order)
                if comp[out_scope[0]] == comp[out_scope[1]]:
                    return None
                d0 = len(prog.nodes[out_scope[0]].data[0])
                d1 = len(prog.nodes[out_scope[1]].data[0])
                if d0 * d1 > 100_000:
                    return None
        output_scope = out_scope
        output_nodes = [prog.nodes[i] for i in sorted(out_seen)]

    return ForestPlan(
        order=order,
        req_factors=req_factors,
        wt_factors=wt_factors,
        requires=set(prog.requires),
        has_weights=bool(prog.weights),
        has_rational=has_rational,
        output_scope=output_scope,
        output_nodes=output_nodes,
        output_nid=prog.output_nid if for_dist else None,
        output_is_edge=output_is_edge,
    )


def _component_ids(order: list[tuple[int, int | None]]) -> dict[int, int]:
    comp: dict[int, int] = {}
    for v, parent in reversed(order):
        comp[v] = v if parent is None else comp[parent]
    return comp


def _coerce_mass(value: Any, *, mod: int | None, use_int: bool, require_nonnegative: bool) -> Any:
    if mod is not None:
        return ModPSemiring(mod).coerce(value)
    if require_nonnegative:
        if use_int and type(value) is int:
            if value < 0:
                raise ValueError("Probability weights must be nonnegative")
            return value
        return ProbabilitySemiring().coerce(value)
    if use_int and type(value) is int:
        return value
    return FractionSemiring().coerce(value)


def _eval_scope_valid(nodes: list[Node], requires: set[int], env: dict[int, Any]) -> bool:
    for node in nodes:
        if node.op != "CHOOSE":
            env[node.nid] = _eval_op(node, [env[i] for i in node.args])
        if node.nid in requires and not env[node.nid]:
            return False
    return True


def _eval_scope_weight(
    wt_entry: tuple[list[Node], list[int]] | None,
    env: dict[int, Any],
    *,
    mod: int | None,
    use_int: bool,
    require_nonnegative: bool,
) -> Any:
    one: Any = 1 % mod if mod is not None else (1 if use_int else Fraction(1))
    if wt_entry is None:
        return one
    nodes, roots = wt_entry
    for node in nodes:
        if node.op != "CHOOSE" and node.nid not in env:
            env[node.nid] = _eval_op(node, [env[i] for i in node.args])
    acc = one
    for r in roots:
        w = _coerce_mass(env[r], mod=mod, use_int=use_int, require_nonnegative=require_nonnegative)
        if w == 0:
            return 0 if (mod is not None or use_int) else Fraction(0)
        acc = (acc * w) % mod if mod is not None else acc * w
    return acc


def _run_upward(
    prog: TracedProgram,
    plan: ForestPlan,
    *,
    mod: int | None = None,
    require_nonnegative: bool = False,
    keep_messages: bool = False,
    _stats: _StatsTracker | None = None,
) -> tuple[
    Any,
    dict[int, dict[Any, Any]],
    dict[int, dict[Any, Any]],
    dict[int, dict[Any, Any]],
    dict[tuple[int, int], dict[tuple[Any, Any], Any]],
    dict[int, Any],
]:
    """Run upward sum-product contraction on the forest.

    Returns:
      - `global_const`: scalar multiplier from 0-arity requires/weights (0 if impossible)
      - `phi`: unary potential `phi[v][x]` for every node `v`
      - `b_up`: upward belief `b_up[v][x] = phi[v][x] * prod_{c in ch(v)} m_{c->v}(x)`
      - `msg_up`: upward message `msg_up[v][y] = m_{v->parent(v)}(y)` (if `keep_messages`)
      - `psi`: cached pairwise potential `psi[(v, parent)][(x, y)]` (if `keep_messages`)
      - `comp_z`: partition function `Z_r` for each root `r`
    """
    use_int = not plan.has_rational and mod is None
    zero: Any = 0 if (mod is not None or use_int) else Fraction(0)
    one: Any = 1 % mod if mod is not None else (1 if use_int else Fraction(1))

    # 1. Evaluate 0-arity requires and weights first.
    env0: dict[int, Any] = {}
    if not _eval_scope_valid(plan.req_factors.get((), []), plan.requires, env0):
        return zero, {}, {}, {}, {}, {}
    global_const = _eval_scope_weight(
        plan.wt_factors.get(()),
        env0,
        mod=mod,
        use_int=use_int,
        require_nonnegative=require_nonnegative,
    )
    if global_const == 0:
        return zero, {}, {}, {}, {}, {}

    # 2. Build unary potentials phi[v][x].
    phi: dict[int, dict[Any, Any]] = {}
    b_up: dict[int, dict[Any, Any]] = {}
    for v, _ in plan.order:
        domain, weights = prog.nodes[v].data
        u_req = plan.req_factors.get((v,), [])
        u_wt = plan.wt_factors.get((v,))
        row: dict[Any, Any] = {}
        expanded = 0
        merged = 0
        for i, x in enumerate(domain):
            w_prior = (
                one
                if weights is None
                else _coerce_mass(weights[i], mod=mod, use_int=use_int, require_nonnegative=require_nonnegative)
            )
            if w_prior == 0:
                continue
            env = {v: x}
            if u_req and not _eval_scope_valid(u_req, plan.requires, env):
                continue
            if u_wt is not None:
                w_extra = _eval_scope_weight(
                    u_wt, env, mod=mod, use_int=use_int, require_nonnegative=require_nonnegative
                )
                if w_extra == 0:
                    continue
                w = (w_prior * w_extra) % mod if mod is not None else w_prior * w_extra
            else:
                w = w_prior
            if w == 0:
                continue
            if _stats is not None:
                expanded += 1
                if x in row:
                    merged += 1
            prev = row.get(x)
            if prev is None:
                row[x] = w
            else:
                row[x] = (prev + w) % mod if mod is not None else prev + w
        # Drop exact zeros caused by signed/modular cancellation.
        if mod is not None or not require_nonnegative:
            row = {x: w for x, w in row.items() if w != 0}
        if _stats is not None:
            _stats.record_step(expanded, merged, len(row))
        phi[v] = row
        b_up[v] = dict(row)

    # 3. Upward leaf-to-root message passing.
    msg_up: dict[int, dict[Any, Any]] = {}
    psi_cache: dict[tuple[int, int], dict[tuple[Any, Any], Any]] = {}
    comp_z: dict[int, Any] = {}

    for v, parent in plan.order:
        row = b_up[v]
        if parent is None:
            if _stats is not None:
                _stats.record_step(len(row), max(0, len(row) - 1), 1 if row else 0)
            z_r = zero
            for w in row.values():
                z_r = (z_r + w) % mod if mod is not None else z_r + w
            comp_z[v] = z_r
            continue

        edge_key = (v, parent) if v < parent else (parent, v)
        p_req = plan.req_factors.get(edge_key, [])
        p_wt = plan.wt_factors.get(edge_key)
        p_row = b_up[parent]
        m_v_to_p: dict[Any, Any] = {}
        edge_psi: dict[tuple[Any, Any], Any] = {}
        expanded = 0
        merged = 0
        for y, prior in list(p_row.items()):
            if prior == 0:
                continue
            valid_count = 0
            message = zero
            for x, w in row.items():
                if w == 0:
                    continue
                env = {v: x, parent: y}
                if p_req and not _eval_scope_valid(p_req, plan.requires, env):
                    continue
                if p_wt is not None:
                    pw = _eval_scope_weight(
                        p_wt, env, mod=mod, use_int=use_int, require_nonnegative=require_nonnegative
                    )
                    if pw == 0:
                        continue
                    term = (w * pw) % mod if mod is not None else w * pw
                else:
                    pw = one
                    term = w
                if keep_messages:
                    edge_psi[(x, y)] = pw
                message = (message + term) % mod if mod is not None else message + term
                valid_count += 1
            if _stats is not None and valid_count:
                expanded += valid_count
                merged += valid_count - 1
            if keep_messages and message != 0:
                m_v_to_p[y] = message
            mass = (prior * message) % mod if mod is not None else prior * message
            p_row[y] = mass
        if _stats is not None:
            _stats.record_step(expanded, merged, len(p_row))
        if keep_messages:
            msg_up[v] = m_v_to_p
            psi_cache[(v, parent)] = edge_psi

    return global_const, phi, b_up, msg_up, psi_cache, comp_z


def _run_downward(
    plan: ForestPlan,
    phi: dict[int, dict[Any, Any]],
    b_up: dict[int, dict[Any, Any]],
    msg_up: dict[int, dict[Any, Any]],
    psi_cache: dict[tuple[int, int], dict[tuple[Any, Any], Any]],
    *,
    use_int: bool,
) -> tuple[dict[int, dict[Any, Any]], dict[tuple[int, int], dict[Any, Any]]]:
    """Division-free prefix-suffix downward belief propagation.

    Returns:
      - `beliefs`: unnormalized marginal belief `beliefs[v][x]` (within `v`'s component)
      - `cavities`: `cavities[(child, parent)][y]` = cavity belief of `parent` excluding `child`
    """
    zero: Any = 0 if use_int else Fraction(0)
    children_of: dict[int, list[int]] = {v: [] for v, _ in plan.order}
    for v, parent in plan.order:
        if parent is not None:
            children_of[parent].append(v)

    msg_down: dict[int, dict[Any, Any]] = {}
    beliefs: dict[int, dict[Any, Any]] = {}
    cavities: dict[tuple[int, int], dict[Any, Any]] = {}

    for p, parent in reversed(plan.order):
        # Compute full marginal belief at `p`.
        if parent is None:
            beliefs[p] = {x: w for x, w in b_up[p].items() if w != 0}
            base_p = phi[p]
        else:
            m_in = msg_down.get(p, {})
            beliefs[p] = {
                x: w * m_in[x]
                for x, w in b_up[p].items()
                if w != 0 and x in m_in and m_in[x] != 0
            }
            base_p = {
                x: w * m_in[x]
                for x, w in phi[p].items()
                if w != 0 and x in m_in and m_in[x] != 0
            }

        kids = children_of[p]
        if not kids:
            continue

        # Division-free prefix/suffix products over child upward messages.
        k = len(kids)
        prefix: list[dict[Any, Any]] = [base_p]
        for i in range(k - 1):
            c = kids[i]
            mc = msg_up[c]
            prev = prefix[-1]
            prefix.append({y: w * mc[y] for y, w in prev.items() if y in mc and mc[y] != 0})

        suffix: list[dict[Any, Any]] = [{} for _ in range(k)]
        # suffix[i] = prod_{j > i} msg_up[kids[j]] (evaluated only on keys present in base_p)
        active_keys = list(base_p.keys())
        one: Any = 1 if use_int else Fraction(1)
        cur_suf: dict[Any, Any] = {y: one for y in active_keys}
        suffix[k - 1] = cur_suf
        for i in range(k - 2, -1, -1):
            mc = msg_up[kids[i + 1]]
            cur_suf = {y: w * mc[y] for y, w in cur_suf.items() if y in mc and mc[y] != 0}
            suffix[i] = cur_suf

        for i, c in enumerate(kids):
            pref = prefix[i]
            suf = suffix[i]
            cav = {y: w * suf[y] for y, w in pref.items() if y in suf and suf[y] != 0}
            cavities[(c, p)] = cav
            edge_psi = psi_cache[(c, p)]
            m_p_to_c: dict[Any, Any] = {}
            for (x, y), pw in edge_psi.items():
                cy = cav.get(y)
                if cy:
                    term = pw * cy
                    prev = m_p_to_c.get(x)
                    m_p_to_c[x] = term if prev is None else prev + term
            msg_down[c] = {x: w for x, w in m_p_to_c.items() if w != 0}

    return beliefs, cavities


def contract_forest(
    prog: TracedProgram,
    plan: ForestPlan,
    mod: int | None,
    *,
    _stats: _StatsTracker | None = None,
) -> int | Fraction:
    """Sum all valid path weights across the forest (exact int, Fraction, or mod `mod`)."""
    global_const, _, _, _, _, comp_z = _run_upward(
        prog, plan, mod=mod, require_nonnegative=False, keep_messages=False, _stats=_stats
    )
    if global_const == 0:
        return 0
    total = global_const
    for z_r in comp_z.values():
        if z_r == 0:
            return 0
        total = (total * z_r) % mod if mod is not None else total * z_r
    if isinstance(total, Fraction) and total.denominator == 1:
        return total.numerator
    return total


def prob_forest(
    prog: TracedProgram,
    plan: ForestPlan,
    *,
    _stats: _StatsTracker | None = None,
) -> Fraction:
    """Exact constraint-satisfaction probability for a treewidth-1 forest."""
    global_const, _, _, _, _, comp_z = _run_upward(
        prog, plan, mod=None, require_nonnegative=True, keep_messages=False, _stats=_stats
    )
    if global_const == 0:
        return Fraction(0)
    total = global_const
    for z_r in comp_z.values():
        if z_r == 0:
            return Fraction(0)
        total = total * z_r

    semiring = ProbabilitySemiring()
    prior: Any = 1 if not plan.has_rational else Fraction(1)
    for v, _ in plan.order:
        dom, wts = prog.nodes[v].data
        if wts is None:
            prior = prior * len(dom)
        else:
            if not plan.has_rational:
                prior = prior * sum(wts)
            else:
                prior = prior * sum((semiring.coerce(w) for w in wts), Fraction(0))
    if prior == 0:
        return Fraction(0)
    return Fraction(total, prior) if type(total) is int and type(prior) is int else Fraction(total) / Fraction(prior)


def marginals_forest(
    prog: TracedProgram,
    plan: ForestPlan,
    *,
    _stats: _StatsTracker | None = None,
) -> dict[int, dict[Any, Fraction]]:
    """Exact posterior marginals for every choice in a treewidth-1 forest."""
    use_int = not plan.has_rational
    global_const, phi, b_up, msg_up, psi_cache, comp_z = _run_upward(
        prog, plan, mod=None, require_nonnegative=True, keep_messages=True, _stats=_stats
    )
    if global_const == 0 or any(z == 0 for z in comp_z.values()):
        return {}

    beliefs, _ = _run_downward(plan, phi, b_up, msg_up, psi_cache, use_int=use_int)
    comp = _component_ids(plan.order)
    result: dict[int, dict[Any, Fraction]] = {}
    for v, _ in plan.order:
        z_r = comp_z[comp[v]]
        b_v = beliefs[v]
        if use_int:
            result[v] = {x: Fraction(w, z_r) for x, w in b_v.items() if w != 0}
        else:
            result[v] = {x: Fraction(w) / Fraction(z_r) for x, w in b_v.items() if w != 0}
    return result


def dist_forest(
    prog: TracedProgram,
    plan: ForestPlan,
    *,
    _stats: _StatsTracker | None = None,
) -> dict[Any, Fraction]:
    """Exact posterior distribution over a 0-, 1-, or 2-variable output on a forest."""
    assert plan.output_scope is not None and plan.output_nodes is not None and plan.output_nid is not None
    use_int = not plan.has_rational
    scope = plan.output_scope
    need_downward = len(scope) > 0
    global_const, phi, b_up, msg_up, psi_cache, comp_z = _run_upward(
        prog, plan, mod=None, require_nonnegative=True, keep_messages=need_downward, _stats=_stats
    )
    if global_const == 0 or any(z == 0 for z in comp_z.values()):
        return {}

    out_nodes = plan.output_nodes
    out_nid = plan.output_nid

    def _eval_out(env: dict[int, Any]) -> Any:
        for node in out_nodes:
            if node.op != "CHOOSE":
                env[node.nid] = _eval_op(node, [env[i] for i in node.args])
        return env[out_nid]

    if len(scope) == 0:
        return {_eval_out({}): Fraction(1)}

    beliefs, cavities = _run_downward(plan, phi, b_up, msg_up, psi_cache, use_int=use_int)
    comp = _component_ids(plan.order)
    zero: Any = 0 if use_int else Fraction(0)

    if len(scope) == 1:
        u = scope[0]
        z_u = comp_z[comp[u]]
        raw: dict[Any, Any] = {}
        for x, w in beliefs[u].items():
            if w == 0:
                continue
            val = _eval_out({u: x})
            raw[val] = raw.get(val, zero) + w
        if use_int:
            return {val: Fraction(w, z_u) for val, w in raw.items() if w != 0}
        return {val: Fraction(w) / Fraction(z_u) for val, w in raw.items() if w != 0}

    u, v = scope
    raw = {}
    if plan.output_is_edge:
        if (u, v) in psi_cache:
            child, parent = u, v
        else:
            child, parent = v, u
        z_comp = comp_z[comp[child]]
        b_c = b_up[child]
        cav_p = cavities[(child, parent)]
        edge_psi = psi_cache[(child, parent)]
        for (xc, yp), pw in edge_psi.items():
            wc = b_c.get(xc)
            wp = cav_p.get(yp)
            if wc and wp:
                mass = wc * pw * wp
                if mass != 0:
                    val = _eval_out({child: xc, parent: yp})
                    raw[val] = raw.get(val, zero) + mass
        if use_int:
            return {val: Fraction(w, z_comp) for val, w in raw.items() if w != 0}
        return {val: Fraction(w) / Fraction(z_comp) for val, w in raw.items() if w != 0}

    # Independent pair in separate tree components.
    z_prod = comp_z[comp[u]] * comp_z[comp[v]]
    for xu, wu in beliefs[u].items():
        if wu == 0:
            continue
        for xv, wv in beliefs[v].items():
            if wv == 0:
                continue
            val = _eval_out({u: xu, v: xv})
            raw[val] = raw.get(val, zero) + wu * wv
    if use_int:
        return {val: Fraction(w, z_prod) for val, w in raw.items() if w != 0}
    return {val: Fraction(w) / Fraction(z_prod) for val, w in raw.items() if w != 0}


def _draw_exact(
    items: list[tuple[Any, Any]],
    rng: random.Random,
    *,
    use_int: bool,
) -> Any:
    if len(items) == 1:
        return items[0][0]
    if use_int:
        total = sum(w for _, w in items)
        draw = rng.randrange(total)
        for val, w in items:
            if draw < w:
                return val
            draw -= w
        return items[-1][0]
    scale = math.lcm(*(w.denominator for _, w in items))
    tickets = [w.numerator * (scale // w.denominator) for _, w in items]
    draw = rng.randrange(sum(tickets))
    for (val, _), size in zip(items, tickets):
        if draw < size:
            return val
        draw -= size
    return items[-1][0]


def sample_forest(
    prog: TracedProgram,
    plan: ForestPlan,
    *,
    n: int = 1,
    seed: int | None = None,
    _stats: _StatsTracker | None = None,
) -> list[Any]:
    """Exact independent ancestral samples from a treewidth-1 forest."""
    use_int = not plan.has_rational
    global_const, _, b_up, _, psi_cache, comp_z = _run_upward(
        prog, plan, mod=None, require_nonnegative=True, keep_messages=True, _stats=_stats
    )
    if global_const == 0 or any(z == 0 for z in comp_z.values()):
        raise ValueError("Cannot sample from a program with zero valid paths.")

    # Pre-group valid child candidates by parent value for O(1) lookup during sampling.
    root_tables: dict[int, list[tuple[Any, Any]]] = {}
    cond_tables: dict[int, dict[Any, list[tuple[Any, Any]]]] = {}
    for v, parent in plan.order:
        b_v = b_up[v]
        if parent is None:
            root_tables[v] = [(x, w) for x, w in b_v.items() if w != 0]
        else:
            by_y: dict[Any, list[tuple[Any, Any]]] = {}
            for (x, y), pw in psi_cache[(v, parent)].items():
                wx = b_v.get(x)
                if wx:
                    w = wx * pw
                    if w != 0:
                        by_y.setdefault(y, []).append((x, w))
            cond_tables[v] = by_y

    output_nodes = dependency_order(prog.nodes, [] if prog.output_nid is None else [prog.output_nid])
    top_down = list(reversed(plan.order))
    rng = random.Random(seed)
    samples: list[Any] = []
    for _ in range(n):
        assignment: dict[int, Any] = {}
        for v, parent in top_down:
            if parent is None:
                assignment[v] = _draw_exact(root_tables[v], rng, use_int=use_int)
            else:
                assignment[v] = _draw_exact(cond_tables[v][assignment[parent]], rng, use_int=use_int)
        samples.append(eval_concrete(output_nodes, prog.output_nid, prog.output_structure, assignment))
    return samples
