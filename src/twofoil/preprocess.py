"""Exact pre-contraction preprocessing: constant folding, unit propagation, AC-3,
equivalence merging, and connected-component splitting.

Every transformation preserves:
  - exact path multiplicity and choice weights,
  - exact original prior normalization for `prob()`,
  - exact assignment recovery when `keep_assignments=True`.
"""

from __future__ import annotations

import operator
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any

from twofoil.compiler import dependency_order
from twofoil.ir import Node, TracedProgram
from twofoil.semirings import Poly

_SAFE_PURE_OPS = frozenset({
    "ADD", "SUB", "MUL", "NEG",
    "XOR", "BAND", "BOR", "LSHIFT", "RSHIFT",
    "EQ", "NE", "LT", "LE", "GT", "GE",
    "LNOT", "LAND", "LOR", "WHERE", "TUPLE",
})

_BINARY_EVAL_OPS = {
    "ADD": operator.add,
    "SUB": operator.sub,
    "MUL": operator.mul,
    "FLOORDIV": operator.floordiv,
    "MOD": operator.mod,
    "XOR": operator.xor,
    "BAND": operator.and_,
    "BOR": operator.or_,
    "LSHIFT": operator.lshift,
    "RSHIFT": operator.rshift,
    "EQ": operator.eq,
    "NE": operator.ne,
    "LT": operator.lt,
    "LE": operator.le,
    "GT": operator.gt,
    "GE": operator.ge,
}


def _eval_node_safe(node: Node, vals: list[Any]) -> tuple[bool, Any]:
    op = node.op
    try:
        if op == "CONST":
            return True, node.data
        if op == "NEG":
            return True, -vals[0]
        if op == "LNOT":
            return True, not vals[0]
        if op == "LAND":
            return True, bool(vals[0]) and bool(vals[1])
        if op == "LOR":
            return True, bool(vals[0]) or bool(vals[1])
        if op == "WHERE":
            return True, vals[1] if vals[0] else vals[2]
        if op == "TUPLE":
            return True, tuple(vals)
        if op == "CALL":
            return False, None
        fn = _BINARY_EVAL_OPS.get(op)
        if fn is not None:
            if op in ("FLOORDIV", "MOD") and vals[1] == 0:
                return False, None
            if op in ("LSHIFT", "RSHIFT") and (
                not isinstance(vals[1], int) or vals[1] < 0 or vals[1] > 4096
            ):
                return False, None
            return True, fn(vals[0], vals[1])
    except Exception:
        return False, None
    return False, None


def _is_hashable(v: Any) -> bool:
    try:
        hash(v)
        return True
    except TypeError:
        return False


def _is_pure_cone(nodes: Sequence[Node], root: int) -> tuple[bool, tuple[int, ...]]:
    """Return `(is_pure_no_call, sorted_choice_scope)` for `root`."""
    stack = [root]
    seen: set[int] = set()
    scope: set[int] = set()
    while stack:
        nid = stack.pop()
        if nid in seen:
            continue
        seen.add(nid)
        node = nodes[nid]
        op = node.op
        if op == "CHOOSE":
            scope.add(nid)
        elif op == "DECIDE":
            return False, ()
        elif op == "CONST":
            if isinstance(node.data, Poly):
                return False, ()
        elif op in _SAFE_PURE_OPS or op in ("FLOORDIV", "MOD"):
            stack.extend(node.args)
        else:
            return False, ()
    return True, tuple(sorted(scope))


def _eval_cone_safe(
    cone_nodes: Sequence[Node],
    root: int,
    env: dict[int, Any],
) -> tuple[bool, Any]:
    local = dict(env)
    for node in cone_nodes:
        if node.op == "CHOOSE":
            continue
        if node.nid in local:
            continue
        ok, val = _eval_node_safe(node, [local[a] for a in node.args])
        if not ok:
            return False, None
        local[node.nid] = val
    return True, local[root]


@dataclass(frozen=True)
class PreprocessResult:
    """Result of exact pre-contraction simplification."""

    program: TracedProgram
    is_unsat: bool
    # Exact prior product of all CHOOSE nodes in the original program (None if Poly weights)
    original_prior: int | Fraction | None
    # Exact prior product of all CHOOSE nodes remaining in `program` (None if Poly weights)
    residual_prior: int | Fraction | None
    # Diagnostic counts
    unit_propagations: int = 0
    ac3_pruned_values: int = 0
    equivalences_merged: int = 0
    requires_eliminated: int = 0
    num_components: int = 1
    # Maps for reconstructing assignments if needed
    forced_values: tuple[tuple[int, Any], ...] = ()
    merged_equivalences: tuple[tuple[int, int], ...] = ()

    @property
    def modified(self) -> bool:
        return (
            self.is_unsat
            or self.unit_propagations > 0
            or self.ac3_pruned_values > 0
            or self.equivalences_merged > 0
            or self.requires_eliminated > 0
        )

    def summary(self) -> str:
        if self.is_unsat:
            return "Preprocess: proved UNSAT before contraction"
        parts: list[str] = []
        if self.unit_propagations:
            parts.append(f"{self.unit_propagations} unit(s)")
        if self.ac3_pruned_values:
            parts.append(f"{self.ac3_pruned_values} AC-3 pruned value(s)")
        if self.equivalences_merged:
            parts.append(f"{self.equivalences_merged} equivalence merge(s)")
        if self.requires_eliminated:
            parts.append(f"{self.requires_eliminated} satisfied require(s) dropped")
        if self.num_components > 1:
            parts.append(f"{self.num_components} independent components")
        return "Preprocess: " + (", ".join(parts) if parts else "no reductions")


def compute_program_prior(prog: TracedProgram) -> int | Fraction | None:
    """Compute exact product of all CHOOSE prior weight sums (None if Poly weights exist)."""
    prior: int | Fraction = 1
    for node in prog.nodes:
        if node.op != "CHOOSE":
            continue
        dom, wts = node.data
        if wts is None:
            prior *= len(dom)
        else:
            if any(isinstance(w, Poly) for w in wts):
                return None
            s: int | Fraction = 0
            for w in wts:
                s += Fraction(str(w)) if isinstance(w, float) else w
            prior *= s
    return prior


def find_connected_components(
    prog: TracedProgram,
    *,
    include_output: bool = False,
) -> tuple[tuple[int, ...], ...]:
    """Partition `CHOOSE` variables into connected components via constraint/weight scopes."""
    choices = [n.nid for n in prog.nodes if n.op == "CHOOSE"]
    if not choices:
        return ()
    adj: dict[int, set[int]] = {c: set() for c in choices}

    def _connect_cone(root: int) -> None:
        stack = [root]
        seen: set[int] = set()
        scope: list[int] = []
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            nd = prog.nodes[u]
            if nd.op == "CHOOSE":
                scope.append(u)
            else:
                stack.extend(nd.args)
        for i in range(len(scope)):
            u = scope[i]
            for j in range(i + 1, len(scope)):
                v = scope[j]
                adj[u].add(v)
                adj[v].add(u)

    for r in prog.requires:
        _connect_cone(r)
    for w in prog.weights:
        _connect_cone(w)
    if include_output and prog.output_nid is not None:
        _connect_cone(prog.output_nid)

    visited: set[int] = set()
    comps: list[tuple[int, ...]] = []
    for c in choices:
        if c in visited:
            continue
        comp: list[int] = []
        q = deque([c])
        visited.add(c)
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        comps.append(tuple(sorted(comp)))
    return tuple(comps)


def _group_domain_weights(
    dom: tuple[Any, ...],
    wts: tuple[Any, ...] | None,
) -> list[tuple[Any, Any]] | None:
    """Group `(val, weight)` pairs by `(type(val), val)`, preserving exact multiplicity."""
    if not all(_is_hashable(v) for v in dom):
        return None
    has_poly = wts is not None and any(isinstance(w, Poly) for w in wts)
    if has_poly:
        return None
    grouped: dict[tuple[type, Any], list[Any]] = {}
    for idx, val in enumerate(dom):
        raw_w = 1 if wts is None else wts[idx]
        w_val: int | Fraction = Fraction(str(raw_w)) if isinstance(raw_w, float) else raw_w
        if w_val == 0:
            continue
        key = (type(val), val)
        entry = grouped.get(key)
        if entry is None:
            grouped[key] = [val, w_val]
        else:
            entry[1] = entry[1] + w_val
    return [(it[0], it[1]) for it in grouped.values() if it[1] != 0]


def _rebuild_choice_node(orig: Node, items: list[tuple[Any, Any]]) -> Node:
    dom = tuple(v for v, _ in items)
    wts_list = [w for _, w in items]
    if all(w == 1 and type(w) is int for w in wts_list):
        wts: tuple[Any, ...] | None = None
    else:
        wts = tuple(wts_list)
    return Node(orig.nid, "CHOOSE", (), (dom, wts), orig.name, orig.domain_bits)


def _rewrite_node_refs(
    nodes: list[Node],
    requires: list[int],
    weights: list[int],
    output_nid: int | None,
    output_structure: Any,
    repl: dict[int, int],
) -> tuple[list[Node], list[int], list[int], int | None, Any]:
    """Replace node ID references according to `repl`."""
    if not repl:
        return nodes, requires, weights, output_nid, output_structure

    def _map(nid: int) -> int:
        while nid in repl and repl[nid] != nid:
            nid = repl[nid]
        return nid

    def _map_struct(st: Any) -> Any:
        if st is None:
            return None
        tag, payload = st
        if tag == "EXPR":
            return ("EXPR", _map(payload))
        return (tag, tuple(_map_struct(x) for x in payload))

    new_nodes = [
        Node(
            n.nid,
            n.op,
            tuple(_map(a) for a in n.args),
            n.data,
            n.name,
            n.domain_bits,
        )
        for n in nodes
    ]
    new_reqs = [_map(r) for r in requires]
    new_wts = [_map(w) for w in weights]
    new_out = _map(output_nid) if output_nid is not None else None
    new_struct = _map_struct(output_structure)
    return new_nodes, new_reqs, new_wts, new_out, new_struct


def _fold_constants(
    nodes: list[Node],
    requires: list[int],
) -> tuple[dict[int, Any], bool, list[int], int]:
    """Fold constant expressions; returns `(known, is_unsat, remaining_requires, dropped_count)`."""
    known: dict[int, Any] = {}
    for node in nodes:
        op = node.op
        if op == "CONST":
            known[node.nid] = node.data
        elif op == "LAND":
            a, b = node.args
            if (a in known and not known[a]) or (b in known and not known[b]):
                known[node.nid] = False
            elif a in known and b in known:
                known[node.nid] = bool(known[a]) and bool(known[b])
        elif op == "LOR":
            a, b = node.args
            if (a in known and known[a]) or (b in known and known[b]):
                known[node.nid] = True
            elif a in known and b in known:
                known[node.nid] = bool(known[a]) or bool(known[b])
        elif op == "WHERE":
            c, t, f = node.args
            if c in known:
                chosen = t if known[c] else f
                if chosen in known:
                    known[node.nid] = known[chosen]
        elif op == "EQ" and node.args[0] == node.args[1]:
            known[node.nid] = True
        elif op == "NE" and node.args[0] == node.args[1]:
            known[node.nid] = False
        elif op != "CHOOSE" and op != "DECIDE" and all(a in known for a in node.args):
            ok, val = _eval_node_safe(node, [known[a] for a in node.args])
            if ok:
                known[node.nid] = val

    remaining: list[int] = []
    dropped = 0
    seen_r: set[int] = set()
    for r in requires:
        if r in known:
            if not known[r]:
                return known, True, [], dropped
            dropped += 1
            continue
        if r in seen_r:
            dropped += 1
            continue
        seen_r.add(r)
        remaining.append(r)
    return known, False, remaining, dropped


def preprocess_program(
    prog: TracedProgram,
    *,
    keep_output: bool = True,
    keep_assignments: bool = False,
    run_unary: bool = True,
    run_ac3: bool = True,
    merge_equivalences: bool = True,
    ac3_pair_limit: int = 4096,
) -> PreprocessResult:
    """Run exact pre-contraction simplification (constant folding, unit propagation, AC-3, equivalence merging).

    When `keep_assignments=True`, domain tightening and AC-3 still prune impossible
    values from `CHOOSE` domains, while keeping every `CHOOSE` node intact so
    assignment / marginal / witness extraction remains unchanged.
    """
    orig_prior = compute_program_prior(prog)

    # Programs with DECIDE nodes stay untouched to preserve causal expectimax semantics
    if any(n.op == "DECIDE" for n in prog.nodes):
        comps = find_connected_components(prog, include_output=keep_output)
        return PreprocessResult(
            program=prog,
            is_unsat=False,
            original_prior=orig_prior,
            residual_prior=orig_prior,
            num_components=max(1, len(comps)),
        )

    nodes = list(prog.nodes)
    requires = list(prog.requires)
    weights = list(prog.weights)
    output_nid = prog.output_nid
    output_structure = prog.output_structure

    unit_props = 0
    ac3_pruned = 0
    equiv_merged = 0
    reqs_dropped = 0
    forced_vals: dict[int, Any] = {}
    equiv_map: dict[int, int] = {}

    # Track active grouped domains for eligible CHOOSE nodes: nid -> list[(val, weight)]
    active_doms: dict[int, list[tuple[Any, Any]]] = {}
    constrained_vars: set[int] = set()
    for node in nodes:
        if node.op == "CHOOSE":
            dom, wts = node.data
            grp = _group_domain_weights(dom, wts)
            if grp is not None:
                if not grp:
                    return _unsat_result(prog, orig_prior)
                active_doms[node.nid] = grp

    # Fixed-point loop: constant fold -> equivalence merge -> unary prune -> AC-3 -> unit prop
    for _round in range(16):
        round_changed = False

        # 1. Constant folding + satisfied/unsat require detection
        known, is_unsat, requires, dropped = _fold_constants(nodes, requires)
        reqs_dropped += dropped
        if is_unsat:
            return _unsat_result(
                prog,
                orig_prior,
                unit_props=unit_props,
                ac3_pruned=ac3_pruned,
                equiv_merged=equiv_merged,
                reqs_dropped=reqs_dropped,
            )
        if dropped:
            round_changed = True

        # 2. Equivalence merging for direct `require(x == y)` when not keeping assignments
        if merge_equivalences and not keep_assignments:
            repl: dict[int, int] = {}
            new_reqs: list[int] = []
            for r in requires:
                rnode = nodes[r]
                if rnode.op == "EQ":
                    a, b = rnode.args
                    while a in repl:
                        a = repl[a]
                    while b in repl:
                        b = repl[b]
                    if a == b:
                        reqs_dropped += 1
                        round_changed = True
                        continue
                    if a in active_doms and b in active_doms:
                        # Keep smaller nid as canonical representative
                        if b < a:
                            a, b = b, a
                        da = active_doms[a]
                        db = active_doms[b]
                        # Only merge when types are uniform (avoid Python bool/int 1==True aliasing bugs)
                        types_a = {type(v) for v, _ in da}
                        types_b = {type(v) for v, _ in db}
                        if len(types_a) == 1 and types_a == types_b:
                            map_b = {v: w for v, w in db}
                            merged_items: list[tuple[Any, Any]] = []
                            for v, wa in da:
                                wb = map_b.get(v)
                                if wb is not None:
                                    w_comb = wa * wb
                                    if w_comb != 0:
                                        merged_items.append((v, w_comb))
                            if not merged_items:
                                return _unsat_result(
                                    prog,
                                    orig_prior,
                                    unit_props=unit_props,
                                    ac3_pruned=ac3_pruned,
                                    equiv_merged=equiv_merged + 1,
                                    reqs_dropped=reqs_dropped,
                                )
                            active_doms[a] = merged_items
                            constrained_vars.add(a)
                            del active_doms[b]
                            nodes[a] = _rebuild_choice_node(nodes[a], merged_items)
                            # Turn b into a harmless CONST(0) placeholder; all refs rewritten to a
                            nodes[b] = Node(b, "CONST", (), 0, nodes[b].name)
                            repl[b] = a
                            equiv_map[b] = a
                            equiv_merged += 1
                            reqs_dropped += 1
                            round_changed = True
                            continue
                new_reqs.append(r)
            if repl:
                nodes, requires, weights, output_nid, output_structure = _rewrite_node_refs(
                    nodes, new_reqs, weights, output_nid, output_structure, repl
                )
            else:
                requires = new_reqs

        # 3. Classify unary & binary pure require cones
        unary_reqs: list[tuple[int, int, list[Node]]] = []  # (req_nid, var_nid, cone_nodes)
        binary_reqs: list[tuple[int, int, int, list[Node]]] = []  # (req_nid, u, v, cone_nodes)
        other_reqs: list[int] = []

        for r in requires:
            is_pure, scope = _is_pure_cone(nodes, r)
            if not is_pure:
                other_reqs.append(r)
                continue
            if len(scope) == 0:
                cone = dependency_order(nodes, [r])
                ok, val = _eval_cone_safe(cone, r, {})
                if ok:
                    if not val:
                        return _unsat_result(
                            prog,
                            orig_prior,
                            unit_props=unit_props,
                            ac3_pruned=ac3_pruned,
                            equiv_merged=equiv_merged,
                            reqs_dropped=reqs_dropped,
                        )
                    reqs_dropped += 1
                    round_changed = True
                    continue
                other_reqs.append(r)
            elif len(scope) == 1 and scope[0] in active_doms:
                unary_reqs.append((r, scope[0], dependency_order(nodes, [r])))
            elif len(scope) == 2 and scope[0] in active_doms and scope[1] in active_doms:
                binary_reqs.append((r, scope[0], scope[1], dependency_order(nodes, [r])))
            else:
                other_reqs.append(r)

        # 3a. Exact unary domain tightening
        surviving_unary: list[int] = []
        if not run_unary:
            surviving_unary = [r for r, _, _ in unary_reqs]
        else:
            for r, v, cone in unary_reqs:
                dom_v = active_doms[v]
                kept: list[tuple[Any, Any]] = []
                safe_all = True
                for val, w in dom_v:
                    ok, res = _eval_cone_safe(cone, r, {v: val})
                    if not ok:
                        safe_all = False
                        break
                    if res:
                        kept.append((val, w))
                if not safe_all:
                    surviving_unary.append(r)
                    continue
                pruned = len(dom_v) - len(kept)
                if not kept:
                    return _unsat_result(
                        prog,
                        orig_prior,
                        unit_props=unit_props,
                        ac3_pruned=ac3_pruned + pruned,
                        equiv_merged=equiv_merged,
                        reqs_dropped=reqs_dropped,
                    )
                if pruned > 0:
                    active_doms[v] = kept
                    constrained_vars.add(v)
                    nodes[v] = _rebuild_choice_node(nodes[v], kept)
                    ac3_pruned += pruned
                    round_changed = True
                # Since `v`'s domain now exclusively contains values satisfying `r`, `r` is redundant!
                reqs_dropped += 1
                round_changed = True

        # 3b. Exact AC-3 arc consistency over eligible binary requires
        if run_ac3 and binary_reqs:
            # Map variable -> list of incident binary constraint indices
            incident: dict[int, list[int]] = {}
            eligible_bin: list[tuple[int, int, int, list[Node]]] = []
            for idx, (r, u, v, cone) in enumerate(binary_reqs):
                if len(active_doms[u]) * len(active_doms[v]) <= ac3_pair_limit:
                    b_idx = len(eligible_bin)
                    eligible_bin.append((r, u, v, cone))
                    incident.setdefault(u, []).append(b_idx)
                    incident.setdefault(v, []).append(b_idx)

            if eligible_bin:
                # Queue of directed arcs (constraint_idx, target_var, other_var)
                queue: deque[tuple[int, int, int]] = deque()
                in_queue: set[tuple[int, int, int]] = set()
                for b_idx, (_, u, v, _) in enumerate(eligible_bin):
                    for arc in ((b_idx, u, v), (b_idx, v, u)):
                        queue.append(arc)
                        in_queue.add(arc)

                while queue:
                    arc = queue.popleft()
                    in_queue.discard(arc)
                    b_idx, x_var, y_var = arc
                    r, _, _, cone = eligible_bin[b_idx]
                    dom_x = active_doms[x_var]
                    dom_y = active_doms[y_var]
                    if len(dom_x) * len(dom_y) > ac3_pair_limit:
                        continue
                    kept_x: list[tuple[Any, Any]] = []
                    aborted = False
                    for vx, wx in dom_x:
                        supported = False
                        for vy, _ in dom_y:
                            ok, sat = _eval_cone_safe(cone, r, {x_var: vx, y_var: vy})
                            if not ok:
                                aborted = True
                                break
                            if sat:
                                supported = True
                                break
                        if aborted:
                            break
                        if supported:
                            kept_x.append((vx, wx))
                    if aborted:
                        continue
                    pruned = len(dom_x) - len(kept_x)
                    if pruned > 0:
                        if not kept_x:
                            return _unsat_result(
                                prog,
                                orig_prior,
                                unit_props=unit_props,
                                ac3_pruned=ac3_pruned + pruned,
                                equiv_merged=equiv_merged,
                                reqs_dropped=reqs_dropped,
                            )
                        active_doms[x_var] = kept_x
                        constrained_vars.add(x_var)
                        nodes[x_var] = _rebuild_choice_node(nodes[x_var], kept_x)
                        ac3_pruned += pruned
                        round_changed = True
                        for nb_idx in incident.get(x_var, ()):
                            if nb_idx == b_idx:
                                continue
                            _, nu, nv, _ = eligible_bin[nb_idx]
                            other = nv if nu == x_var else nu
                            nxt_arc = (nb_idx, other, x_var)
                            if nxt_arc not in in_queue:
                                queue.append(nxt_arc)
                                in_queue.add(nxt_arc)

        requires = other_reqs + surviving_unary + [r for r, _, _, _ in binary_reqs]

        # 4. Unit propagation: choices shrunk to 1 surviving value by a constraint -> CONST(val) + weight(w)
        if not keep_assignments:
            unit_vars = [
                v for v, items in active_doms.items()
                if len(items) == 1 and (run_unary or v in constrained_vars)
            ]
            if unit_vars:
                for v in unit_vars:
                    val, w = active_doms.pop(v)[0]
                    orig_node = nodes[v]
                    nodes[v] = Node(v, "CONST", (), val, orig_node.name)
                    forced_vals[v] = val
                    if not (w == 1 and type(w) is int):
                        w_nid = len(nodes)
                        nodes.append(Node(w_nid, "CONST", (), w))
                        weights.append(w_nid)
                    unit_props += 1
                    round_changed = True

        if not round_changed:
            break

    # Final constant-folding sweep on remaining requires
    _, is_unsat, requires, dropped = _fold_constants(nodes, requires)
    reqs_dropped += dropped
    if is_unsat:
        return _unsat_result(
            prog,
            orig_prior,
            unit_props=unit_props,
            ac3_pruned=ac3_pruned,
            equiv_merged=equiv_merged,
            reqs_dropped=reqs_dropped,
        )

    modified = (
        unit_props > 0
        or ac3_pruned > 0
        or equiv_merged > 0
        or reqs_dropped > 0
    )
    if modified:
        new_prog = replace(
            prog,
            nodes=tuple(nodes),
            requires=tuple(requires),
            weights=tuple(weights),
            output_nid=output_nid,
            output_structure=output_structure,
            # Clear graph_constraints if structure was rewritten
            graph_constraints=(),
        )
    else:
        new_prog = prog

    residual_prior = compute_program_prior(new_prog)
    comps = find_connected_components(new_prog, include_output=keep_output)
    return PreprocessResult(
        program=new_prog,
        is_unsat=False,
        original_prior=orig_prior,
        residual_prior=residual_prior,
        unit_propagations=unit_props,
        ac3_pruned_values=ac3_pruned,
        equivalences_merged=equiv_merged,
        requires_eliminated=reqs_dropped,
        num_components=max(1, len(comps)),
        forced_values=tuple(sorted(forced_vals.items())),
        merged_equivalences=tuple(sorted(equiv_map.items())),
    )


def _unsat_result(
    prog: TracedProgram,
    orig_prior: int | Fraction | None,
    *,
    unit_props: int = 0,
    ac3_pruned: int = 0,
    equiv_merged: int = 0,
    reqs_dropped: int = 0,
) -> PreprocessResult:
    false_nid = len(prog.nodes)
    unsat_prog = replace(
        prog,
        nodes=prog.nodes + (Node(false_nid, "CONST", (), False),),
        requires=(false_nid,),
        graph_constraints=(),
    )
    return PreprocessResult(
        program=unsat_prog,
        is_unsat=True,
        original_prior=orig_prior,
        residual_prior=orig_prior,
        unit_propagations=unit_props,
        ac3_pruned_values=ac3_pruned,
        equivalences_merged=equiv_merged,
        requires_eliminated=reqs_dropped,
        num_components=1,
    )
