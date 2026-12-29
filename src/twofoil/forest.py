"""Exact sum-product contraction for counts with unary and pairwise constraints."""

from __future__ import annotations

from dataclasses import dataclass

from twofoil.engine import TOTAL_INT_OPS, _eval_op
from twofoil.ir import Node, TracedProgram


@dataclass
class ForestPlan:
    # Children precede parents. A root with no neighbors is still a choice.
    order: list[tuple[int, int | None]]
    factors: dict[tuple[int, ...], list[Node]]
    requires: set[int]


def plan_forest(prog: TracedProgram) -> ForestPlan | None:
    if prog.weights or not prog.requires:
        return None
    neighbors: dict[int, set[int]] = {}
    for node in prog.nodes:
        if node.op == "DECIDE":
            return None
        if node.op == "CHOOSE":
            domain, weights = node.data
            if any(type(v) not in (int, bool) for v in domain):
                return None
            if weights and any(type(w) is not int for w in weights):
                return None
            neighbors[node.nid] = set()

    groups: dict[tuple[int, ...], set[int]] = {}
    for root in prog.requires:
        pending = [root]
        seen: set[int] = set()
        scope: set[int] = set()
        while pending:
            nid = pending.pop()
            if nid in seen:
                continue
            seen.add(nid)
            node = prog.nodes[nid]
            if node.op == "CHOOSE":
                scope.add(nid)
                if len(scope) > 2:
                    return None
            elif node.op == "CONST":
                if type(node.data) not in (int, bool):
                    return None
            elif node.op in TOTAL_INT_OPS:
                pending.extend(node.args)
            else:
                return None
        key = tuple(sorted(scope))
        groups.setdefault(key, set()).update(seen)
        if len(key) == 2:
            a, b = key
            neighbors[a].add(b)
            neighbors[b].add(a)

    if not any(neighbors.values()):
        return None
    leaves = [v for v, adjacent in neighbors.items() if len(adjacent) <= 1]
    order = []
    for v in leaves:
        parent = next(iter(neighbors[v]), None)
        order.append((v, parent))
        if parent is not None:
            neighbors[parent].remove(v)
            if len(neighbors[parent]) == 1:
                leaves.append(parent)
    if len(order) != len(neighbors):
        return None  # A cycle needs a wider separator.
    factors = {key: [prog.nodes[i] for i in sorted(ids)] for key, ids in groups.items()}
    return ForestPlan(order, factors, set(prog.requires))


def contract_forest(prog: TracedProgram, plan: ForestPlan, mod: int | None) -> int:
    """Sum each subtree once for each possible value of its parent."""
    def valid(nodes, env):
        for node in nodes:
            if node.op != "CHOOSE":
                env[node.nid] = _eval_op(node, [env[i] for i in node.args])
            if node.nid in plan.requires and not env[node.nid]:
                return False
        return True

    if not valid(plan.factors.get((), ()), {}):
        return 0
    masses = {}
    for v, _ in plan.order:
        domain, weights = prog.nodes[v].data
        unary = plan.factors.get((v,), ())
        # Aggregate duplicate outcomes, including choices with no constraints.
        row: dict[int, int] = {}
        for i, x in enumerate(domain):
            w = 1 if weights is None else weights[i]
            if w and valid(unary, {v: x}):
                row[x] = row.get(x, 0) + w
        masses[v] = row

    total = 1
    for v, parent in plan.order:
        row = masses.pop(v)
        if parent is None:
            total *= sum(row.values())
            if mod is not None:
                total %= mod
            continue
        pair = plan.factors[tuple(sorted((v, parent)))]
        for y, prior in masses[parent].items():
            if prior:
                message = sum(w for x, w in row.items() if w and valid(pair, {v: x, parent: y}))
                mass = prior * message
                masses[parent][y] = mass if mod is None else mass % mod
    return total
