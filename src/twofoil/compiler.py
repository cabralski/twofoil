"""ATG-inspired compiler: DCE, abelian coset elimination, geometric sweep, liveness & bypass wires."""

from __future__ import annotations

import heapq
import math
import operator
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from functools import reduce
from itertools import pairwise, zip_longest
from typing import Any

from twofoil.abelian import successive_digits
from twofoil.geometry import (
    Point2D,
    SweepLayout,
    _cut_profile,
    geometric_sweep_order,
    greedy_frontier_order,
    min_fill_order,
)
from twofoil.ir import Node, TracedProgram
from twofoil.semirings import Poly


@dataclass(frozen=True)
class Step:
    """Single compiled frontier-DP step."""

    kind: str  # "CONST", "CHOOSE", "DECIDE", "OP", "REQUIRE", "WEIGHT"
    nid: int
    node: Node
    live_in: tuple[int, ...]
    live_out: tuple[int, ...]
    drop_after: tuple[int, ...]
    # Map from live_in nid -> index in frontier key tuple
    in_index: dict[int, int]
    # Tuple of indices to keep when projecting from (live_in + [nid]) -> live_out
    keep_indices: tuple[int, ...]


@dataclass(frozen=True)
class BypassWire:
    """Variable carried untouched across a multi-step phase (ATG Section 17)."""

    nid: int
    name: str | None
    start_step: int
    end_step: int
    skipped_branches: int


@dataclass(frozen=True)
class CompiledPlan:
    """Compiled frontier-DP schedule and ATG diagnostic metrics."""

    program_name: str
    nodes: tuple[Node, ...]
    steps: tuple[Step, ...]
    output_nid: int | None
    output_structure: Any
    keep_output: bool
    # ATG diagnostics
    peak_live_vars: int
    peak_cut_bits: float
    perimeter_lower_bound: float
    sweep_angle: float
    positions_2d: dict[int, Point2D]
    eliminated_abelian_vars: tuple[int, ...]
    bypass_wires: tuple[BypassWire, ...]
    has_decisions: bool
    max_possible_paths: int
    ntt_fastpath: tuple[str, int, tuple[int, ...]] | None = None
    # If not None: ("ADD" or "XOR", target_nid, choice_nids)
    unconstrained_cut_bits: float = 0.0
    # Prior factors for uniform choices that no longer have a CHOOSE step.
    eliminated_uniform_domain_sizes: tuple[int, ...] = ()

    def peak_bottleneck_vars(self, limit: int | None = None) -> tuple[str, ...]:
        """Return variable labels live at the first peak frontier step."""
        if not self.peak_live_vars or not self.steps:
            return ()
        live: tuple[int, ...] = ()
        for step in self.steps:
            writes = step.kind in ("CHOOSE", "DECIDE", "OP")
            cand = step.live_in + ((step.nid,) if writes and step.nid not in step.in_index else ())
            if len(cand) == self.peak_live_vars:
                live = cand
                break
        if limit is not None:
            live = live[:limit]
        return tuple(
            self.nodes[i].name or f"{self.nodes[i].op.lower()}#{i}"
            for i in live
        )

    def estimate_states_for_memory(self, memory_budget_mb: float) -> int:
        """Estimate maximum frontier states that fit within `memory_budget_mb` MB."""
        bytes_per_state = 512 + 128 * max(1, self.peak_live_vars)
        return max(1, int((memory_budget_mb * 1024.0 * 1024.0) // bytes_per_state))

    def summary(self) -> str:
        lines = [
            f"Twofoil Plan: {self.program_name}",
            f"  steps: {len(self.steps)} (decisions={self.has_decisions})",
            f"  raw paths: ~{self.max_possible_paths:,}" if self.max_possible_paths < 10**18 else f"  raw paths: ~10^{math.log10(max(1, self.max_possible_paths)):.1f}",
            f"  peak live frontier vars: {self.peak_live_vars}",
            f"  peak cut width (est): {self.peak_cut_bits:.2f} bits",
            f"  ATG planar perimeter bound: {self.perimeter_lower_bound:.2f} bits (sweep={math.degrees(self.sweep_angle):.1f} deg)",
            f"  abelian eliminated vars (Lemma A.4): {len(self.eliminated_abelian_vars)}",
            f"  bypass wires (Sec 17): {len(self.bypass_wires)}",
        ]
        if self.ntt_fastpath is not None:
            kind, _, cids = self.ntt_fastpath
            lines.append(f"  NTT/WHT diagonalization fastpath: {kind} over {len(cids)} independent choices")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def dependency_order(nodes: Sequence[Node], roots: Sequence[int]) -> list[Node]:
    """Visit the requested subgraph once, even when decoding uses a later choice."""
    seen = set()
    ordered = []
    for root in roots:
        stack = [root]
        while stack:
            u = stack[-1]
            if u in seen:
                stack.pop()
                continue
            pending = [a for a in nodes[u].args if a not in seen]
            if pending:
                stack.extend(pending)
            else:
                ordered.append(nodes[u])
                seen.add(u)
                stack.pop()
    return ordered


# A packed word is a tuple of affine F2 forms, least significant bit first.
# In each form bit zero is the constant and bit (nid + 1) selects a choice.
_Bits = tuple[int, ...]
_Terms = tuple[dict[int, int], int]
_Equation = tuple[int, dict[int, int], int]  # require nid, coefficients, RHS
_FOLD = {
    "ADD": operator.add, "SUB": operator.sub, "MUL": operator.mul, "NEG": operator.neg,
    "EQ": operator.eq, "NE": operator.ne, "LT": operator.lt, "LE": operator.le,
    "GT": operator.gt, "GE": operator.ge, "LNOT": operator.not_,
    "XOR": operator.xor, "BAND": operator.and_, "BOR": operator.or_,
}


def _bit_terms(mask: int) -> _Terms:
    coeffs = {}
    rest = mask >> 1
    while rest:
        bit = rest & -rest
        coeffs[bit.bit_length() - 1] = 1
        rest -= bit
    return coeffs, mask & 1


def _bit_op(node: Node, bits: dict[int, _Bits], known: dict[int, int]) -> _Bits | None:
    op = node.op
    if op == "AFFINE_MOD" and node.data[0] == 2:
        mask = node.data[2]
        for a in node.args:
            if a not in bits:
                return None
            mask ^= bits[a][0]
        return (mask,)
    if not node.args or node.args[0] not in bits:
        return None
    left = bits[node.args[0]]
    if op == "LNOT" and len(left) == 1:
        return (left[0] ^ 1,)
    if len(node.args) != 2:
        return None
    b = node.args[1]
    if op in ("LSHIFT", "RSHIFT") and b in known:
        shift = known[b]
        if 0 <= shift <= 4096:
            return (0,) * shift + left if op == "LSHIFT" else left[shift:] or (0,)
    if b not in bits:
        return None
    right = bits[b]
    if op in ("EQ", "NE") and len(left) == len(right) == 1:
        return (left[0] ^ right[0] ^ int(op == "EQ"),)
    if op == "XOR":
        return tuple(x ^ y for x, y in zip_longest(left, right, fillvalue=0))
    if op in ("BAND", "BOR"):
        # A mask or disjoint fields (as in bits.to_int) are linear. An
        # arbitrary AND/OR of two unknown bits is not.
        result = []
        for x, y in zip_longest(left, right, fillvalue=0):
            if x == y:
                result.append(x)
            elif min(x, y) <= 1:
                if op == "BOR":
                    result.append(1 if min(x, y) else max(x, y))
                else:
                    result.append(max(x, y) if min(x, y) else 0)
            else:
                return None
        return tuple(result)
    return None


def _analyze(
    nodes: Sequence[Node], requires: list[int],
) -> tuple[dict[int, int], dict[int, _Bits], dict[int, int]]:
    """Propagate integer constants and bit identities without running user code."""
    known: dict[int, int] = {}
    bits: dict[int, _Bits] = {}
    domains: dict[int, int] = {}
    for node in dependency_order(nodes, requires):
        u, op, args = node.nid, node.op, node.args
        if op == "CHOOSE":
            dom, weights = node.data
            if weights and any(isinstance(w, Poly) for w in weights):
                continue  # Polynomial factors cannot be stored in a frontier key.
            # Repeated values, bools and numeric lookalikes must retain
            # their multiplicities and Python types.
            if (len(dom) >= 2 and all(type(x) is int and 0 <= x < len(dom) for x in dom)
                    and len(set(dom)) == len(dom)):
                domains[u] = len(dom)
                if len(dom) == 2:
                    bits[u] = (2 << u,)
            continue
        if op == "CONST" and type(node.data) in (bool, int):
            known[u] = int(node.data)
        elif op in ("LAND", "LOR"):
            stop = int(op == "LOR")
            if any(a in known and bool(known[a]) == stop for a in args):
                known[u] = stop
            elif all(a in known for a in args):
                known[u] = 1 - stop
        elif all(a in known for a in args):
            if op in _FOLD:
                known[u] = int(_FOLD[op](*(known[a] for a in args)))
            elif op == "MOD" and known[args[1]]:
                known[u] = known[args[0]] % known[args[1]]
            elif op == "AFFINE_XOR":
                known[u] = reduce(operator.xor, (known[a] for a in args), node.data)
            elif op in ("AFFINE_MOD", "AFFINE_BIT"):
                q, coeffs, rhs = node.data
                value = (rhs - sum(c * known[a] for a, c in zip(args, coeffs))) % q
                known[u] = value if op == "AFFINE_MOD" else value // (q // 2)
        if u in known:
            value = known[u]
            if 0 <= value and value.bit_length() <= 4096:
                bits[u] = tuple((value >> i) & 1 for i in range(max(1, value.bit_length())))
        elif (forms := _bit_op(node, bits, known)) is not None:
            bits[u] = forms
            if all(mask <= 1 for mask in forms):
                known[u] = sum(mask << i for i, mask in enumerate(forms))
    return known, bits, domains


def _combine(left: _Terms, right: _Terms, factor: int, q: int) -> _Terms:
    coeffs = left[0].copy()
    for v, c in right[0].items():
        value = (coeffs.get(v, 0) + factor * c) % q
        if value:
            coeffs[v] = value
        else:
            coeffs.pop(v, None)
    return coeffs, (left[1] + factor * right[1]) % q


def _modulus(node: Node, known: dict[int, int], domains: dict[int, int]) -> int | None:
    """Return q only for expressions known to be canonical residues."""
    if node.op == "AFFINE_MOD":
        return node.data[0]
    if node.op == "MOD":
        q = known.get(node.args[1], 0)
        if q >= 2:
            return q
    if node.op == "BAND":
        for a in node.args:
            mask = known.get(a, 0)
            if mask > 0 and mask & (mask + 1) == 0:
                return mask + 1
    return domains.get(node.nid)


def _mod_terms(
    nodes: Sequence[Node], roots: tuple[int, ...], q: int, known: dict[int, int],
    bits: dict[int, _Bits], domains: dict[int, int],
) -> _Terms | None:
    """Normalize an equality of two canonical residues, preserving integer carries."""
    terms: dict[int, _Terms] = {}
    for node in dependency_order(nodes, roots):
        u, op, args = node.nid, node.op, node.args
        if u in known:
            terms[u] = {}, known[u] % q
        elif domains.get(u) == q:
            terms[u] = {u: 1}, 0
        elif op in ("MOD", "BAND") and _modulus(node, known, domains) == q:
            a = args[1] if op == "BAND" and args[0] in known else args[0]
            if a in terms:
                terms[u] = terms[a]
        elif op == "AFFINE_MOD" and node.data[0] == q and all(a in terms for a in args):
            acc = ({}, node.data[2])
            for a, c in zip(args, node.data[1]):
                acc = _combine(acc, terms[a], -c, q)
            terms[u] = acc
        elif op in ("ADD", "SUB") and all(a in terms for a in args):
            terms[u] = _combine(terms[args[0]], terms[args[1]], 1 if op == "ADD" else -1, q)
        elif op == "NEG" and args[0] in terms:
            terms[u] = _combine(({}, 0), terms[args[0]], -1, q)
        elif op == "MUL":
            for a, b in (args, args[::-1]):
                if a in known and b in terms:
                    terms[u] = _combine(({}, 0), terms[b], known[a], q)
                    break
        elif u in bits and q & (q - 1) == 0:
            # Each packed bit must itself be integer-affine, e.g. x or 1-x.
            acc = ({}, 0)
            for i, mask in enumerate(bits[u][:q.bit_length() - 1]):
                coeffs, c = _bit_terms(mask)
                if q > 2 and len(coeffs) > 1:
                    break
                if c:
                    coeffs = {v: -1 for v in coeffs}
                acc = _combine(acc, (coeffs, c), 1 << i, q)
            else:
                terms[u] = acc
    a, b = roots
    if a in terms and b in terms:
        return _combine(terms[a], terms[b], -1, q)
    return None


def _word_xor(
    nodes: Sequence[Node], roots: tuple[int, ...], known: dict[int, int], domains: dict[int, int],
) -> _Terms | None:
    """Collect parallel XOR equations on whole, equal-width unsigned words."""
    if not any(nodes[a].op in ("XOR", "AFFINE_XOR") for a in roots):
        return None
    terms: dict[int, tuple[set[int], int]] = {}
    for node in dependency_order(nodes, roots):
        u = node.nid
        if u in known:
            terms[u] = set(), known[u]
        elif u in domains:
            terms[u] = {u}, 0
        elif node.op in ("XOR", "AFFINE_XOR") and all(a in terms for a in node.args):
            variables: set[int] = set()
            value = node.data if node.op == "AFFINE_XOR" else 0
            for a in node.args:
                variables ^= terms[a][0]
                value ^= terms[a][1]
            terms[u] = variables, value
    a, b = roots
    if a not in terms or b not in terms:
        return None
    variables = terms[a][0] ^ terms[b][0]
    rhs = terms[a][1] ^ terms[b][1]
    if not variables:
        return {}, rhs
    q = domains[next(iter(variables))]
    if q & (q - 1) or not 0 <= rhs < q or any(domains[v] != q for v in variables):
        return None
    return {v: 1 for v in sorted(variables)}, rhs


def _equations(
    nodes: Sequence[Node], requires: list[int],
) -> tuple[dict[int, list[_Equation]], list[tuple[int | None, _Equation]], set[int]]:
    known, bits, domains = _analyze(nodes, requires)
    systems: dict[int, list[_Equation]] = {}
    packed: list[tuple[int | None, _Equation]] = []
    satisfied = set()
    for r in requires:
        node = nodes[r]
        # when(g) emits (!g or body). Only promote the body when g is proven.
        if node.op == "LOR" and node.args[0] in known and not known[node.args[0]]:
            node = nodes[node.args[1]]
        u = node.nid
        if u in known:
            if known[u]:
                satisfied.add(r)
            else:
                systems.setdefault(2, []).append((r, {}, 1))
            continue
        if u in bits and len(bits[u]) == 1:
            coeffs, c = _bit_terms(bits[u][0])
            systems.setdefault(2, []).append((r, coeffs, 1 ^ c))
            continue
        if node.op != "EQ":
            continue
        a, b = node.args
        if a in bits and b in bits:
            for x, y in zip_longest(bits[a], bits[b], fillvalue=0):
                coeffs, c = _bit_terms(x ^ y)
                systems.setdefault(2, []).append((r, coeffs, c))
            continue
        word = _word_xor(nodes, node.args, known, domains)
        if word is not None:
            coeffs, c = word
            if coeffs:
                packed.append((None, (r, coeffs, c)))
            else:
                systems.setdefault(2, []).append((r, {}, int(bool(c))))
            continue
        q = _modulus(nodes[a], known, domains) or _modulus(nodes[b], known, domains)
        if not q:
            continue
        # Equality with an out-of-range integer is not a congruence.
        if not all(_modulus(nodes[v], known, domains) == q or 0 <= known.get(v, -1) < q
                   or (v in bits and 1 << len(bits[v]) <= q) for v in (a, b)):
            continue
        parsed = _mod_terms(nodes, node.args, q, known, bits, domains)
        if parsed is None:
            continue
        coeffs, c = parsed
        eq = (r, coeffs, -c % q)
        if not coeffs:
            systems.setdefault(2, []).append((r, {}, int(bool(c))))
        elif all(domains[v] == q for v in coeffs):
            systems.setdefault(q, []).append(eq)
        elif all(domains[v] == 2 for v in coeffs):
            packed.append((q, eq))
    return systems, packed, satisfied


def _decode_bits(nodes: list[Node], eq: _Equation) -> list[int]:
    """Solve one binary pivot per bit of an integer sum modulo 2**k."""
    _, coeffs, rhs = eq
    pivots = {}
    for v, c in sorted(coeffs.items()):
        pivots[c & -c] = v
    for place, v in pivots.items():
        # Modulo twice its place, the pivot coefficient equals place. All
        # higher pivots vanish and lower pivots supply the actual carry.
        mod = 2 * place
        pred = {a: c % mod for a, c in coeffs.items() if a != v and c % mod}
        nodes[v] = Node(v, "AFFINE_BIT", tuple(pred),
                        (mod, tuple(pred.values()), rhs % mod), nodes[v].name)
    return list(pivots.values())


def _apply_abelian_coset_pass(
    prog: TracedProgram,
) -> tuple[list[Node], list[int], tuple[int, ...]]:
    """Eliminate forced choices, then revisit guards and previously opaque terms."""
    nodes = list(prog.nodes)
    requires = list(prog.requires)
    eliminated: list[int] = []
    while requires:
        systems, packed, consumed = _equations(nodes, requires)
        before = len(eliminated)
        for q, equations in systems.items():
            # Prefer a unit pivot, even if the last variable has a nonunit
            # coefficient. Keep weighted choices free when possible.
            divisors: dict[int, int] = {}
            for _, coeffs, _ in equations:
                for v, c in coeffs.items():
                    divisors[v] = math.gcd(divisors.get(v, q), c)
            variables = sorted(divisors, key=lambda v: (
                divisors[v] == 1, nodes[v].data[1] is None, v,
            ))
            matrix = [[coeffs.get(v, 0) for v in variables] for _, coeffs, _ in equations]
            spec = successive_digits(matrix, [b for _, _, b in equations], modulus=q)
            if not spec.code_size:
                false = len(nodes)
                nodes.append(Node(false, "CONST", data=False))
                return nodes, [false], tuple(sorted(eliminated))
            for col, (_, coeffs, rhs) in spec.forced_rules.items():
                v = variables[col]
                args = tuple(variables[j] for j in coeffs)
                nodes[v] = Node(v, "AFFINE_MOD", args, (q, tuple(coeffs.values()), rhs), nodes[v].name)
                eliminated.append(v)
            # Partial digits impose residual restrictions on the free choices.
            # Retain the checks until every free tuple is a valid prefix.
            if all(size in (1, q) for size in spec.digit_sizes):
                consumed.update(r for r, _, _ in equations)
        for modulus, eq in packed:
            # Equations sharing a pivot must be re-normalized after substitution.
            if any(nodes[v].op != "CHOOSE" for v in eq[1]):
                continue
            if modulus is None:
                # The same F2 pivot works independently at every bit position.
                v = max(eq[1])
                args = tuple(a for a in eq[1] if a != v)
                nodes[v] = Node(v, "AFFINE_XOR", args, eq[2], nodes[v].name)
                eliminated.append(v)
                consumed.add(eq[0])
            else:
                decoded = _decode_bits(nodes, eq)
                eliminated.extend(decoded)
                if 1 << len(decoded) == modulus:
                    consumed.add(eq[0])
        requires = [r for r in requires if r not in consumed]
        if len(eliminated) == before:
            break
    return nodes, requires, tuple(sorted(eliminated))


def _detect_ntt_fastpath(
    nodes: Sequence[Node],
    requires: Sequence[int],
    weights: Sequence[int],
    output_nid: int | None,
) -> tuple[str, int, tuple[int, ...]] | None:
    """Detect pure independent additive or XOR folds for direct NTT / WHT diagonalization."""
    if requires or weights or output_nid is None:
        return None
    # Collect associative ADD or XOR tree over distinct CHOOSE nodes with integer domains.
    root_op = nodes[output_nid].op
    if root_op not in ("ADD", "XOR"):
        return None

    choice_ids: list[int] = []
    seen: set[int] = set()
    stack = [output_nid]
    while stack:
        nid = stack.pop()
        node = nodes[nid]
        if node.op == root_op:
            stack.append(node.args[1])
            stack.append(node.args[0])
        elif node.op == "CONST" and node.data == 0:
            continue
        elif node.op == "CHOOSE":
            if nid in seen:
                return None  # shared choice -> not independent
            dom, weights_for_choice = node.data
            if weights_for_choice is not None and not all(isinstance(w, int) and w >= 0 for w in weights_for_choice):
                return None
            if not all(isinstance(v, int) and v >= 0 for v in dom):
                return None
            seen.add(nid)
            choice_ids.append(nid)
        else:
            return None

    if len(choice_ids) < 8:
        return None
    # Dense transforms allocate by largest index, even for sparse domains.
    if sum(max(nodes[c].data[0]) + 1 for c in choice_ids) > 2**21:
        return None
    return (root_op, output_nid, tuple(choice_ids))


def compile_program(
    prog: TracedProgram,
    *,
    keep_output: bool = True,
    use_abelian_pass: bool = True,
    use_geometric_planner: bool = True,
    keep_assignments: bool = False,
) -> CompiledPlan:
    """Compile a `TracedProgram` into a liveness-scheduled frontier-DP `CompiledPlan`."""
    if use_abelian_pass:
        nodes, requires, eliminated_abelian = _apply_abelian_coset_pass(prog)
    else:
        nodes = list(prog.nodes)
        requires = list(prog.requires)
        eliminated_abelian = ()

    weights = list(prog.weights)
    uniform_sizes = []
    for v in eliminated_abelian:
        dom, wts = prog.nodes[v].data
        if wts is None:
            uniform_sizes.append(len(dom))
        else:
            # A forced weighted branch contributes the weight of the decoded
            # value exactly once, even when that choice has no other uses.
            lookup = tuple(w for _, w in sorted(zip(dom, wts)))
            weights.append(len(nodes))
            nodes.append(Node(len(nodes), "PRIOR", (v,), lookup))

    # 1. Reachability / Dead-Code Elimination
    roots: set[int] = set(requires) | set(weights)
    if keep_output and prog.output_nid is not None:
        roots.add(prog.output_nid)
    # Free choices multiply path mass even after their only constraint was eliminated.
    roots.update(n.nid for n in nodes if n.op in ("CHOOSE", "DECIDE"))
    if keep_assignments:
        roots.update(eliminated_abelian)
    ordered = dependency_order(nodes, sorted(roots))
    needed = {node.nid for node in ordered}

    # Compute raw path-count upper bound and check for decisions
    max_paths = 1
    has_decisions = False
    branch_nodes: list[int] = []
    for u in sorted(needed):
        op = nodes[u].op
        if op == "CHOOSE":
            dom, _ = nodes[u].data
            max_paths *= len(dom)
            branch_nodes.append(u)
        elif op == "DECIDE":
            dom, _ = nodes[u].data
            max_paths *= len(dom)
            has_decisions = True
            branch_nodes.append(u)

    # 1b. Propagate domain-size / bit-width upper bounds across the DAG.
    node_bits = _estimate_all_node_bits(nodes, ordered)

    # 2. Scalable DAG-driven hypergraph & multi-start ordering (no 120-var shutoff)
    out_keep = prog.output_nid if (keep_output and prog.output_nid in needed) else None
    protected_nids: set[int] = set(eliminated_abelian)
    if out_keep is not None:
        protected_nids.add(out_keep)

    hyperedges: list[tuple[tuple[int, ...], float]] = []
    if use_geometric_planner and len(branch_nodes) >= 2:
        hyperedges = _build_dag_hypergraph(
            nodes, ordered, needed, requires, weights, node_bits
        )
        sweep: SweepLayout = geometric_sweep_order(branch_nodes, hyperedges)
    else:
        sweep = SweepLayout(
            positions={u: (float(i), 0.0) for i, u in enumerate(branch_nodes)},
            sweep_angle=0.0,
            order=tuple(branch_nodes),
            perimeter_cost=0.0,
            peak_cut_bits=0.0,
        )

    # 3. Multi-start ordering + demand-driven scheduling + JIT rematerialization.
    # (If there are DECIDE nodes, preserve original trace order so causal decision order
    #  between chance and decision nodes is respected.)
    orig_order = tuple(branch_nodes)
    orig_priority = {u: i for i, u in enumerate(orig_order)}
    best_schedule = _build_eager_schedule(
        nodes, needed, requires, weights, orig_priority, node_bits=node_bits, output_nid=out_keep
    )
    best_schedule, best_nodes, best_bits = _rematerialize_cheap_ops(
        best_schedule, nodes, node_bits, out_keep, protected_nids
    )

    if not has_decisions and use_geometric_planner and len(branch_nodes) >= 2:
        branch_bits = {u: node_bits.get(u, 1.0) for u in branch_nodes}
        # Track undirected base orders separately so large-DAG pre-filtering keeps
        # both forward and reversed directions (critical for directed streaming automata).
        base_orders: list[tuple[int, ...]] = []
        seen_base: set[tuple[int, ...]] = set()

        def _add_base(order: tuple[int, ...]) -> None:
            if len(order) != len(orig_order):
                return
            rev = tuple(reversed(order))
            canon = order if order <= rev else rev
            if canon not in seen_base:
                seen_base.add(canon)
                base_orders.append(order)

        _add_base(orig_order)
        _add_base(sweep.order)
        if hyperedges:
            _add_base(greedy_frontier_order(branch_nodes, hyperedges, node_weights=branch_bits))
            if sweep.order:
                _add_base(
                    greedy_frontier_order(
                        branch_nodes, hyperedges, node_weights=branch_bits, start=sweep.order[0]
                    )
                )
                if sweep.order[-1] != sweep.order[0]:
                    _add_base(
                        greedy_frontier_order(
                            branch_nodes, hyperedges, node_weights=branch_bits, start=sweep.order[-1]
                        )
                    )
            _add_base(min_fill_order(branch_nodes, hyperedges, node_weights=branch_bits))

        # Pre-filter undirected base orders by O(n + sum|e|) cut profile on very large DAGs
        if len(needed) > 3000 and len(base_orders) > 4 and hyperedges:
            others = base_orders[1:]
            others.sort(key=lambda o: _cut_profile(o, hyperedges))
            base_orders = [orig_order, *others[:3]]

        candidate_orders: list[tuple[int, ...]] = []
        seen_orders: set[tuple[int, ...]] = {orig_order}
        for order in base_orders:
            for oriented in (order, tuple(reversed(order))):
                if oriented not in seen_orders:
                    seen_orders.add(oriented)
                    candidate_orders.append(oriented)

        if candidate_orders:
            best_score = _simulate_peak_live(
                best_schedule, best_nodes, out_keep, node_bits=best_bits
            )
            for cand_order in candidate_orders:
                prio = {u: i for i, u in enumerate(cand_order)}
                cand_sched = _build_eager_schedule(
                    nodes, needed, requires, weights, prio, node_bits=node_bits, output_nid=out_keep
                )
                cand_sched, cand_nodes, cand_bits = _rematerialize_cheap_ops(
                    cand_sched, nodes, node_bits, out_keep, protected_nids
                )
                cand_score = _simulate_peak_live(
                    cand_sched, cand_nodes, out_keep, node_bits=cand_bits
                )
                if cand_score < best_score:
                    best_score = cand_score
                    best_schedule = cand_sched
                    best_nodes = cand_nodes
                    best_bits = cand_bits

    ntt_fastpath = _detect_ntt_fastpath(
        nodes, requires, weights, prog.output_nid if keep_output and not has_decisions else None
    )

    nodes = best_nodes
    node_bits = best_bits
    schedule = best_schedule

    # 4. Exact Liveness Analysis + Bypass-Wire Detection (ATG Section 17)
    steps, peak_live, peak_bits, bypass_wires = _compute_liveness_and_bypass(
        schedule, nodes, out_keep, node_bits=node_bits
    )
    unconstrained_bits = _compute_unconstrained_cut_bits(steps, nodes, bypass_wires)

    return CompiledPlan(
        program_name=prog.name,
        nodes=tuple(nodes),
        steps=tuple(steps),
        output_nid=prog.output_nid,
        output_structure=prog.output_structure,
        keep_output=keep_output,
        peak_live_vars=peak_live,
        peak_cut_bits=peak_bits,
        perimeter_lower_bound=sweep.perimeter_cost,
        sweep_angle=sweep.sweep_angle,
        positions_2d=sweep.positions,
        eliminated_abelian_vars=eliminated_abelian,
        eliminated_uniform_domain_sizes=tuple(uniform_sizes),
        bypass_wires=tuple(bypass_wires),
        has_decisions=has_decisions,
        max_possible_paths=max_paths,
        ntt_fastpath=ntt_fastpath,
        unconstrained_cut_bits=unconstrained_bits,
    )


def _build_dag_hypergraph(
    nodes: Sequence[Node],
    ordered: Sequence[Node],
    needed: set[int],
    requires: Sequence[int],
    weights: Sequence[int],
    node_bits: dict[int, float],
) -> list[tuple[tuple[int, ...], float]]:
    """Build an O(|V| + |E|) bit-weighted hypergraph over branch nodes from the full DAG.

    Combines:
    - Bounded-support hyperedges for multi-variable constraints and deterministic sub-DAGs.
    - Sequential / streaming chain edges connecting branch boundaries across arbitrarily
      wide accumulators, automata, and reduction trees (never dropping wide chains and
      never building quadratic transitive closure sets).
    """
    max_dep_set = 16
    small_deps: dict[int, tuple[int, ...]] = {}
    first_branch: dict[int, int] = {}
    last_branch: dict[int, int] = {}
    chain_depth: dict[int, int] = {}
    edge_weights: dict[tuple[int, ...], float] = {}

    def _add_edge(verts: Sequence[int], w: float) -> None:
        if w <= 0.0:
            return
        key = tuple(sorted(set(verts)))
        if len(key) >= 2:
            edge_weights[key] = edge_weights.get(key, 0.0) + w

    for node in ordered:
        u = node.nid
        op = node.op
        if op in ("CHOOSE", "DECIDE"):
            small_deps[u] = (u,)
            first_branch[u] = u
            last_branch[u] = u
            chain_depth[u] = 0
            continue

        b_args = [a for a in node.args if a in last_branch]
        if not b_args:
            continue

        if len(b_args) == 1:
            a0 = b_args[0]
            first_branch[u] = first_branch[a0]
            last_branch[u] = last_branch[a0]
            chain_depth[u] = chain_depth[a0]
            if a0 in small_deps:
                small_deps[u] = small_deps[a0]
            continue

        # Multi-branch op: link consecutive operand boundaries (handles streaming
        # automata, grids, chains, and reduction trees in O(arity) per node).
        # Order deeper streaming state first so reversed arg order works identically.
        ordered_args = sorted(b_args, key=lambda a: (-chain_depth[a], a))
        first_branch[u] = first_branch[ordered_args[0]]
        last_branch[u] = last_branch[ordered_args[-1]]
        chain_depth[u] = max(chain_depth[a] for a in b_args) + 1

        for prev_a, cur_a in pairwise(ordered_args):
            u_b = last_branch[prev_a]
            v_b = first_branch[cur_a] if chain_depth[cur_a] > 0 else last_branch[cur_a]
            if u_b != v_b:
                carry_w = max(0.5, node_bits.get(prev_a, 1.0))
                _add_edge((u_b, v_b), carry_w)

        if all(a in small_deps for a in b_args):
            merged_set: set[int] = set()
            for a in b_args:
                merged_set.update(small_deps[a])
                if len(merged_set) > max_dep_set:
                    break
            else:
                merged = tuple(sorted(merged_set))
                small_deps[u] = merged
                # Small deterministic sub-DAG joins (e.g. clauses, parity, S-box layers)
                if 2 <= len(merged) <= 8 and chain_depth[u] <= 4:
                    op_w = max(0.5, min(node_bits.get(u, 1.0), sum(node_bits.get(v, 1.0) for v in merged)))
                    _add_edge(merged, 0.5 * op_w)

    for root_list in (requires, weights):
        for r in root_list:
            if r not in needed:
                continue
            deps = small_deps.get(r)
            if deps is not None and 2 <= len(deps) <= max_dep_set:
                avg_bits = sum(node_bits.get(v, 1.0) for v in deps) / len(deps)
                # Keep small-arity constraints crisp while preventing long streaming
                # automaton prefixes from drowning out sequential chain edges.
                scale = 1.0 if len(deps) <= 6 else 1.0 / len(deps)
                _add_edge(deps, max(1.0, avg_bits) * scale)

    return list(edge_weights.items())


def _build_eager_schedule(
    nodes: Sequence[Node],
    needed: set[int],
    requires: Sequence[int],
    weights: Sequence[int],
    branch_priority: dict[int, int],
    *,
    node_bits: dict[int, float] | None = None,
    output_nid: int | None = None,
) -> list[tuple[str, int]]:
    """Build a valid topological schedule with eager pruning and demand-driven derived ops.

    - All CONST nodes emit first (zero frontier cost; preserves repeated_blocks).
    - Ready PRIOR, REQUIRE, and WEIGHT nodes (and their unscheduled ancestor cones)
      fire immediately before the next branch so invalid paths prune early.
    - Other ready deterministic ops fire immediately only when they compress/preserve
      frontier width (killing inputs of >= equal bit-width, singly or as a small sink
      cone); otherwise they are deferred until their consumer needs them.
    """
    if node_bits is None:
        node_bits = {u: _estimate_node_bits(nodes[u]) for u in needed}

    unique_deps: dict[int, tuple[int, ...]] = {}
    children: dict[int, list[int]] = {u: [] for u in needed}
    sched_indeg: dict[int, int] = {}
    comp_indeg: dict[int, int] = {}
    rem_uses: dict[int, int] = {u: 0 for u in needed}

    for u in needed:
        deps = tuple(dict.fromkeys(a for a in nodes[u].args if a in needed))
        unique_deps[u] = deps
        sched_indeg[u] = len(deps)
        comp_indeg[u] = len(deps)
        for a in deps:
            children[a].append(u)
            rem_uses[a] += 1

    if output_nid is not None and output_nid in rem_uses:
        rem_uses[output_nid] += 1

    req_by_nid: dict[int, int] = {}
    for r in requires:
        if r in needed:
            req_by_nid[r] = req_by_nid.get(r, 0) + 1
    wt_by_nid: dict[int, int] = {}
    for w in weights:
        if w in needed:
            wt_by_nid[w] = wt_by_nid.get(w, 0) + 1

    const_nodes: list[int] = []
    ready_branch: list[int] = []
    init_det: list[int] = []
    for u in sorted(needed):
        op = nodes[u].op
        if op == "CONST":
            const_nodes.append(u)
        elif op in ("CHOOSE", "DECIDE"):
            ready_branch.append(u)
        elif sched_indeg[u] == 0:
            init_det.append(u)

    ready_branch.sort(key=lambda u: (branch_priority.get(u, u), u), reverse=True)

    schedule: list[tuple[str, int]] = []
    scheduled: set[int] = set()
    computable: set[int] = set()
    comp_unsched: set[int] = set()
    must_targets: set[int] = set()
    dirty_opt: set[int] = set()
    comp_child_count: dict[int, int] = {u: 0 for u in needed}

    def _is_must(u: int) -> bool:
        return nodes[u].op == "PRIOR" or u in req_by_nid or u in wt_by_nid

    def _mark_computable_from(roots_list: Sequence[int]) -> None:
        queue = deque(roots_list)
        while queue:
            u = queue.popleft()
            if u in computable:
                continue
            computable.add(u)
            if u not in scheduled and nodes[u].op not in ("CONST", "CHOOSE", "DECIDE"):
                comp_unsched.add(u)
                dirty_opt.add(u)
                for a in unique_deps[u]:
                    if a in comp_unsched:
                        comp_child_count[a] += 1
                if _is_must(u):
                    must_targets.add(u)
            for ch in children[u]:
                comp_indeg[ch] -= 1
                if comp_indeg[ch] == 0 and nodes[ch].op not in ("CHOOSE", "DECIDE"):
                    queue.append(ch)

    def _emit_node(u: int) -> None:
        scheduled.add(u)
        if u in comp_unsched:
            comp_unsched.remove(u)
            for a in unique_deps[u]:
                if a in comp_unsched:
                    comp_child_count[a] -= 1
                    dirty_opt.add(a)
        must_targets.discard(u)
        dirty_opt.discard(u)

        op = nodes[u].op
        if op == "CONST":
            schedule.append(("CONST", u))
        elif op == "CHOOSE":
            schedule.append(("CHOOSE", u))
        elif op == "DECIDE":
            schedule.append(("DECIDE", u))
        else:
            schedule.append(("OP", u))
        for _ in range(req_by_nid.get(u, 0)):
            schedule.append(("REQUIRE", u))
        for _ in range(wt_by_nid.get(u, 0)):
            schedule.append(("WEIGHT", u))

        for a in unique_deps[u]:
            rem_uses[a] -= 1
            if rem_uses[a] == 1:
                for ch in children[a]:
                    if ch in comp_unsched:
                        dirty_opt.add(ch)

        for ch in children[u]:
            sched_indeg[ch] -= 1
            if sched_indeg[ch] == 0 and ch in comp_unsched:
                dirty_opt.add(ch)

        if u not in computable:
            _mark_computable_from((u,))

    def _emit_subset_topo(subset: set[int]) -> None:
        heap: list[tuple[bool, bool, bool, int]] = []
        for u in subset:
            if sched_indeg[u] == 0:
                heapq.heappush(
                    heap,
                    (nodes[u].op != "PRIOR", u not in req_by_nid, u not in wt_by_nid, u),
                )
        emitted = 0
        target = len(subset)
        while emitted < target:
            _, _, _, u = heapq.heappop(heap)
            if u in scheduled:
                continue
            _emit_node(u)
            emitted += 1
            for ch in children[u]:
                if ch in subset and ch not in scheduled and sched_indeg[ch] == 0:
                    heapq.heappush(
                        heap,
                        (nodes[ch].op != "PRIOR", ch not in req_by_nid, ch not in wt_by_nid, ch),
                    )

    def _collect_unscheduled_cone(targets: Sequence[int], limit: int | None = None) -> set[int] | None:
        cone: set[int] = set()
        stack = [t for t in targets if t not in scheduled]
        while stack:
            v = stack.pop()
            if v in cone or v in scheduled:
                continue
            cone.add(v)
            if limit is not None and len(cone) > limit:
                return None
            for a in unique_deps[v]:
                if a not in scheduled and a not in cone:
                    stack.append(a)
        return cone

    # 1. Always emit all CONST nodes first (preserves repeated_blocks compatibility).
    for c in const_nodes:
        _emit_node(c)
    if init_det:
        _mark_computable_from(init_det)

    def _drain_ready() -> None:
        while True:
            # Phase A: Fire all computable PRIOR / REQUIRE / WEIGHT cones immediately.
            if must_targets:
                cone = _collect_unscheduled_cone(list(must_targets))
                assert cone is not None
                _emit_subset_topo(cone)
                continue

            # Phase B: Fire compressing single ops or small sink cones in comp_unsched.
            if not dirty_opt:
                break

            fired = False
            # Fast pass: single ready ops whose dying inputs >= output bits
            candidates = sorted(dirty_opt)
            dirty_opt.clear()
            for u in candidates:
                if u not in comp_unsched or sched_indeg[u] != 0:
                    continue
                dying_bits = 0.0
                has_dying = False
                for a in unique_deps[u]:
                    if nodes[a].op != "CONST" and rem_uses[a] == 1:
                        has_dying = True
                        dying_bits += node_bits.get(a, 1.0)
                if has_dying and dying_bits >= node_bits.get(u, 1.0) - 1e-9:
                    _emit_node(u)
                    fired = True
                    if must_targets:
                        break
            if fired:
                continue

            # Second pass: small multi-op sink cones (e.g., `where(x > 30, 30, x)`)
            for v in candidates:
                if v not in comp_unsched or comp_child_count[v] > 0:
                    continue
                cone = _collect_unscheduled_cone((v,), limit=16)
                if cone is None or len(cone) < 2:
                    continue
                ext_uses: dict[int, int] = {}
                int_uses: dict[int, int] = {w: 0 for w in cone}
                for w in cone:
                    for a in unique_deps[w]:
                        if a in cone:
                            int_uses[a] += 1
                        elif nodes[a].op != "CONST":
                            ext_uses[a] = ext_uses.get(a, 0) + 1
                dying_bits = sum(
                    node_bits.get(a, 1.0)
                    for a, cnt in ext_uses.items()
                    if cnt == rem_uses[a]
                )
                if dying_bits <= 0.0:
                    continue
                esc_bits = sum(
                    node_bits.get(w, 1.0)
                    for w in cone
                    if rem_uses[w] > int_uses[w]
                )
                if dying_bits >= esc_bits - 1e-9:
                    _emit_subset_topo(cone)
                    fired = True
                    break

            if not fired:
                break

    # 2. Main loop: drain must/compressing ops, then emit next branch.
    while ready_branch:
        _drain_ready()
        _emit_node(ready_branch.pop())

    # 3. Flush all remaining deterministic ops (including output_nid and its cone).
    _drain_ready()
    if comp_unsched:
        _emit_subset_topo(set(comp_unsched))

    assert len(scheduled) == len(needed), "Cycle detected in traced DAG"
    return schedule


_CHEAP_REMATERIALIZE_OPS = frozenset({
    "NEG", "LNOT", "ADD", "SUB", "MUL", "XOR", "BAND", "BOR",
    "EQ", "NE", "LT", "LE", "GT", "GE", "LSHIFT", "RSHIFT",
})


def _rematerialize_cheap_ops(
    schedule: list[tuple[str, int]],
    nodes: Sequence[Node],
    node_bits: dict[int, float],
    output_nid: int | None,
    protected_nids: set[int],
) -> tuple[list[tuple[str, int]], list[Node], dict[int, float]]:
    """Avoid carrying cheap 1-input derived ops (e.g. `1 - x`, shifts, masks) across branches.

    When a cheap pure op `u = f(a, consts)` crosses branch boundaries while its
    source `a` is already live (or `bits[a] <= bits[u]`), clones `u` just-in-time
    inside each consumer epoch so `u` never bloats the frontier tuple alongside `a`.
    Preserves strict SSA by assigning fresh node IDs to clones.
    """
    cur_sched = schedule
    cur_nodes: list[Node] | None = None
    cur_bits: dict[int, float] | None = None

    for _ in range(4):
        n_steps = len(cur_sched)
        active_nodes = cur_nodes if cur_nodes is not None else nodes
        active_bits = cur_bits if cur_bits is not None else node_bits

        epoch = [0] * n_steps
        ep = 0
        write_t: dict[int, int] = {}
        reads_of: dict[int, list[int]] = {}
        for t, (kind, nid) in enumerate(cur_sched):
            if kind in ("CHOOSE", "DECIDE"):
                ep += 1
            epoch[t] = ep
            w = _step_writes(kind, nid)
            if w is not None and active_nodes[w].op != "CONST":
                write_t[w] = t
            for r in _step_reads(kind, nid, active_nodes):
                if active_nodes[r].op != "CONST":
                    reads_of.setdefault(r, []).append(t)

        if ep == 0:
            break

        removed_indices: set[int] = set()
        insert_before: dict[int, list[tuple[str, int]]] = {}
        insert_after: dict[int, list[tuple[str, int]]] = {}
        touched_steps: set[int] = set()
        rewritten_sched = list(cur_sched)
        changed = False

        # Scan in reverse schedule order (consumers before producers)
        for t in range(n_steps - 1, -1, -1):
            kind, u = cur_sched[t]
            if kind != "OP" or u == output_nid or u in protected_nids:
                continue
            if t in touched_steps:
                continue
            node = active_nodes[u]
            if node.op not in _CHEAP_REMATERIALIZE_OPS:
                continue

            non_const_args = [a for a in node.args if active_nodes[a].op != "CONST"]
            if len(non_const_args) != 1:
                continue
            if node.op in ("LSHIFT", "RSHIFT"):
                # Only rematerialize shifts by safe small nonnegative integer constants.
                shift_arg = node.args[1]
                if active_nodes[shift_arg].op != "CONST":
                    continue
                sv = active_nodes[shift_arg].data
                if type(sv) is not int or not (0 <= sv <= 4096):
                    continue

            a = non_const_args[0]
            if a not in write_t:
                continue
            reads = reads_of.get(u)
            if not reads:
                continue
            if any(rt in touched_steps for rt in reads):
                continue

            # Group reads by branch epoch
            groups: list[tuple[int, list[int]]] = []
            for rt in reads:
                e_rt = epoch[rt]
                if groups and groups[-1][0] == e_rt:
                    groups[-1][1].append(rt)
                else:
                    groups.append((e_rt, [rt]))

            # If u never crosses a branch from its birth to its last read, nothing to do.
            if len(groups) == 1 and groups[0][0] == epoch[t]:
                continue

            # Find last use of `a` outside of `t` itself
            if a == output_nid:
                t_a_other = n_steps
            else:
                a_reads = reads_of.get(a, ())
                t_a_other = -1
                for ar in a_reads:
                    if ar != t and ar > t_a_other:
                        t_a_other = ar

            # If `a` has no uses after `t`, `a` already dies at `t` (no overlap with `u`).
            if t_a_other <= t:
                continue

            ba = active_bits.get(a, 1.0)
            bu = active_bits.get(u, 1.0)
            remat_all = ba <= bu + 1e-9

            if remat_all:
                remat_groups = groups
                tail_groups: list[tuple[int, list[int]]] = []
            else:
                # Only rematerialize in epochs where `a` is already alive past the group.
                remat_groups = [g for g in groups if g[1][-1] < t_a_other]
                tail_groups = [g for g in groups if g[1][-1] >= t_a_other]
                if not remat_groups:
                    continue

            if cur_nodes is None:
                cur_nodes = list(nodes)
                cur_bits = dict(node_bits)
                active_nodes = cur_nodes
                active_bits = cur_bits

            changed = True
            removed_indices.add(t)
            touched_steps.add(t)
            touched_steps.update(reads)

            # Reuse original `u` for the first remat group (or tail) and clone for the rest.
            def _rewrite_group(target_nid: int, group_reads: list[int]) -> None:
                if target_nid == u:
                    return
                for rt in group_reads:
                    rk, rn = rewritten_sched[rt]
                    if rk in ("REQUIRE", "WEIGHT") and rn == u:
                        rewritten_sched[rt] = (rk, target_nid)
                    elif rk == "OP":
                        cnode = active_nodes[rn]
                        new_args = tuple(target_nid if x == u else x for x in cnode.args)
                        if new_args != cnode.args:
                            active_nodes[rn] = Node(
                                cnode.nid,
                                cnode.op,
                                new_args,
                                cnode.data,
                                cnode.name,
                                cnode.domain_bits,
                            )

            reuse_u_used = False
            for _, g_reads in remat_groups:
                if not reuse_u_used and not tail_groups:
                    reuse_u_used = True
                    target_nid = u
                else:
                    target_nid = len(active_nodes)
                    active_nodes.append(
                        Node(target_nid, node.op, node.args, node.data, node.name, node.domain_bits)
                    )
                    active_bits[target_nid] = bu
                insert_before.setdefault(g_reads[0], []).append(("OP", target_nid))
                _rewrite_group(target_nid, g_reads)

            if tail_groups:
                # Place original `u` right after `t_a_other` (or right before first tail read
                # if earlier) so larger `a` dies immediately before the next branch.
                first_tail_t = tail_groups[0][1][0]
                if 0 <= t_a_other < first_tail_t:
                    insert_after.setdefault(t_a_other, []).append(("OP", u))
                else:
                    insert_before.setdefault(first_tail_t, []).append(("OP", u))

        if not changed:
            break

        new_sched: list[tuple[str, int]] = []
        for t, item in enumerate(rewritten_sched):
            if t in insert_before:
                new_sched.extend(insert_before[t])
            if t not in removed_indices:
                new_sched.append(item)
            if t in insert_after:
                new_sched.extend(insert_after[t])
        cur_sched = new_sched

    if cur_nodes is None:
        return cur_sched, list(nodes), node_bits
    return cur_sched, cur_nodes, cur_bits


def _step_reads(kind: str, nid: int, nodes: Sequence[Node]) -> tuple[int, ...]:
    if kind in ("REQUIRE", "WEIGHT"):
        return (nid,)
    if kind in ("CONST", "CHOOSE", "DECIDE"):
        return ()
    return nodes[nid].args


def _step_writes(kind: str, nid: int) -> int | None:
    if kind in ("REQUIRE", "WEIGHT"):
        return None
    return nid


def _simulate_peak_live(
    schedule: Sequence[tuple[str, int]],
    nodes: Sequence[Node],
    output_nid: int | None,
    *,
    node_bits: dict[int, float] | None = None,
) -> tuple[float, int, float]:
    """Return (peak_cut_bits, peak_live_non_const_vars, total_bit_rent) in O(|schedule|) time."""
    if node_bits is None:
        node_bits = _estimate_all_node_bits(nodes)

    last_use: dict[int, int] = {}
    for t, (kind, nid) in enumerate(schedule):
        for r in _step_reads(kind, nid, nodes):
            if nodes[r].op != "CONST":
                last_use[r] = t
    if output_nid is not None and nodes[output_nid].op != "CONST":
        last_use[output_nid] = len(schedule)

    dies_at: dict[int, list[int]] = {}
    for v, lu in last_use.items():
        dies_at.setdefault(lu, []).append(v)

    live: set[int] = set()
    cur_bits = 0.0
    peak_bits = 0.0
    peak_vars = 0
    rent_bits = 0.0
    for t, (kind, nid) in enumerate(schedule):
        w = _step_writes(kind, nid)
        if w is not None and nodes[w].op != "CONST" and w not in live:
            live.add(w)
            cur_bits += node_bits.get(w, 0.0)
        if cur_bits > peak_bits:
            peak_bits = cur_bits
        if len(live) > peak_vars:
            peak_vars = len(live)
        rent_bits += cur_bits
        # Drop dead newly-written value (never read) and any values with last_use == t
        if w is not None and w in live and last_use.get(w, -1) <= t:
            live.discard(w)
            cur_bits -= node_bits.get(w, 0.0)
        for v in dies_at.get(t, ()):
            if v in live:
                live.discard(v)
                cur_bits -= node_bits.get(v, 0.0)
    return round(peak_bits, 9), peak_vars, round(rent_bits, 9)


def _estimate_node_bits(node: Node) -> float:
    """Single-node bit estimate fallback when full DAG propagation is unavailable."""
    if node.domain_bits is not None:
        return node.domain_bits
    if node.op == "CONST":
        return 0.0
    if node.op in ("CHOOSE", "DECIDE"):
        dom = node.data[0]
        return math.log2(max(1, len(dom)))
    if node.op in ("EQ", "NE", "LT", "LE", "GT", "GE", "LAND", "LOR", "LNOT", "AFFINE_BIT"):
        return 1.0
    if node.op == "AFFINE_MOD":
        return math.log2(max(1, node.data[0]))
    return 2.0


def _estimate_all_node_bits(
    nodes: Sequence[Node],
    ordered: Sequence[Node] | None = None,
) -> dict[int, float]:
    """Propagate exact domain-size / range upper bounds in bits across the SSA DAG."""
    if ordered is None:
        ordered = dependency_order(nodes, range(len(nodes)))

    bits: dict[int, float] = {}
    int_range: dict[int, tuple[int, int]] = {}

    for node in ordered:
        u, op, args = node.nid, node.op, node.args
        if op == "CONST":
            bits[u] = 0.0
            if type(node.data) in (int, bool):
                v = int(node.data)
                int_range[u] = (v, v)
            continue

        if op in ("CHOOSE", "DECIDE"):
            dom, wts = node.data
            if op == "CHOOSE" and wts is not None and not any(isinstance(w, Poly) for w in wts):
                active = [x for x, w in zip(dom, wts) if w != 0]
            else:
                active = list(dom)
            try:
                n_vals = len(set(active))
            except TypeError:
                n_vals = len(active)
            bits[u] = math.log2(max(1, n_vals))
            if active and all(type(x) in (int, bool) for x in active):
                ints = [int(x) for x in active]
                int_range[u] = (min(ints), max(ints))
            if node.domain_bits is not None:
                bits[u] = min(bits[u], node.domain_bits)
            continue

        in_bits = sum(bits.get(a, 0.0) for a in args)

        if op in ("EQ", "NE", "LT", "LE", "GT", "GE", "LAND", "LOR", "LNOT"):
            bval = min(1.0, in_bits)
            int_range[u] = (0, 1)
        elif op == "NEG":
            a = args[0]
            bval = bits.get(a, 0.0)
            ra = int_range.get(a)
            if ra is not None:
                int_range[u] = (-ra[1], -ra[0])
        elif op == "ADD":
            a, b = args
            bval = in_bits
            ra, rb = int_range.get(a), int_range.get(b)
            if ra is not None and rb is not None:
                lo, hi = ra[0] + rb[0], ra[1] + rb[1]
                int_range[u] = (lo, hi)
                bval = min(math.log2(max(1, hi - lo + 1)), bval)
        elif op == "SUB":
            a, b = args
            bval = in_bits
            ra, rb = int_range.get(a), int_range.get(b)
            if ra is not None and rb is not None:
                lo, hi = ra[0] - rb[1], ra[1] - rb[0]
                int_range[u] = (lo, hi)
                bval = min(math.log2(max(1, hi - lo + 1)), bval)
        elif op == "MUL":
            a, b = args
            bval = in_bits
            ra, rb = int_range.get(a), int_range.get(b)
            if ra is not None and rb is not None:
                ps = (ra[0] * rb[0], ra[0] * rb[1], ra[1] * rb[0], ra[1] * rb[1])
                lo, hi = min(ps), max(ps)
                int_range[u] = (lo, hi)
                bval = min(math.log2(max(1, hi - lo + 1)), bval)
        elif op == "MOD":
            a, b = args
            bval = in_bits
            rb = int_range.get(b)
            if rb is not None and rb[0] > 0:
                hi = rb[1] - 1
                int_range[u] = (0, hi)
                bval = min(math.log2(max(1, hi + 1)), bval)
        elif op == "FLOORDIV":
            a, b = args
            bval = in_bits
            ra, rb = int_range.get(a), int_range.get(b)
            if ra is not None and rb is not None and (rb[0] > 0 or rb[1] < 0):
                qs = (ra[0] // rb[0], ra[0] // rb[1], ra[1] // rb[0], ra[1] // rb[1])
                lo, hi = min(qs), max(qs)
                int_range[u] = (lo, hi)
                bval = min(math.log2(max(1, hi - lo + 1)), bval)
        elif op == "BAND":
            a, b = args
            bval = in_bits
            ra, rb = int_range.get(a), int_range.get(b)
            if ra is not None and rb is not None and ra[0] >= 0 and rb[0] >= 0:
                hi = min(ra[1], rb[1])
                int_range[u] = (0, hi)
                cand = math.log2(max(1, hi + 1))
                if ra[0] == ra[1]:
                    cand = min(cand, float(ra[0].bit_count()))
                if rb[0] == rb[1]:
                    cand = min(cand, float(rb[0].bit_count()))
                bval = min(cand, bval)
            else:
                for rconst in (ra, rb):
                    if rconst is not None and rconst[0] == rconst[1] >= 0:
                        m = rconst[0]
                        int_range[u] = (0, m)
                        bval = min(float(m.bit_count()), math.log2(max(1, m + 1)), bval)
                        break
        elif op in ("BOR", "XOR"):
            a, b = args
            bval = in_bits
            ra, rb = int_range.get(a), int_range.get(b)
            if ra is not None and rb is not None and ra[0] >= 0 and rb[0] >= 0:
                bl = max(ra[1].bit_length(), rb[1].bit_length())
                int_range[u] = (0, (1 << bl) - 1)
                bval = min(float(bl), bval)
        elif op == "LSHIFT":
            a, b = args
            bval = in_bits
            ra, rb = int_range.get(a), int_range.get(b)
            if ra is not None and rb is not None and 0 <= rb[0] and rb[1] <= 4096:
                vs = (ra[0] << rb[0], ra[0] << rb[1], ra[1] << rb[0], ra[1] << rb[1])
                int_range[u] = (min(vs), max(vs))
        elif op == "RSHIFT":
            a, b = args
            bval = in_bits
            ra, rb = int_range.get(a), int_range.get(b)
            if ra is not None and rb is not None and rb[0] >= 0:
                vs = (ra[0] >> rb[0], ra[0] >> rb[1], ra[1] >> rb[0], ra[1] >> rb[1])
                lo, hi = min(vs), max(vs)
                int_range[u] = (lo, hi)
                bval = min(math.log2(max(1, hi - lo + 1)), bval)
        elif op == "WHERE":
            _, t_arg, f_arg = args
            bt, bf = bits.get(t_arg, 0.0), bits.get(f_arg, 0.0)
            union_bits = max(bt, bf) + math.log2(1.0 + 2.0 ** (-abs(bt - bf)))
            bval = min(union_bits, in_bits)
            rt, rf = int_range.get(t_arg), int_range.get(f_arg)
            if rt is not None and rf is not None:
                lo, hi = min(rt[0], rf[0]), max(rt[1], rf[1])
                int_range[u] = (lo, hi)
                bval = min(bval, math.log2(max(1, hi - lo + 1)))
        elif op == "TUPLE":
            bval = in_bits
        elif op == "AFFINE_MOD":
            q = node.data[0]
            int_range[u] = (0, q - 1)
            bval = min(math.log2(max(1, q)), in_bits)
        elif op == "AFFINE_BIT":
            int_range[u] = (0, 1)
            bval = min(1.0, in_bits)
        elif op == "AFFINE_XOR":
            if all(a in int_range and int_range[a][0] >= 0 for a in args):
                bl = max([int(node.data).bit_length()] + [int_range[a][1].bit_length() for a in args])
                int_range[u] = (0, (1 << bl) - 1)
                bval = min(float(bl), in_bits)
            else:
                bval = min(max((bits.get(a, 0.0) for a in args), default=0.0), in_bits)
        elif op == "PRIOR":
            try:
                n_vals = len(set(node.data))
            except TypeError:
                n_vals = len(node.data)
            bval = min(math.log2(max(1, n_vals)), in_bits)
        elif op == "CALL":
            bval = min(node.domain_bits, in_bits) if node.domain_bits is not None else in_bits
        else:
            bval = in_bits

        if node.domain_bits is not None:
            bval = min(bval, node.domain_bits)
        bits[u] = bval

    return bits


def _compute_liveness_and_bypass(
    schedule: Sequence[tuple[str, int]],
    nodes: Sequence[Node],
    output_nid: int | None,
    *,
    node_bits: dict[int, float] | None = None,
) -> tuple[list[Step], int, float, list[BypassWire]]:
    """Compute exact per-step live sets, drop masks, and Section 17 bypass wires."""
    if node_bits is None:
        node_bits = _estimate_all_node_bits(nodes)
    # Constants never need to live on the frontier state tuple!
    const_nids = {n.nid for n in nodes if n.op == "CONST"}

    last_use: dict[int, int] = {}
    read_steps: dict[int, list[int]] = {}
    write_step: dict[int, int] = {}

    for t, (kind, nid) in enumerate(schedule):
        w = _step_writes(kind, nid)
        if w is not None and w not in const_nids:
            write_step[w] = t
        for r in _step_reads(kind, nid, nodes):
            if r not in const_nids:
                last_use[r] = t
                read_steps.setdefault(r, []).append(t)

    if output_nid is not None and output_nid not in const_nids:
        last_use[output_nid] = len(schedule)
        read_steps.setdefault(output_nid, []).append(len(schedule))

    steps: list[Step] = []
    live: list[int] = []
    peak_live = 0
    peak_bits = 0.0

    for t, (kind, nid) in enumerate(schedule):
        live_in = tuple(live)
        in_index = {v: i for i, v in enumerate(live_in)}

        w = _step_writes(kind, nid)
        after_write = list(live_in)
        if w is not None and w not in const_nids and w not in in_index:
            after_write.append(w)

        if len(after_write) > peak_live:
            peak_live = len(after_write)
        cur_bits = sum(node_bits.get(v, 0.0) for v in after_write)
        if cur_bits > peak_bits:
            peak_bits = cur_bits

        drop: list[int] = []
        live_out_list: list[int] = []
        keep_indices: list[int] = []
        for idx, v in enumerate(after_write):
            if last_use.get(v, -1) <= t:
                drop.append(v)
            else:
                live_out_list.append(v)
                keep_indices.append(idx)

        steps.append(
            Step(
                kind=kind,
                nid=nid,
                node=nodes[nid],
                live_in=live_in,
                live_out=tuple(live_out_list),
                drop_after=tuple(drop),
                in_index=in_index,
                keep_indices=tuple(keep_indices),
            )
        )
        live = live_out_list

    # Identify bypass wires (ATG Section 17): variables live across >= 2 branching
    # steps without being read during that interval.
    branch_prefix = [0]
    for kind, _ in schedule:
        branch_prefix.append(branch_prefix[-1] + (kind in ("CHOOSE", "DECIDE")))
    bypass_wires: list[BypassWire] = []
    for v, t_start in write_step.items():
        r_list = read_steps.get(v, [])
        if not r_list:
            continue
        # Check intervals between consecutive touches [prev_t, next_t]
        touches = [t_start] + sorted(r_list)
        best_gap = (0, 0, 0)  # (skipped_branches, start, end)
        for a, b in pairwise(touches):
            skipped = branch_prefix[b] - branch_prefix[a + 1]
            if skipped >= 2 and skipped > best_gap[0]:
                best_gap = (skipped, a, b)
        if best_gap[0] >= 2:
            bypass_wires.append(
                BypassWire(
                    nid=v,
                    name=nodes[v].name,
                    start_step=best_gap[1],
                    end_step=best_gap[2],
                    skipped_branches=best_gap[0],
                )
            )

    return steps, peak_live, peak_bits, bypass_wires


def _compute_unconstrained_cut_bits(
    steps: Sequence[Step],
    nodes: Sequence[Node],
    bypass_wires: Sequence[BypassWire],
) -> float:
    """Proven lower bound on log2(frontier states) prior to any pruning step.

    Before the first REQUIRE or WEIGHT step, every live CHOOSE/DECIDE variable
    ranges independently over its distinct nonzero-weight domain values.
    Variables actively factored out by a bypass wire at step `t` are excluded
    from the inner cut at `t`, and re-included once the bypass wire ends.
    """
    branch_bits: dict[int, float] = {}
    best = 0.0
    for t, step in enumerate(steps):
        if step.kind in ("REQUIRE", "WEIGHT"):
            break
        bypassed_at_t = {
            bw.nid for bw in bypass_wires if bw.start_step + 1 <= t < bw.end_step
        }
        in_bits = sum(
            branch_bits[v]
            for v in step.live_in
            if v in branch_bits and v not in bypassed_at_t
        )
        if in_bits > best:
            best = in_bits

        if step.kind in ("CHOOSE", "DECIDE"):
            dom, wts = step.node.data
            if step.kind == "DECIDE" or wts is None:
                distinct_n = len(set(dom))
            else:
                distinct_n = len({v for v, w in zip(dom, wts) if w != 0})
            branch_bits[step.nid] = math.log2(max(1, distinct_n))

        bypassed_after_t = {
            bw.nid for bw in bypass_wires if bw.start_step + 1 <= t + 1 < bw.end_step
        }
        out_bits = sum(
            branch_bits[v]
            for v in step.live_out
            if v in branch_bits and v not in bypassed_after_t
        )
        if out_bits > best:
            best = out_bits
    return best
