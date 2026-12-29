"""Tree-decomposition / junction-tree compiler for general bounded-treewidth models.

Compiles a `TracedProgram` into a `TreePlan` (a validated junction forest of bags
with assigned unary/multi-variable require and weight factor specifications) without
evaluating any user paths or tables at plan time.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from twofoil.compiler import dependency_order, estimate_frontier_bytes_per_state
from twofoil.decomposition import (
    TreeDecomposer,
    TreeDecomposition,
    decompose_hypergraph,
)
from twofoil.ir import Node, TracedProgram
from twofoil.semirings import Poly


def _is_hashable(value: Any) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return True


@dataclass(frozen=True)
class TreeFactorSpec:
    """Unevaluated require/weight factor specification over a sorted choice scope."""

    scope: tuple[int, ...]
    # Each entry is (require_root_nid, dependency_ordered_nodes_for_that_require)
    req_checks: tuple[tuple[int, tuple[Node, ...]], ...]
    wt_nodes: tuple[Node, ...]
    wt_roots: tuple[int, ...]


@dataclass(frozen=True)
class TreeBag:
    """Single bag in a compiled junction forest."""

    bag_id: int
    vars: tuple[int, ...]
    parent: int | None
    children: tuple[int, ...]
    separator: tuple[int, ...]
    owned_vars: tuple[int, ...]
    factor_specs: tuple[TreeFactorSpec, ...]
    bag_bits: float


@dataclass(frozen=True)
class TreePlan:
    """Compiled general bounded-treewidth junction-tree contraction plan."""

    program_name: str
    nodes: tuple[Node, ...]
    choice_nids: tuple[int, ...]
    decomposition: TreeDecomposition
    bags: tuple[TreeBag, ...]
    # Map from choice nid -> bag_id that owns its unary prior factor
    unary_owner: dict[int, int]
    # Map from bag_id -> component root bag_id
    bag_component: dict[int, int]
    # 0-arity requires/weights
    const_factor: TreeFactorSpec
    # Per-variable unary requires/weights
    unary_factors: dict[int, TreeFactorSpec]
    # Output metadata (for dist / sample)
    keep_output: bool
    output_nid: int | None
    output_structure: Any
    output_scope: tuple[int, ...]
    output_nodes: tuple[Node, ...]
    output_bag: int | None
    # Numeric/arithmetic classification & diagnostics
    has_weights: bool
    has_rational: bool
    has_poly: bool
    max_possible_paths: int
    treewidth: int
    peak_bag_bits: float
    total_work_bits: float
    planning_time_s: float
    method: str
    preprocess_summary: str = ""
    preprocess_unsat: bool = False
    preprocess_prior_ratio: Fraction = Fraction(1)

    def estimate_memory_mb(self, *, semiring_kind: str = "int") -> float:
        est_states = 2.0 ** min(max(0.0, self.peak_bag_bits), 60.0)
        value_bits = float(max(64, int(self.max_possible_paths).bit_length()))
        bps = estimate_frontier_bytes_per_state(
            max(1, self.treewidth + 1),
            semiring_kind=semiring_kind,
            value_bits=value_bits,
            double_buffered=True,
        )
        return (est_states * bps) / (1024.0 * 1024.0)

    def estimate_states_for_memory(
        self,
        memory_budget_mb: float,
        *,
        semiring_kind: str = "int",
    ) -> int:
        value_bits = float(max(64, int(self.max_possible_paths).bit_length()))
        bps = estimate_frontier_bytes_per_state(
            max(1, self.treewidth + 1),
            semiring_kind=semiring_kind,
            value_bits=value_bits,
            double_buffered=True,
        )
        return max(1, int((memory_budget_mb * 1024.0 * 1024.0) // bps))

    def summary(self) -> str:
        lines = [
            f"Twofoil TreePlan: {self.program_name}",
            f"  choices: {len(self.choice_nids)}, bags: {len(self.bags)}, components: {self.decomposition.num_components}",
            f"  treewidth: {self.treewidth} (algorithm={self.decomposition.algorithm})",
            f"  peak bag width (est): {self.peak_bag_bits:.2f} bits (total work {self.total_work_bits:.2f} bits)",
            f"  planning time: {self.planning_time_s * 1000:.2f} ms",
        ]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def _cone_info(
    nodes: Sequence[Node],
    root: int,
    *,
    is_weight: bool = False,
) -> tuple[tuple[int, ...], set[int], bool, bool]:
    """Return `(sorted_choice_scope, cone_nids, has_rational, has_poly)` for `root`."""
    pending = [root]
    seen: set[int] = set()
    scope: set[int] = set()
    has_rational = False
    has_poly = False
    while pending:
        nid = pending.pop()
        if nid in seen:
            continue
        seen.add(nid)
        node = nodes[nid]
        op = node.op
        if op == "CHOOSE":
            scope.add(nid)
            if is_weight and any(isinstance(v, (Fraction, float)) for v in node.data[0]):
                has_rational = True
        elif op == "CONST":
            val = node.data
            if isinstance(val, Poly):
                has_poly = True
            elif isinstance(val, (Fraction, float)):
                has_rational = True
        else:
            if is_weight and op == "CALL":
                has_rational = True
            pending.extend(node.args)
    return tuple(sorted(scope)), seen, has_rational, has_poly


def compile_tree_program(
    prog: TracedProgram,
    *,
    keep_output: bool = False,
    method: str = "auto",
    adapter: TreeDecomposer | None = None,
    preprocess: bool = True,
    keep_assignments: bool = False,
) -> TreePlan | None:
    """Compile a `TracedProgram` into a general bounded-treewidth `TreePlan`.

    Returns `None` if the program contains `DECIDE` nodes (causal decisions must
    stay on the frontier-DP expectimax backend) or unhashable choice domains.
    """
    t0 = time.perf_counter()

    if any(n.op == "DECIDE" for n in prog.nodes):
        return None

    preprocess_summary = ""
    preprocess_unsat = False
    preprocess_prior_ratio = Fraction(1)
    if preprocess and prog.requires:
        from twofoil.preprocess import preprocess_program

        pr = preprocess_program(
            prog,
            keep_output=keep_output,
            keep_assignments=keep_assignments,
        )
        preprocess_unsat = pr.is_unsat
        if pr.modified:
            preprocess_summary = pr.summary()
            prog = pr.program
            if (
                not pr.is_unsat
                and pr.original_prior is not None
                and pr.residual_prior is not None
                and pr.residual_prior != 0
            ):
                preprocess_prior_ratio = Fraction(pr.original_prior) / Fraction(pr.residual_prior)

    choice_nids_list: list[int] = []
    node_bits: dict[int, float] = {}
    has_rational = False
    has_poly = False
    max_paths = 1

    for node in prog.nodes:
        if node.op == "DECIDE":
            return None
        if node.op == "CHOOSE":
            dom, wts = node.data
            if not all(_is_hashable(v) for v in dom):
                return None
            choice_nids_list.append(node.nid)
            max_paths *= max(1, len(dom))
            # Distinct values determine active factor support width
            distinct_cnt = len(set(dom))
            node_bits[node.nid] = math.log2(max(1, distinct_cnt))
            if wts is not None:
                for w in wts:
                    if isinstance(w, Poly):
                        has_poly = True
                    elif isinstance(w, (Fraction, float)):
                        has_rational = True

    choice_nids = tuple(choice_nids_list)

    # Group requires and weights by canonical sorted choice scope
    req_nids_by_scope: dict[tuple[int, ...], set[int]] = {}
    req_roots_by_scope: dict[tuple[int, ...], list[int]] = {}
    for r in prog.requires:
        scope, seen, rat, poly = _cone_info(prog.nodes, r)
        has_rational = has_rational or rat
        has_poly = has_poly or poly
        req_nids_by_scope.setdefault(scope, set()).update(seen)
        req_roots_by_scope.setdefault(scope, []).append(r)

    wt_nids_by_scope: dict[tuple[int, ...], set[int]] = {}
    wt_roots_by_scope: dict[tuple[int, ...], list[int]] = {}
    for w_root in prog.weights:
        scope, seen, rat, poly = _cone_info(prog.nodes, w_root, is_weight=True)
        has_rational = has_rational or rat
        has_poly = has_poly or poly
        wt_nids_by_scope.setdefault(scope, set()).update(seen)
        wt_roots_by_scope.setdefault(scope, []).append(w_root)

    all_scopes = set(req_roots_by_scope) | set(wt_roots_by_scope)

    def _make_spec(scope: tuple[int, ...]) -> TreeFactorSpec:
        r_roots = tuple(req_roots_by_scope.get(scope, ()))
        w_roots = tuple(wt_roots_by_scope.get(scope, ()))
        req_checks = tuple(
            (r, tuple(dependency_order(prog.nodes, [r])))
            for r in r_roots
        )
        w_nodes = (
            tuple(dependency_order(prog.nodes, w_roots))
            if w_roots
            else ()
        )
        return TreeFactorSpec(
            scope=scope,
            req_checks=req_checks,
            wt_nodes=w_nodes,
            wt_roots=w_roots,
        )

    const_factor = _make_spec(())
    unary_factors: dict[int, TreeFactorSpec] = {}
    multi_specs: list[TreeFactorSpec] = []
    hyperedges: list[tuple[int, ...]] = []

    for scope in sorted(all_scopes):
        if len(scope) == 0:
            continue
        spec = _make_spec(scope)
        if len(scope) == 1:
            unary_factors[scope[0]] = spec
        else:
            multi_specs.append(spec)
            hyperedges.append(scope)

    output_scope: tuple[int, ...] = ()
    output_nodes: tuple[Node, ...] = ()
    if keep_output and prog.output_nid is not None:
        out_scope, _, _, _ = _cone_info(prog.nodes, prog.output_nid)
        output_scope = out_scope
        output_nodes = tuple(dependency_order(prog.nodes, [prog.output_nid]))
        if len(output_scope) >= 2:
            hyperedges.append(output_scope)

    # Decompose hypergraph into a validated junction forest
    td = decompose_hypergraph(
        choice_nids,
        hyperedges,
        node_bits=node_bits,
        method=method,
        adapter=adapter,
    )

    bag_sets = [set(b) for b in td.bags]
    bag_bits_list = [sum(node_bits[v] for v in b) for b in td.bags]

    # Assign each choice variable to a unique owner bag (smallest bag containing it)
    unary_owner: dict[int, int] = {}
    owned_by_bag: list[list[int]] = [[] for _ in range(len(td.bags))]
    for v in choice_nids:
        best_b: int | None = None
        best_key: tuple[float, int, int] | None = None
        for b_idx, bs in enumerate(bag_sets):
            if v in bs:
                key = (bag_bits_list[b_idx], len(bs), b_idx)
                if best_key is None or key < best_key:
                    best_key = key
                    best_b = b_idx
        assert best_b is not None
        unary_owner[v] = best_b
        owned_by_bag[best_b].append(v)

    # Assign each multi-variable factor spec to the smallest bag containing its scope
    specs_by_bag: list[list[TreeFactorSpec]] = [[] for _ in range(len(td.bags))]
    for spec in multi_specs:
        sset = set(spec.scope)
        best_b = None
        best_key = None
        for b_idx, bs in enumerate(bag_sets):
            if sset <= bs:
                key = (bag_bits_list[b_idx], len(bs), b_idx)
                if best_key is None or key < best_key:
                    best_key = key
                    best_b = b_idx
        assert best_b is not None
        specs_by_bag[best_b].append(spec)

    # Locate an output bag containing `output_scope` (if `keep_output` and non-empty scope)
    output_bag: int | None = None
    if keep_output and prog.output_nid is not None and output_scope:
        oset = set(output_scope)
        best_b = None
        best_key = None
        for b_idx, bs in enumerate(bag_sets):
            if oset <= bs:
                key = (bag_bits_list[b_idx], len(bs), b_idx)
                if best_key is None or key < best_key:
                    best_key = key
                    best_b = b_idx
        assert best_b is not None
        output_bag = best_b

    # Map each bag to its component root
    bag_component: dict[int, int] = {}
    for b_idx in reversed(td.postorder):
        p = td.parent[b_idx]
        bag_component[b_idx] = b_idx if p is None else bag_component[p]

    bags = tuple(
        TreeBag(
            bag_id=i,
            vars=td.bags[i],
            parent=td.parent[i],
            children=td.children[i],
            separator=td.separators[i],
            owned_vars=tuple(owned_by_bag[i]),
            factor_specs=tuple(specs_by_bag[i]),
            bag_bits=bag_bits_list[i],
        )
        for i in range(len(td.bags))
    )

    return TreePlan(
        program_name=prog.name,
        nodes=prog.nodes,
        choice_nids=choice_nids,
        decomposition=td,
        bags=bags,
        unary_owner=unary_owner,
        bag_component=bag_component,
        const_factor=const_factor,
        unary_factors=unary_factors,
        keep_output=keep_output,
        output_nid=prog.output_nid,
        output_structure=prog.output_structure,
        output_scope=output_scope,
        output_nodes=output_nodes,
        output_bag=output_bag,
        has_weights=bool(prog.weights),
        has_rational=has_rational,
        has_poly=has_poly,
        max_possible_paths=max_paths,
        treewidth=td.width,
        peak_bag_bits=td.weighted_width_bits,
        total_work_bits=td.total_work_bits,
        planning_time_s=time.perf_counter() - t0,
        method=td.algorithm,
        preprocess_summary=preprocess_summary,
        preprocess_unsat=preprocess_unsat,
        preprocess_prior_ratio=preprocess_prior_ratio,
    )
