"""ATG-inspired compiler: DCE, abelian coset elimination, geometric sweep, liveness & bypass wires."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from twofoil.abelian import successive_digits
from twofoil.geometry import Point2D, SweepLayout, geometric_sweep_order
from twofoil.ir import Node, TracedProgram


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


def _extract_xor_terms(nodes: Sequence[Node], nid: int) -> tuple[dict[int, int], int] | None:
    """Try to parse `nid` as an affine XOR sum over binary {0,1} unweighted CHOOSE nodes."""
    node = nodes[nid]
    if node.op == "CONST" and isinstance(node.data, int) and node.data in (0, 1):
        return {}, node.data
    if node.op == "CHOOSE":
        dom, wts = node.data
        if wts is None and set(dom) == {0, 1} and len(dom) == 2:
            return {nid: 1}, 0
        return None
    if node.op == "XOR":
        left = _extract_xor_terms(nodes, node.args[0])
        right = _extract_xor_terms(nodes, node.args[1])
        if left is None or right is None:
            return None
        lc, lconst = left
        rc, rconst = right
        merged = dict(lc)
        for k, v in rc.items():
            nv = (merged.get(k, 0) + v) % 2
            if nv == 0:
                merged.pop(k, None)
            else:
                merged[k] = nv
        return merged, (lconst ^ rconst)
    return None


def _extract_mod_linear_terms(
    nodes: Sequence[Node],
    nid: int,
    mod: int,
) -> tuple[dict[int, int], int] | None:
    """Try to parse `nid` as a linear combination mod `mod` of uniform {0..mod-1} CHOOSE nodes."""
    node = nodes[nid]
    if node.op == "CONST" and isinstance(node.data, int):
        return {}, node.data % mod
    if node.op == "CHOOSE":
        dom, wts = node.data
        if wts is None and len(dom) == mod and set(dom) == set(range(mod)):
            return {nid: 1}, 0
        return None
    if node.op == "ADD":
        l = _extract_mod_linear_terms(nodes, node.args[0], mod)
        r = _extract_mod_linear_terms(nodes, node.args[1], mod)
        if l is None or r is None:
            return None
        lc, lconst = l
        rc, rconst = r
        merged = dict(lc)
        for k, v in rc.items():
            nv = (merged.get(k, 0) + v) % mod
            if nv == 0:
                merged.pop(k, None)
            else:
                merged[k] = nv
        return merged, (lconst + rconst) % mod
    if node.op == "SUB":
        l = _extract_mod_linear_terms(nodes, node.args[0], mod)
        r = _extract_mod_linear_terms(nodes, node.args[1], mod)
        if l is None or r is None:
            return None
        lc, lconst = l
        rc, rconst = r
        merged = dict(lc)
        for k, v in rc.items():
            nv = (merged.get(k, 0) - v) % mod
            if nv == 0:
                merged.pop(k, None)
            else:
                merged[k] = nv
        return merged, (lconst - rconst) % mod
    if node.op == "MUL":
        a, b = nodes[node.args[0]], nodes[node.args[1]]
        if a.op == "CONST" and isinstance(a.data, int):
            sub = _extract_mod_linear_terms(nodes, node.args[1], mod)
            if sub is None:
                return None
            c = a.data % mod
            return ({k: (v * c) % mod for k, v in sub[0].items() if (v * c) % mod != 0}, (sub[1] * c) % mod)
        if b.op == "CONST" and isinstance(b.data, int):
            sub = _extract_mod_linear_terms(nodes, node.args[0], mod)
            if sub is None:
                return None
            c = b.data % mod
            return ({k: (v * c) % mod for k, v in sub[0].items() if (v * c) % mod != 0}, (sub[1] * c) % mod)
    if node.op == "MOD":
        rhs = nodes[node.args[1]]
        if rhs.op == "CONST" and rhs.data == mod:
            return _extract_mod_linear_terms(nodes, node.args[0], mod)
    return None


def _is_prime_small(n: int) -> bool:
    if n < 2:
        return False
    d = 2
    while d * d <= n:
        if n % d == 0:
            return False
        d += 1 if d == 2 else 2
    return True


def _apply_abelian_coset_pass(
    prog: TracedProgram,
) -> tuple[list[Node], list[int], tuple[int, ...]]:
    """ATG Appendix A Lemma A.4 pass: eliminate forced variables in linear XOR / mod-p requires."""
    nodes = list(prog.nodes)
    requires = list(prog.requires)

    # Group linear constraints by prime modulus p (p=2 covers XOR constraints).
    eqs_by_mod: dict[int, list[tuple[int, dict[int, int], int]]] = {}
    for r_idx, r_nid in enumerate(requires):
        rnode = nodes[r_nid]
        if rnode.op == "EQ":
            lhs_id, rhs_id = rnode.args
            lhs, rhs = nodes[lhs_id], nodes[rhs_id]
            # Check XOR == const
            if rhs.op == "CONST" and isinstance(rhs.data, int) and rhs.data in (0, 1):
                parsed = _extract_xor_terms(nodes, lhs_id)
                if parsed is not None and len(parsed[0]) >= 2:
                    coeffs, c0 = parsed
                    eqs_by_mod.setdefault(2, []).append((r_idx, coeffs, (rhs.data ^ c0) % 2))
                    continue
            if lhs.op == "CONST" and isinstance(lhs.data, int) and lhs.data in (0, 1):
                parsed = _extract_xor_terms(nodes, rhs_id)
                if parsed is not None and len(parsed[0]) >= 2:
                    coeffs, c0 = parsed
                    eqs_by_mod.setdefault(2, []).append((r_idx, coeffs, (lhs.data ^ c0) % 2))
                    continue
            # Check (linear sum % p) == const for prime p
            for expr_side, const_side in ((lhs, rhs), (rhs, lhs)):
                if (
                    expr_side.op == "MOD"
                    and const_side.op == "CONST"
                    and isinstance(const_side.data, int)
                ):
                    mod_node = nodes[expr_side.args[1]]
                    if mod_node.op == "CONST" and isinstance(mod_node.data, int) and _is_prime_small(mod_node.data):
                        p = mod_node.data
                        if 0 <= const_side.data < p:
                            parsed = _extract_mod_linear_terms(nodes, expr_side.args[0], p)
                            if parsed is not None and len(parsed[0]) >= 2:
                                coeffs, c0 = parsed
                                eqs_by_mod.setdefault(p, []).append(
                                    (r_idx, coeffs, (const_side.data - c0) % p)
                                )
                                break
        elif rnode.op == "XOR":
            # Bare `require(a ^ b ^ c)` means `a ^ b ^ c == 1`
            parsed = _extract_xor_terms(nodes, r_nid)
            if parsed is not None and len(parsed[0]) >= 2:
                coeffs, c0 = parsed
                eqs_by_mod.setdefault(2, []).append((r_idx, coeffs, (1 ^ c0) % 2))

    eliminated: list[int] = []
    consumed_req_indices: set[int] = set()
    used_vars: set[int] = set()

    for p, eq_list in sorted(eqs_by_mod.items()):
        # Only touch variables not already rewritten by another modulus pass
        filtered = [
            (r_idx, coeffs, rhs_val)
            for r_idx, coeffs, rhs_val in eq_list
            if not (set(coeffs.keys()) & used_vars)
        ]
        if not filtered:
            continue
        var_list = sorted({v for _, coeffs, _ in filtered for v in coeffs})
        v2col = {v: i for i, v in enumerate(var_list)}
        h_mat = []
        rhs_vec = []
        for _, coeffs, rhs_val in filtered:
            row = [0] * len(var_list)
            for v, c in coeffs.items():
                row[v2col[v]] = c % p
            h_mat.append(row)
            rhs_vec.append(rhs_val % p)

        spec = successive_digits(h_mat, rhs=rhs_vec, modulus=p)
        if spec.code_size == 0:
            # Inconsistent linear system -> replace first require with False
            false_nid = len(nodes)
            nodes.append(Node(nid=false_nid, op="CONST", args=(), data=False))
            for r_idx, _, _ in filtered:
                consumed_req_indices.add(r_idx)
            requires.append(false_nid)
            continue

        # Rewrite each forced CHOOSE variable into an exact deterministic affine expression
        # of strictly earlier variables in var_list (guaranteeing acyclicity!).
        for col_idx, (mod_p, pred_coeffs, const_rhs) in spec.forced_rules.items():
            target_nid = var_list[col_idx]
            used_vars.add(target_nid)
            eliminated.append(target_nid)
            # Build expression: (const_rhs - sum(c * pred)) % p
            pred_items = tuple((var_list[pc], c % mod_p) for pc, c in sorted(pred_coeffs.items()))
            nodes[target_nid] = Node(
                nid=target_nid,
                op="AFFINE_MOD",
                args=tuple(vn for vn, _ in pred_items),
                data=(mod_p, tuple(c for _, c in pred_items), const_rhs % mod_p),
                name=nodes[target_nid].name,
            )

        for r_idx, _, _ in filtered:
            consumed_req_indices.add(r_idx)

    new_requires = [r for idx, r in enumerate(requires) if idx not in consumed_req_indices]
    return nodes, new_requires, tuple(sorted(eliminated))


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
            dom, _ = node.data
            if not all(isinstance(v, int) and v >= 0 for v in dom):
                return None
            seen.add(nid)
            choice_ids.append(nid)
        else:
            return None

    if len(choice_ids) < 8:
        return None
    return (root_op, output_nid, tuple(choice_ids))


def compile_program(
    prog: TracedProgram,
    *,
    keep_output: bool = True,
    use_abelian_pass: bool = True,
    use_geometric_planner: bool = True,
) -> CompiledPlan:
    """Compile a `TracedProgram` into a liveness-scheduled frontier-DP `CompiledPlan`."""
    if use_abelian_pass:
        nodes, requires, eliminated_abelian = _apply_abelian_coset_pass(prog)
    else:
        nodes = list(prog.nodes)
        requires = list(prog.requires)
        eliminated_abelian = ()

    weights = list(prog.weights)

    # 1. Reachability / Dead-Code Elimination
    roots: set[int] = set(requires) | set(weights)
    if keep_output and prog.output_nid is not None:
        roots.add(prog.output_nid)
    # Always keep any CHOOSE/DECIDE nodes reachable from output if we aren't keeping output?
    # Wait: if a free choice only feeds output (not requires/weights), its multiplicity STILL
    # multiplies `count(prog)`! So we must keep all CHOOSE/DECIDE nodes from the original program
    # unless they are completely dead from BOTH output and constraints.
    all_roots = set(roots)
    if prog.output_nid is not None:
        all_roots.add(prog.output_nid)
    all_roots.update(prog.observations)

    reachable: set[int] = set()
    stack = list(all_roots)
    while stack:
        u = stack.pop()
        if u in reachable:
            continue
        reachable.add(u)
        for a in nodes[u].args:
            if a not in reachable:
                stack.append(a)

    # Nodes actually needed for frontier computation:
    # - Everything reachable from requires/weights
    # - Everything reachable from output_nid if keep_output=True
    # - Any CHOOSE/DECIDE in `reachable` (even if unused by requires, it multiplies path counts!)
    needed: set[int] = set()
    need_stack = list(roots)
    for u in reachable:
        if nodes[u].op in ("CHOOSE", "DECIDE"):
            need_stack.append(u)
    while need_stack:
        u = need_stack.pop()
        if u in needed:
            continue
        needed.add(u)
        for a in nodes[u].args:
            if a not in needed:
                need_stack.append(a)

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

    # 2. Geometric Sweep Planning (ATG Section 2)
    # Build hypergraph over branch_nodes: each require/weight/output connects the
    # branch nodes it depends on (within a small support).
    node_branch_deps: dict[int, set[int]] = {}
    for u in sorted(needed):
        if nodes[u].op in ("CHOOSE", "DECIDE"):
            node_branch_deps[u] = {u}
        else:
            deps: set[int] = set()
            for a in nodes[u].args:
                if a in node_branch_deps:
                    deps |= node_branch_deps[a]
            node_branch_deps[u] = deps

    hyperedges: list[tuple[Sequence[int], float]] = []
    for r in requires:
        deps = sorted(node_branch_deps.get(r, ()))
        if len(deps) >= 2:
            hyperedges.append((deps, 1.0))
    for w in weights:
        deps = sorted(node_branch_deps.get(w, ()))
        if len(deps) >= 2:
            hyperedges.append((deps, 1.0))
    # Also add direct consumer hyperedges for binary/multi-arg ops
    for u in sorted(needed):
        if len(nodes[u].args) >= 2:
            deps = sorted(node_branch_deps.get(u, ()))
            if 2 <= len(deps) <= 12:
                hyperedges.append((deps, 0.5))

    if use_geometric_planner and len(branch_nodes) >= 2 and len(branch_nodes) <= 120:
        sweep: SweepLayout = geometric_sweep_order(branch_nodes, hyperedges)
    else:
        sweep = SweepLayout(
            positions={u: (float(i), 0.0) for i, u in enumerate(branch_nodes)},
            sweep_angle=0.0,
            order=tuple(branch_nodes),
            perimeter_cost=0.0,
            peak_cut_bits=0.0,
        )

    # 3. Eager topological scheduling: try both original trace order and geometric sweep
    # order for CHOOSE/DECIDE priorities, and pick whichever yields lower peak live vars!
    # (If there are DECIDE nodes, preserve original trace order so causal decision order
    #  between chance and decision nodes is respected.)
    orig_priority = {u: i for i, u in enumerate(branch_nodes)}
    geom_priority = {u: i for i, u in enumerate(sweep.order)}

    sched_orig = _build_eager_schedule(nodes, needed, requires, weights, orig_priority)
    if not has_decisions and use_geometric_planner and len(branch_nodes) >= 2:
        sched_geom = _build_eager_schedule(nodes, needed, requires, weights, geom_priority)
        peak_orig = _simulate_peak_live(sched_orig, nodes, prog.output_nid if keep_output else None)
        peak_geom = _simulate_peak_live(sched_geom, nodes, prog.output_nid if keep_output else None)
        schedule = sched_geom if peak_geom < peak_orig else sched_orig
    else:
        schedule = sched_orig

    # 4. Exact Liveness Analysis + Bypass-Wire Detection (ATG Section 17)
    out_keep = prog.output_nid if (keep_output and prog.output_nid in needed) else None
    steps, peak_live, peak_bits, bypass_wires = _compute_liveness_and_bypass(
        schedule, nodes, out_keep
    )

    ntt_fastpath = _detect_ntt_fastpath(nodes, requires, weights, prog.output_nid if keep_output else None)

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
        bypass_wires=tuple(bypass_wires),
        has_decisions=has_decisions,
        max_possible_paths=max_paths,
        ntt_fastpath=ntt_fastpath,
    )


def _build_eager_schedule(
    nodes: Sequence[Node],
    needed: set[int],
    requires: Sequence[int],
    weights: Sequence[int],
    branch_priority: dict[int, int],
) -> list[tuple[str, int]]:
    """Build a valid topological schedule that eagerly fires ops, requires, and weights."""
    indeg: dict[int, int] = {}
    children: dict[int, list[int]] = {u: [] for u in needed}
    for u in needed:
        deps = [a for a in nodes[u].args if a in needed]
        indeg[u] = len(deps)
        for a in deps:
            children[a].append(u)

    req_by_nid: dict[int, int] = {}
    for r in requires:
        if r in needed:
            req_by_nid[r] = req_by_nid.get(r, 0) + 1
    wt_by_nid: dict[int, int] = {}
    for w in weights:
        if w in needed:
            wt_by_nid[w] = wt_by_nid.get(w, 0) + 1

    # Ready sets separated into:
    # - constants / deterministic ops (fire immediately!)
    # - branch nodes (CHOOSE / DECIDE), ordered by priority
    ready_det: list[int] = []
    ready_branch: list[int] = []
    for u in sorted(needed):
        if indeg[u] == 0:
            if nodes[u].op in ("CHOOSE", "DECIDE"):
                ready_branch.append(u)
            else:
                ready_det.append(u)

    schedule: list[tuple[str, int]] = []
    scheduled_count = 0

    def emit_node(u: int) -> None:
        nonlocal scheduled_count
        scheduled_count += 1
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
        for ch in children[u]:
            indeg[ch] -= 1
            if indeg[ch] == 0:
                if nodes[ch].op in ("CHOOSE", "DECIDE"):
                    ready_branch.append(ch)
                else:
                    ready_det.append(ch)

    while ready_det or ready_branch:
        # Always drain deterministic ops & requires first so constraints prune immediately!
        while ready_det:
            # Prefer nodes that directly satisfy a REQUIRE, then smallest nid
            ready_det.sort(key=lambda u: (0 if u in req_by_nid else 1, u))
            emit_node(ready_det.pop(0))
        if ready_branch:
            ready_branch.sort(key=lambda u: (branch_priority.get(u, u), u))
            emit_node(ready_branch.pop(0))

    assert scheduled_count == len(needed), "Cycle detected in traced DAG"
    return schedule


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
) -> tuple[int, int]:
    """Return (peak_live_non_const_vars, total_live_rent) for schedule comparison."""
    last_use: dict[int, int] = {}
    for t, (kind, nid) in enumerate(schedule):
        for r in _step_reads(kind, nid, nodes):
            if nodes[r].op != "CONST":
                last_use[r] = t
    if output_nid is not None and nodes[output_nid].op != "CONST":
        last_use[output_nid] = len(schedule)

    live: set[int] = set()
    peak = 0
    rent = 0
    for t, (kind, nid) in enumerate(schedule):
        w = _step_writes(kind, nid)
        if w is not None and nodes[w].op != "CONST":
            live.add(w)
        if len(live) > peak:
            peak = len(live)
        rent += len(live)
        for v in list(live):
            if last_use.get(v, -1) <= t:
                live.discard(v)
    return peak, rent


def _estimate_node_bits(node: Node) -> float:
    if node.op in ("CHOOSE", "DECIDE"):
        dom = node.data[0]
        return math.log2(max(1, len(dom)))
    if node.op in ("EQ", "NE", "LT", "LE", "GT", "GE", "LAND", "LOR", "LNOT"):
        return 1.0
    return 2.0


def _compute_liveness_and_bypass(
    schedule: Sequence[tuple[str, int]],
    nodes: Sequence[Node],
    output_nid: int | None,
) -> tuple[list[Step], int, float, list[BypassWire]]:
    """Compute exact per-step live sets, drop masks, and Section 17 bypass wires."""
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
        cur_bits = sum(_estimate_node_bits(nodes[v]) for v in after_write)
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
    branch_step_indices = [
        t for t, (kind, _) in enumerate(schedule) if kind in ("CHOOSE", "DECIDE")
    ]
    bypass_wires: list[BypassWire] = []
    for v, t_start in write_step.items():
        r_list = read_steps.get(v, [])
        if not r_list:
            continue
        # Check intervals between consecutive touches [prev_t, next_t]
        touches = [t_start] + sorted(r_list)
        best_gap = (0, 0, 0)  # (skipped_branches, start, end)
        for a, b in zip(touches, touches[1:]):
            skipped = sum(1 for bt in branch_step_indices if a < bt < b)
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
