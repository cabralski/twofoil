"""Frontier-DP / tensor-network execution engine for twofoil."""

from __future__ import annotations

import random
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Sequence

from twofoil.compiler import CompiledPlan, Step, compile_program
from twofoil.ir import Node, TracedProgram
from twofoil.ntt import (
    crt_reconstruct,
    ntt_convolve_many,
    select_ntt_primes,
    xor_convolve_many,
)
from twofoil.semirings import (
    Dual,
    DualSemiring,
    ExactIntSemiring,
    FractionSemiring,
    ModPSemiring,
    Semiring,
)


def _eval_op(node: Node, vals: Sequence[Any]) -> Any:
    op = node.op
    if op == "CONST":
        return node.data
    if op == "ADD":
        return vals[0] + vals[1]
    if op == "SUB":
        return vals[0] - vals[1]
    if op == "MUL":
        return vals[0] * vals[1]
    if op == "FLOORDIV":
        return vals[0] // vals[1]
    if op == "MOD":
        return vals[0] % vals[1]
    if op == "XOR":
        return vals[0] ^ vals[1]
    if op == "BAND":
        return vals[0] & vals[1]
    if op == "BOR":
        return vals[0] | vals[1]
    if op == "LSHIFT":
        return vals[0] << vals[1]
    if op == "RSHIFT":
        return vals[0] >> vals[1]
    if op == "NEG":
        return -vals[0]
    if op == "LNOT":
        return not bool(vals[0])
    if op == "LAND":
        return bool(vals[0]) and bool(vals[1])
    if op == "LOR":
        return bool(vals[0]) or bool(vals[1])
    if op == "EQ":
        return vals[0] == vals[1]
    if op == "NE":
        return vals[0] != vals[1]
    if op == "LT":
        return vals[0] < vals[1]
    if op == "LE":
        return vals[0] <= vals[1]
    if op == "GT":
        return vals[0] > vals[1]
    if op == "GE":
        return vals[0] >= vals[1]
    if op == "WHERE":
        return vals[1] if vals[0] else vals[2]
    if op == "CALL":
        return node.data(*vals)
    if op == "TUPLE":
        return tuple(vals)
    if op == "AFFINE_MOD":
        mod_p, coeffs, const_rhs = node.data
        acc = const_rhs
        for v, c in zip(vals, coeffs):
            acc -= c * v
        return acc % mod_p
    raise ValueError(f"Unsupported IR op: {op}")


def _project(state: tuple[Any, ...], keep_indices: tuple[int, ...]) -> tuple[Any, ...]:
    if len(keep_indices) == len(state):
        return state
    return tuple(state[i] for i in keep_indices)


def _reconstruct_output(struct: Any, value: Any) -> Any:
    if struct is None:
        return None
    tag, payload = struct
    if tag == "EXPR":
        return value
    if tag == "TUPLE":
        return tuple(_reconstruct_output(s, v) for s, v in zip(payload, value))
    if tag == "LIST":
        return [_reconstruct_output(s, v) for s, v in zip(payload, value)]
    return value


def eval_concrete(
    nodes: Sequence[Node],
    output_nid: int | None,
    output_structure: Any,
    choice_values: dict[int, Any],
) -> Any:
    """Evaluate a node DAG on a concrete assignment of all CHOOSE/DECIDE nodes."""
    env: dict[int, Any] = {}
    for node in nodes:
        if node.op in ("CHOOSE", "DECIDE"):
            if node.nid in choice_values:
                env[node.nid] = choice_values[node.nid]
        elif node.op == "CONST":
            env[node.nid] = node.data
        else:
            if all(a in env for a in node.args):
                vals = [env[a] for a in node.args]
                env[node.nid] = _eval_op(node, vals)
    if output_nid is None:
        return None
    return _reconstruct_output(output_structure, env[output_nid])


def run_forward(
    plan: CompiledPlan,
    semiring: Semiring[Any],
    *,
    terminal_weight_fn: Callable[[Any], Any] | None = None,
) -> dict[tuple[Any, ...], Any]:
    """Run the compiled frontier-DP forward pass over `semiring`.

    Returns a dictionary mapping final frontier tuples to accumulated semiring weights.
    If `plan.keep_output` is True and `output_nid` is non-constant, keys are 1-tuples `(out_val,)`.
    If `plan.keep_output` is False, keys are `()`.
    """
    const_vals = {n.nid: n.data for n in plan.nodes if n.op == "CONST"}
    frontier: dict[tuple[Any, ...], Any] = {(): semiring.one}
    add = semiring.add
    mul = semiring.mul
    is_zero = semiring.is_zero
    coerce = semiring.coerce

    for step in plan.steps:
        if not frontier:
            return {}
        kind = step.kind
        node = step.node
        in_index = step.in_index
        keep = step.keep_indices

        if kind == "CONST":
            continue

        if kind in ("CHOOSE", "DECIDE"):
            if kind == "DECIDE":
                raise TypeError("Program contains `decide()` nodes; use `best()` instead.")
            dom, wts = node.data
            if wts is None:
                c_wts = [semiring.one] * len(dom)
            else:
                c_wts = [coerce(w) for w in wts]

            nxt: dict[tuple[Any, ...], Any] = {}
            for state, sw in frontier.items():
                for val, vw in zip(dom, c_wts):
                    if is_zero(vw):
                        continue
                    nw = mul(sw, vw)
                    if is_zero(nw):
                        continue
                    ext = state + (val,)
                    key = _project(ext, keep)
                    prev = nxt.get(key)
                    nxt[key] = nw if prev is None else add(prev, nw)
            frontier = nxt

        elif kind == "OP":
            arg_sources = [
                (True, const_vals[a]) if a in const_vals else (False, in_index[a])
                for a in node.args
            ]
            nxt = {}
            for state, sw in frontier.items():
                vals = [src if is_c else state[src] for is_c, src in arg_sources]
                res = _eval_op(node, vals)
                ext = state + (res,)
                key = _project(ext, keep)
                prev = nxt.get(key)
                nxt[key] = sw if prev is None else add(prev, sw)
            frontier = nxt

        elif kind == "REQUIRE":
            if step.nid in const_vals:
                if not const_vals[step.nid]:
                    return {}
                continue
            idx = in_index[step.nid]
            nxt = {}
            for state, sw in frontier.items():
                if not state[idx]:
                    continue
                key = _project(state, keep)
                prev = nxt.get(key)
                nxt[key] = sw if prev is None else add(prev, sw)
            frontier = nxt

        elif kind == "WEIGHT":
            if step.nid in const_vals:
                cw = coerce(const_vals[step.nid])
                if is_zero(cw):
                    return {}
                frontier = {k: mul(sw, cw) for k, sw in frontier.items()}
                continue
            idx = in_index[step.nid]
            nxt = {}
            for state, sw in frontier.items():
                vw = coerce(state[idx])
                if is_zero(vw):
                    continue
                nw = mul(sw, vw)
                if is_zero(nw):
                    continue
                key = _project(state, keep)
                prev = nxt.get(key)
                nxt[key] = nw if prev is None else add(prev, nw)
            frontier = nxt

    if terminal_weight_fn is not None:
        out_frontier: dict[tuple[Any, ...], Any] = {}
        for k, sw in frontier.items():
            val = const_vals[plan.output_nid] if (plan.output_nid in const_vals) else (k[0] if k else None)
            tw = terminal_weight_fn(val)
            nw = mul(sw, tw)
            if not is_zero(nw):
                prev = out_frontier.get(())
                out_frontier[()] = nw if prev is None else add(prev, nw)
        return out_frontier

    return frontier


def run_ntt_fastpath_dist(plan: CompiledPlan) -> dict[int, int]:
    """Accelerate pure independent additive / XOR sums using NTT / WHT + CRT."""
    assert plan.ntt_fastpath is not None
    kind, _, choice_ids = plan.ntt_fastpath

    arrays: list[list[int]] = []
    max_coeff = 1
    for cid in choice_ids:
        dom, wts = plan.nodes[cid].data
        if wts is not None and not all(isinstance(w, int) and w >= 0 for w in wts):
            raise TypeError("NTT fastpath requires nonnegative integer weights")
        max_v = max(dom)
        arr = [0] * (max_v + 1)
        if wts is None:
            for v in dom:
                arr[v] += 1
            max_coeff *= len(dom)
        else:
            for v, w in zip(dom, wts):
                arr[v] += w
            max_coeff *= max(1, sum(wts))
        arrays.append(arr)

    if kind == "XOR":
        conv = xor_convolve_many(arrays, mod=None)
        return {i: c for i, c in enumerate(conv) if c != 0}

    # Additive convolution via CRT over NTT-friendly primes
    primes = select_ntt_primes(max_coeff)
    moduli = [p for p, _ in primes]
    per_prime = [ntt_convolve_many(arrays, mod=p, root=r) for p, r in primes]
    out_len = len(per_prime[0])
    result: dict[int, int] = {}
    for idx in range(out_len):
        residues = [arr[idx] for arr in per_prime]
        val = crt_reconstruct(residues, moduli, signed=False)
        if val != 0:
            result[idx] = val
    return result


def run_crt_count(plan: CompiledPlan) -> int:
    """Compute exact integer count via CRT over NTT-friendly primes."""
    # If program has non-integer weights, fall back to ExactInt/Fraction directly.
    has_non_int_weight = False
    max_weight_scale = 1
    for node in plan.nodes:
        if node.op == "CHOOSE":
            _, wts = node.data
            if wts is not None:
                if not all(isinstance(w, int) and w >= 0 for w in wts):
                    has_non_int_weight = True
                    break
                max_weight_scale *= max(1, max(wts))
    if has_non_int_weight:
        res = run_forward(plan, ExactIntSemiring())
        return res.get((), 0)

    upper_bound = max(2, plan.max_possible_paths * max_weight_scale)
    primes = select_ntt_primes(upper_bound)
    moduli = [p for p, _ in primes]
    residues: list[int] = []
    for p, _ in primes:
        res = run_forward(plan, ModPSemiring(p))
        residues.append(res.get((), 0))
    return crt_reconstruct(residues, moduli, signed=False)


def run_sample(
    prog: TracedProgram,
    n: int = 1,
    *,
    seed: int | None = None,
) -> list[Any]:
    """Exact independent sampling via forward-backward partition DP.

    Runs the forward pass with `keep_output=False` (keeping frontier width minimal!)
    while recording sparse transitions, computes exact backward partition weights,
    then draws `n` exact independent assignments and evaluates `prog`'s output.
    """
    plan = compile_program(prog, keep_output=False, use_abelian_pass=True)
    if plan.has_decisions:
        raise TypeError("Cannot call `sample()` on a program with `decide()` nodes; use `best()`.")

    const_vals = {nd.nid: nd.data for nd in plan.nodes if nd.op == "CONST"}
    semiring = FractionSemiring()

    # Forward pass recording sparse transitions:
    # transitions[t][state_in] = list of (choice_val_or_None, state_out, edge_weight)
    frontier: dict[tuple[Any, ...], Fraction] = {(): Fraction(1)}
    transitions: list[dict[tuple[Any, ...], list[tuple[Any, tuple[Any, ...], Fraction]]]] = []
    step_choice_nid: list[int | None] = []

    for step in plan.steps:
        kind = step.kind
        node = step.node
        in_index = step.in_index
        keep = step.keep_indices
        trans_t: dict[tuple[Any, ...], list[tuple[Any, tuple[Any, ...], Fraction]]] = {}
        nxt: dict[tuple[Any, ...], Fraction] = {}

        if kind == "CONST":
            for state, sw in frontier.items():
                trans_t[state] = [(None, state, Fraction(1))]
                nxt[state] = sw
            step_choice_nid.append(None)

        elif kind == "CHOOSE":
            dom, wts = node.data
            c_wts = [Fraction(1)] * len(dom) if wts is None else [semiring.coerce(w) for w in wts]
            for state, sw in frontier.items():
                edges: list[tuple[Any, tuple[Any, ...], Fraction]] = []
                for val, vw in zip(dom, c_wts):
                    if vw <= 0:
                        continue
                    ext = state + (val,)
                    key = _project(ext, keep)
                    edges.append((val, key, vw))
                    nxt[key] = nxt.get(key, Fraction(0)) + sw * vw
                if edges:
                    trans_t[state] = edges
            step_choice_nid.append(step.nid)

        elif kind == "OP":
            arg_sources = [
                (True, const_vals[a]) if a in const_vals else (False, in_index[a])
                for a in node.args
            ]
            for state, sw in frontier.items():
                vals = [src if is_c else state[src] for is_c, src in arg_sources]
                res = _eval_op(node, vals)
                ext = state + (res,)
                key = _project(ext, keep)
                trans_t[state] = [(res, key, Fraction(1))]
                nxt[key] = nxt.get(key, Fraction(0)) + sw
            step_choice_nid.append(step.nid if node.op == "AFFINE_MOD" else None)

        elif kind == "REQUIRE":
            if step.nid in const_vals:
                if const_vals[step.nid]:
                    for state, sw in frontier.items():
                        trans_t[state] = [(None, state, Fraction(1))]
                        nxt[state] = sw
            else:
                idx = in_index[step.nid]
                for state, sw in frontier.items():
                    if not state[idx]:
                        continue
                    key = _project(state, keep)
                    trans_t[state] = [(None, key, Fraction(1))]
                    nxt[key] = nxt.get(key, Fraction(0)) + sw
            step_choice_nid.append(None)

        elif kind == "WEIGHT":
            if step.nid in const_vals:
                cw = semiring.coerce(const_vals[step.nid])
                if cw > 0:
                    for state, sw in frontier.items():
                        trans_t[state] = [(None, state, cw)]
                        nxt[state] = sw * cw
            else:
                idx = in_index[step.nid]
                for state, sw in frontier.items():
                    vw = semiring.coerce(state[idx])
                    if vw <= 0:
                        continue
                    key = _project(state, keep)
                    trans_t[state] = [(None, key, vw)]
                    nxt[key] = nxt.get(key, Fraction(0)) + sw * vw
            step_choice_nid.append(None)

        transitions.append(trans_t)
        frontier = nxt
        if not frontier:
            raise ValueError("Cannot sample from a program with zero valid paths (unsatisfiable constraints).")

    # Backward pass: exact partition weight Z_back[t][state] of all valid completions
    num_steps = len(plan.steps)
    z_back: list[dict[tuple[Any, ...], Fraction]] = [{} for _ in range(num_steps + 1)]
    for end_state in frontier:
        z_back[num_steps][end_state] = Fraction(1)

    for t in range(num_steps - 1, -1, -1):
        zb_next = z_back[t + 1]
        zb_cur: dict[tuple[Any, ...], Fraction] = {}
        for state, edges in transitions[t].items():
            total = Fraction(0)
            for _, nxt_state, ew in edges:
                rem = zb_next.get(nxt_state)
                if rem:
                    total += ew * rem
            if total > 0:
                zb_cur[state] = total
        z_back[t] = zb_cur

    if z_back[0].get((), Fraction(0)) <= 0:
        raise ValueError("Cannot sample from a program with zero valid paths.")

    # Forward exact sampling pass
    rng = random.Random(seed)
    samples: list[Any] = []
    for _ in range(n):
        state: tuple[Any, ...] = ()
        assignment: dict[int, Any] = {}
        for t in range(num_steps):
            edges = transitions[t][state]
            zb_next = z_back[t + 1]
            if len(edges) == 1:
                cval, nxt_state, _ = edges[0]
            else:
                # Exact weighted draw proportional to ew * Z_back[t+1][nxt_state]
                valid_edges = [
                    (cval, nxt_state, ew * zb_next[nxt_state])
                    for cval, nxt_state, ew in edges
                    if nxt_state in zb_next
                ]
                tot = sum((w for _, _, w in valid_edges), Fraction(0))
                u = Fraction(rng.getrandbits(64), 1 << 64) * tot
                acc = Fraction(0)
                cval, nxt_state = valid_edges[-1][0], valid_edges[-1][1]
                for cv, ns, w in valid_edges:
                    acc += w
                    if u < acc:
                        cval, nxt_state = cv, ns
                        break
            cid = step_choice_nid[t]
            if cid is not None:
                assignment[cid] = cval
            state = nxt_state
        samples.append(eval_concrete(plan.nodes, prog.output_nid, prog.output_structure, assignment))
    return samples


@dataclass(frozen=True)
class BestResult:
    """Result of exact Tropical / Expectimax optimization via `best()`."""

    value: float | Fraction
    decisions: dict[str, Any]
    output: Any


def run_expectimax(prog: TracedProgram) -> BestResult:
    """Exact backward Bellman DP mixing `choose` (expectation) and `decide` (max/min)."""
    plan = compile_program(prog, keep_output=True, use_abelian_pass=False, use_geometric_planner=False)
    const_vals = {nd.nid: nd.data for nd in plan.nodes if nd.op == "CONST"}

    # Forward reachability pass to enumerate reachable frontier states and transitions
    # transitions[t][state_in] = list of (action_or_val, state_out, prob_weight)
    reachable: set[tuple[Any, ...]] = {()}
    transitions: list[dict[tuple[Any, ...], list[tuple[Any, tuple[Any, ...], Fraction]]]] = []

    for step in plan.steps:
        kind = step.kind
        node = step.node
        in_index = step.in_index
        keep = step.keep_indices
        trans_t: dict[tuple[Any, ...], list[tuple[Any, tuple[Any, ...], Fraction]]] = {}
        nxt: set[tuple[Any, ...]] = set()

        if kind == "CONST":
            for state in reachable:
                trans_t[state] = [(None, state, Fraction(1))]
                nxt.add(state)

        elif kind == "CHOOSE":
            dom, wts = node.data
            if wts is None:
                probs = [Fraction(1, len(dom))] * len(dom)
            else:
                f_wts = [Fraction(str(w)) if isinstance(w, float) else Fraction(w) for w in wts]
                tot = sum(f_wts)
                probs = [w / tot for w in f_wts]
            for state in reachable:
                edges = []
                for val, p in zip(dom, probs):
                    if p == 0:
                        continue
                    key = _project(state + (val,), keep)
                    edges.append((val, key, p))
                    nxt.add(key)
                if edges:
                    trans_t[state] = edges

        elif kind == "DECIDE":
            dom, _mode = node.data
            for state in reachable:
                edges = []
                for val in dom:
                    key = _project(state + (val,), keep)
                    edges.append((val, key, Fraction(1)))
                    nxt.add(key)
                trans_t[state] = edges

        elif kind == "OP":
            arg_sources = [
                (True, const_vals[a]) if a in const_vals else (False, in_index[a])
                for a in node.args
            ]
            for state in reachable:
                vals = [src if is_c else state[src] for is_c, src in arg_sources]
                res = _eval_op(node, vals)
                key = _project(state + (res,), keep)
                trans_t[state] = [(None, key, Fraction(1))]
                nxt.add(key)

        elif kind == "REQUIRE":
            if step.nid in const_vals:
                if const_vals[step.nid]:
                    for state in reachable:
                        trans_t[state] = [(None, state, Fraction(1))]
                        nxt.add(state)
            else:
                idx = in_index[step.nid]
                for state in reachable:
                    if not state[idx]:
                        continue
                    key = _project(state, keep)
                    trans_t[state] = [(None, key, Fraction(1))]
                    nxt.add(key)

        elif kind == "WEIGHT":
            # Additive/multiplicative step bonus if present (treated as multiplicative factor)
            if step.nid in const_vals:
                cw = Fraction(str(const_vals[step.nid])) if isinstance(const_vals[step.nid], float) else Fraction(const_vals[step.nid])
                for state in reachable:
                    trans_t[state] = [(None, state, cw)]
                    nxt.add(state)
            else:
                idx = in_index[step.nid]
                for state in reachable:
                    raw = state[idx]
                    cw = Fraction(str(raw)) if isinstance(raw, float) else Fraction(raw)
                    key = _project(state, keep)
                    trans_t[state] = [(None, key, cw)]
                    nxt.add(key)

        transitions.append(trans_t)
        reachable = nxt
        if not reachable:
            raise ValueError("No feasible paths satisfy `require(...)` constraints.")

    # Backward Bellman backup
    num_steps = len(plan.steps)
    val_table: list[dict[tuple[Any, ...], Fraction]] = [{} for _ in range(num_steps + 1)]
    policy_table: list[dict[tuple[Any, ...], tuple[Any, tuple[Any, ...]]]] = [
        {} for _ in range(num_steps)
    ]

    for end_state in reachable:
        if plan.output_nid is None:
            v_end = Fraction(0)
        elif plan.output_nid in const_vals:
            raw = const_vals[plan.output_nid]
            v_end = Fraction(str(raw)) if isinstance(raw, float) else Fraction(raw)
        else:
            raw = end_state[0]
            v_end = Fraction(str(raw)) if isinstance(raw, float) else Fraction(raw)
        val_table[num_steps][end_state] = v_end

    for t in range(num_steps - 1, -1, -1):
        step = plan.steps[t]
        v_next = val_table[t + 1]
        v_cur: dict[tuple[Any, ...], Fraction] = {}

        if step.kind == "DECIDE":
            _, mode = step.node.data
            is_max = mode == "max"
            for state, edges in transitions[t].items():
                best_v: Fraction | None = None
                best_choice: tuple[Any, tuple[Any, ...]] | None = None
                for act, ns, _ in edges:
                    if ns not in v_next:
                        continue
                    cand = v_next[ns]
                    if best_v is None or (cand > best_v if is_max else cand < best_v):
                        best_v = cand
                        best_choice = (act, ns)
                if best_v is not None and best_choice is not None:
                    v_cur[state] = best_v
                    policy_table[t][state] = best_choice
        elif step.kind == "CHOOSE":
            for state, edges in transitions[t].items():
                # Conditional expectation over valid branches (or 0 if dead)
                acc = Fraction(0)
                valid_prob = Fraction(0)
                for _, ns, prob in edges:
                    if ns in v_next:
                        acc += prob * v_next[ns]
                        valid_prob += prob
                if valid_prob > 0:
                    v_cur[state] = acc / valid_prob
        else:
            for state, edges in transitions[t].items():
                for _, ns, mult in edges:
                    if ns in v_next:
                        v_cur[state] = mult * v_next[ns]
                        break
        val_table[t] = v_cur

    if () not in val_table[0]:
        raise ValueError("No feasible strategy satisfies all `require(...)` constraints.")

    # Extract concrete decisions along an optimal trajectory (pure deterministic decisions
    # are unambiguous; for chance nodes we record the first valid branch as an example witness).
    decisions: dict[str, Any] = {}
    state: tuple[Any, ...] = ()
    for t, step in enumerate(plan.steps):
        if step.kind == "DECIDE":
            act, ns = policy_table[t][state]
            label = step.node.name or f"decide_{step.nid}"
            decisions[label] = act
            state = ns
        else:
            edges = transitions[t].get(state, [])
            for _, ns, _ in edges:
                if ns in val_table[t + 1]:
                    state = ns
                    break

    opt_val = val_table[0][()]
    out_val = (
        None
        if plan.output_nid is None
        else (
            const_vals[plan.output_nid]
            if plan.output_nid in const_vals
            else _reconstruct_output(plan.output_structure, state[0] if state else None)
        )
    )
    return BestResult(value=opt_val, decisions=decisions, output=out_val)
