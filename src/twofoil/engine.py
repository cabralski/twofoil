"""Frontier-DP / tensor-network execution engine for twofoil."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from twofoil.compiler import (
    BypassWire,
    CompiledPlan,
    Step,
    compile_program,
    dependency_order,
)
from twofoil.ir import Node, TracedProgram
from twofoil.ntt import (
    crt_reconstruct,
    ntt_convolve_many,
    select_ntt_primes,
    xor_convolve_many,
)
from twofoil.semirings import (
    ExactIntSemiring,
    FractionSemiring,
    ModPSemiring,
    ProbabilitySemiring,
    Semiring,
)

DEFAULT_MAX_FRONTIER_STATES = 2_000_000


class FrontierTooWideError(RuntimeError):
    """Raised when a frontier-DP plan or live frontier exceeds the configured budget."""

    def __init__(
        self,
        message: str,
        *,
        program_name: str,
        query: str | None = None,
        estimated_cut_bits: float = 0.0,
        unconstrained_cut_bits: float = 0.0,
        perimeter_lower_bound: float = 0.0,
        peak_live_vars: int = 0,
        bottleneck_vars: tuple[str, ...] = (),
        actual_frontier_states: int | None = None,
        max_frontier_states: int | None = None,
        max_cut_bits: float | None = None,
        step_index: int | None = None,
    ) -> None:
        super().__init__(message)
        self.program_name = program_name
        self.query = query
        self.estimated_cut_bits = estimated_cut_bits
        self.unconstrained_cut_bits = unconstrained_cut_bits
        self.perimeter_lower_bound = perimeter_lower_bound
        self.peak_live_vars = peak_live_vars
        self.bottleneck_vars = bottleneck_vars
        self.actual_frontier_states = actual_frontier_states
        self.max_frontier_states = max_frontier_states
        self.max_cut_bits = max_cut_bits
        self.step_index = step_index


def resolve_frontier_limit(
    plan: CompiledPlan,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
) -> int | None:
    """Validate and combine explicit state-count and memory-MB frontier guards."""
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
        mem_cap = plan.estimate_states_for_memory(float(memory_budget_mb))
    if max_frontier_states is None:
        return mem_cap
    if mem_cap is None:
        return max_frontier_states
    return min(max_frontier_states, mem_cap)


def _format_frontier_error(
    plan: CompiledPlan,
    *,
    query: str | None = None,
    actual_frontier_states: int | None = None,
    max_frontier_states: int | None = None,
    max_cut_bits: float | None = None,
    step_index: int | None = None,
    step_live_vars: tuple[str, ...] | None = None,
) -> FrontierTooWideError:
    bottlenecks = step_live_vars if step_live_vars else plan.peak_bottleneck_vars(limit=8)
    all_bottlenecks = plan.peak_bottleneck_vars()
    header = f"{query}({plan.program_name})" if query else plan.program_name
    parts: list[str] = []
    if actual_frontier_states is not None and max_frontier_states is not None:
        loc = f" at step {step_index}/{len(plan.steps)}" if step_index is not None else ""
        parts.append(
            f"Frontier for {header} exceeded max_frontier_states={max_frontier_states:,}"
            f" (reached {actual_frontier_states:,} states{loc})."
        )
    elif max_cut_bits is not None and plan.peak_cut_bits > max_cut_bits:
        parts.append(
            f"Pre-flight cut guard for {header}: estimated peak cut width "
            f"{plan.peak_cut_bits:.1f} bits (~2^{plan.peak_cut_bits:.1f} states) "
            f"exceeds max_cut_bits={max_cut_bits:.1f}."
        )
    else:
        parts.append(
            f"Pre-flight frontier guard for {header}: proven unconstrained cut width "
            f"{plan.unconstrained_cut_bits:.1f} bits (>= 2^{plan.unconstrained_cut_bits:.1f} states) "
            f"exceeds max_frontier_states={max_frontier_states:,}."
        )
    metrics = (
        f"Peak live variables: {plan.peak_live_vars} "
        f"(estimated width {plan.peak_cut_bits:.1f} bits"
    )
    if plan.perimeter_lower_bound > 0:
        metrics += f", ATG perimeter bound {plan.perimeter_lower_bound:.1f} bits"
    metrics += ")."
    parts.append(metrics)
    if bottlenecks:
        suffix = " …" if (not step_live_vars and len(all_bottlenecks) > len(bottlenecks)) else ""
        parts.append("Bottleneck variables: " + ", ".join(bottlenecks) + suffix + ".")
    parts.append(
        "Inspect with tw.explain(), use tw.solve()/tw.solutions() for DFS feasibility search, "
        "or pass a larger max_frontier_states (or max_frontier_states=None to disable the guard)."
    )
    return FrontierTooWideError(
        " ".join(parts),
        program_name=plan.program_name,
        query=query,
        estimated_cut_bits=plan.peak_cut_bits,
        unconstrained_cut_bits=plan.unconstrained_cut_bits,
        perimeter_lower_bound=plan.perimeter_lower_bound,
        peak_live_vars=plan.peak_live_vars,
        bottleneck_vars=bottlenecks,
        actual_frontier_states=actual_frontier_states,
        max_frontier_states=max_frontier_states,
        max_cut_bits=max_cut_bits,
        step_index=step_index,
    )


def check_plan_budget(
    plan: CompiledPlan,
    *,
    query: str | None = None,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> int | None:
    """Validate and enforce pre-flight frontier guards; return runtime state cap."""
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
        if plan.peak_cut_bits > max_cut_bits:
            raise _format_frontier_error(
                plan,
                query=query,
                max_frontier_states=limit,
                max_cut_bits=float(max_cut_bits),
            )
    if limit is not None and plan.unconstrained_cut_bits > math.log2(limit) + 1e-9:
        raise _format_frontier_error(
            plan,
            query=query,
            max_frontier_states=limit,
        )
    return limit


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
    if op == "PRIOR":
        return node.data[vals[0]]
    if op == "AFFINE_XOR":
        result = node.data
        for v in vals:
            result ^= v
        return result
    if op in ("AFFINE_MOD", "AFFINE_BIT"):
        mod_p, coeffs, const_rhs = node.data
        acc = const_rhs
        for v, c in zip(vals, coeffs):
            acc -= c * v
        residue = acc % mod_p
        return residue if op == "AFFINE_MOD" else residue // (mod_p // 2)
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


@dataclass(frozen=True)
class _BypassPhase:
    """Compiled contiguous sub-phase factoring untouched bypass wires out of inner transitions."""

    start: int
    end: int
    bypass_vars: tuple[int, ...]
    bypass_in_indices: tuple[int, ...]
    active_in_indices: tuple[int, ...]
    merge_mode: str  # "prefix", "suffix", "general"
    merge_sources: tuple[tuple[bool, int], ...]
    inner_ops: tuple[tuple[int, Step] | "_BypassPhase", ...]


def _strip_step(step: Step, stripped: frozenset[int], const_nids: set[int]) -> Step:
    if not stripped:
        return step
    live_in = tuple(v for v in step.live_in if v not in stripped)
    live_out = tuple(v for v in step.live_out if v not in stripped)
    in_index = {v: i for i, v in enumerate(live_in)}
    if step.kind in ("REQUIRE", "WEIGHT", "CONST"):
        after_write = live_in
    elif step.nid not in const_nids and step.nid not in in_index:
        after_write = live_in + (step.nid,)
    else:
        after_write = live_in
    pos_after = {v: i for i, v in enumerate(after_write)}
    keep_indices = tuple(pos_after[v] for v in live_out)
    return Step(
        kind=step.kind,
        nid=step.nid,
        node=step.node,
        live_in=live_in,
        live_out=live_out,
        drop_after=step.drop_after,
        in_index=in_index,
        keep_indices=keep_indices,
    )


def _build_phase_ops(
    steps: tuple[Step, ...],
    bypass_wires: tuple[BypassWire, ...],
    lo: int,
    hi: int,
    stripped: frozenset[int],
    branch_prefix: list[int],
    const_nids: set[int],
) -> tuple[tuple[int, Step] | _BypassPhase, ...]:
    """Recursively decompose `steps[lo:hi]` into plain steps and nested bypass phases."""
    # Only consider unstripped wires strictly contained within [lo, hi) so staggered
    # sliding-window wires (e.g. 2D grid columns) are not shattered into deep fragments.
    candidates: list[tuple[BypassWire, int, int]] = []
    for bw in bypass_wires:
        if bw.nid in stripped:
            continue
        s = bw.start_step + 1
        e = bw.end_step
        if s < lo or e > hi or s >= e:
            continue
        if branch_prefix[e] - branch_prefix[s] < 2:
            continue
        if bw.nid in steps[s].live_in and bw.nid in steps[e - 1].live_out:
            candidates.append((bw, s, e))

    if not candidates:
        return tuple((t, _strip_step(steps[t], stripped, const_nids)) for t in range(lo, hi))

    by_start: dict[int, list[tuple[BypassWire, int]]] = {}
    for bw, s, e in candidates:
        by_start.setdefault(s, []).append((bw, e))

    ops: list[tuple[int, Step] | _BypassPhase] = []
    t = lo
    while t < hi:
        starting = by_start.get(t)
        if not starting:
            ops.append((t, _strip_step(steps[t], stripped, const_nids)))
            t += 1
            continue
        best_e = max(e for _, e in starting)
        covering = [bw for bw, s, e in candidates if s <= t and e >= best_e]
        phase_bypass_set = frozenset(bw.nid for bw in covering)
        outer_live_in = tuple(v for v in steps[t].live_in if v not in stripped)
        outer_live_out = tuple(v for v in steps[best_e - 1].live_out if v not in stripped)
        bypass_vars = tuple(v for v in outer_live_in if v in phase_bypass_set)
        if not bypass_vars or not all(v in outer_live_out for v in bypass_vars):
            ops.append((t, _strip_step(steps[t], stripped, const_nids)))
            t += 1
            continue
        bypass_in_indices = tuple(i for i, v in enumerate(outer_live_in) if v in phase_bypass_set)
        active_in_indices = tuple(i for i, v in enumerate(outer_live_in) if v not in phase_bypass_set)
        active_live_out = tuple(v for v in outer_live_out if v not in phase_bypass_set)
        if outer_live_out == bypass_vars + active_live_out:
            merge_mode = "prefix"
            merge_sources: tuple[tuple[bool, int], ...] = ()
        elif outer_live_out == active_live_out + bypass_vars:
            merge_mode = "suffix"
            merge_sources = ()
        else:
            b_pos = {v: i for i, v in enumerate(bypass_vars)}
            a_pos = {v: i for i, v in enumerate(active_live_out)}
            merge_mode = "general"
            merge_sources = tuple(
                (True, b_pos[v]) if v in b_pos else (False, a_pos[v])
                for v in outer_live_out
            )
        inner_ops = _build_phase_ops(
            steps,
            bypass_wires,
            t,
            best_e,
            stripped | phase_bypass_set,
            branch_prefix,
            const_nids,
        )
        ops.append(
            _BypassPhase(
                start=t,
                end=best_e,
                bypass_vars=bypass_vars,
                bypass_in_indices=bypass_in_indices,
                active_in_indices=active_in_indices,
                merge_mode=merge_mode,
                merge_sources=merge_sources,
                inner_ops=inner_ops,
            )
        )
        t = best_e
    return tuple(ops)


def _merge_bypass_key(
    b_key: tuple[Any, ...],
    a_out: tuple[Any, ...],
    phase: _BypassPhase,
) -> tuple[Any, ...]:
    mode = phase.merge_mode
    if mode == "prefix":
        return b_key + a_out
    if mode == "suffix":
        return a_out + b_key
    return tuple(b_key[idx] if is_b else a_out[idx] for is_b, idx in phase.merge_sources)


def _normalize_active_frontier(
    active: dict[tuple[Any, ...], Any],
    semiring: Semiring[Any],
) -> tuple[Any, tuple[tuple[tuple[Any, ...], Any], ...]]:
    """Factor out a scalar `c` so `active == c * normalized` for phase memoization."""
    if len(active) == 1:
        (k, w), = active.items()
        return w, ((k, semiring.one),)
    try:
        items = tuple(sorted(active.items()))
    except TypeError:
        items = tuple(active.items())
    if isinstance(semiring, ExactIntSemiring):
        g = math.gcd(*(w for _, w in items))
        if g > 1:
            return g, tuple((k, w // g) for k, w in items)
        return 1, items
    if isinstance(semiring, (FractionSemiring, ProbabilitySemiring)):
        c = items[0][1]
        if c != 1:
            return c, tuple((k, w / c) for k, w in items)
        return c, items
    if isinstance(semiring, ModPSemiring):
        c = items[0][1]
        mod = semiring.mod
        if c != 1 and math.gcd(c, mod) == 1:
            inv = pow(c, -1, mod)
            return c, tuple((k, (w * inv) % mod) for k, w in items)
        return 1, items
    return semiring.one, items


def _step_live_labels(plan: CompiledPlan, step: Step) -> tuple[str, ...]:
    writes = step.kind in ("CHOOSE", "DECIDE", "OP")
    nids = step.live_in + ((step.nid,) if writes and step.nid not in step.in_index else ())
    return tuple(
        plan.nodes[i].name or f"{plan.nodes[i].op.lower()}#{i}"
        for i in nids[:8]
    )


def _exec_single_step(
    step_idx: int,
    step: Step,
    frontier: dict[tuple[Any, ...], Any],
    semiring: Semiring[Any],
    const_vals: dict[int, Any],
    plan: CompiledPlan,
    query: str | None,
    max_frontier_states: int | None,
) -> dict[tuple[Any, ...], Any]:
    kind = step.kind
    if kind == "CONST":
        return frontier

    node = step.node
    in_index = step.in_index
    keep = step.keep_indices
    add = semiring.add
    mul = semiring.mul
    is_zero = semiring.is_zero
    coerce = semiring.coerce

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
                if max_frontier_states is not None and len(nxt) > max_frontier_states:
                    raise _format_frontier_error(
                        plan,
                        query=query,
                        actual_frontier_states=len(nxt),
                        max_frontier_states=max_frontier_states,
                        step_index=step_idx,
                        step_live_vars=_step_live_labels(plan, plan.steps[step_idx]),
                    )
        return nxt

    if kind == "OP":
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
            if max_frontier_states is not None and len(nxt) > max_frontier_states:
                raise _format_frontier_error(
                    plan,
                    query=query,
                    actual_frontier_states=len(nxt),
                    max_frontier_states=max_frontier_states,
                    step_index=step_idx,
                    step_live_vars=_step_live_labels(plan, plan.steps[step_idx]),
                )
        return nxt

    if kind == "REQUIRE":
        if step.nid in const_vals:
            return frontier if const_vals[step.nid] else {}
        idx = in_index[step.nid]
        nxt = {}
        for state, sw in frontier.items():
            if not state[idx]:
                continue
            key = _project(state, keep)
            prev = nxt.get(key)
            nxt[key] = sw if prev is None else add(prev, sw)
        return nxt

    if kind == "WEIGHT":
        if step.nid in const_vals:
            cw = coerce(const_vals[step.nid])
            if is_zero(cw):
                return {}
            return {k: mul(sw, cw) for k, sw in frontier.items()}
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
        return nxt

    raise ValueError(f"Unsupported step kind: {kind}")


def _exec_ops(
    ops: tuple[tuple[int, Step] | _BypassPhase, ...],
    frontier: dict[tuple[Any, ...], Any],
    semiring: Semiring[Any],
    const_vals: dict[int, Any],
    plan: CompiledPlan,
    query: str | None,
    max_frontier_states: int | None,
) -> dict[tuple[Any, ...], Any]:
    for item in ops:
        if not frontier:
            return {}
        if isinstance(item, _BypassPhase):
            frontier = _exec_bypass_phase(
                item, frontier, semiring, const_vals, plan, query, max_frontier_states
            )
        else:
            step_idx, step = item
            frontier = _exec_single_step(
                step_idx, step, frontier, semiring, const_vals, plan, query, max_frontier_states
            )
    return frontier


def _exec_bypass_phase(
    phase: _BypassPhase,
    frontier: dict[tuple[Any, ...], Any],
    semiring: Semiring[Any],
    const_vals: dict[int, Any],
    plan: CompiledPlan,
    query: str | None,
    max_frontier_states: int | None,
) -> dict[tuple[Any, ...], Any]:
    """Execute a bypass phase as `I_B (x) M_P`, memoizing identical active boundaries."""
    add = semiring.add
    mul = semiring.mul
    is_zero = semiring.is_zero
    if is_zero(semiring.one):
        return {}

    # Fast path: no active variables enter the phase, so the inner sub-frontier
    # runs exactly ONCE regardless of how many bypass states exist!
    if not phase.active_in_indices:
        if len(frontier) == 1:
            (b_key, sw), = frontier.items()
            if is_zero(sw):
                return {}
            inner_out = _exec_ops(
                phase.inner_ops, {(): sw}, semiring, const_vals, plan, query, max_frontier_states
            )
            if not inner_out:
                return {}
            return {
                _merge_bypass_key(b_key, a_out, phase): w_trans
                for a_out, w_trans in inner_out.items()
                if not is_zero(w_trans)
            }
        inner_out = _exec_ops(
            phase.inner_ops, {(): semiring.one}, semiring, const_vals, plan, query, max_frontier_states
        )
        if not inner_out:
            return {}
        nxt: dict[tuple[Any, ...], Any] = {}
        for b_key, sw in frontier.items():
            if is_zero(sw):
                continue
            for a_out, w_trans in inner_out.items():
                nw = mul(sw, w_trans)
                if is_zero(nw):
                    continue
                out_key = _merge_bypass_key(b_key, a_out, phase)
                prev = nxt.get(out_key)
                nxt[out_key] = nw if prev is None else add(prev, nw)
                if max_frontier_states is not None and len(nxt) > max_frontier_states:
                    raise _format_frontier_error(
                        plan,
                        query=query,
                        actual_frontier_states=len(nxt),
                        max_frontier_states=max_frontier_states,
                        step_index=phase.end - 1,
                        step_live_vars=_step_live_labels(plan, plan.steps[phase.end - 1]),
                    )
        return nxt

    # General path: factor outer frontier into nested table by_b[b_key][a_in] = w.
    if len(frontier) == 1:
        (state, sw), = frontier.items()
        if is_zero(sw):
            return {}
        b_key = tuple(state[i] for i in phase.bypass_in_indices)
        a_in = tuple(state[i] for i in phase.active_in_indices)
        inner_out = _exec_ops(
            phase.inner_ops, {a_in: sw}, semiring, const_vals, plan, query, max_frontier_states
        )
        if not inner_out:
            return {}
        return {
            _merge_bypass_key(b_key, a_out, phase): w_trans
            for a_out, w_trans in inner_out.items()
            if not is_zero(w_trans)
        }

    by_b: dict[tuple[Any, ...], dict[tuple[Any, ...], Any]] = {}
    distinct_a: set[tuple[Any, ...]] = set()
    b_idx = phase.bypass_in_indices
    a_idx = phase.active_in_indices
    for state, sw in frontier.items():
        if is_zero(sw):
            continue
        b_key = tuple(state[i] for i in b_idx)
        a_in = tuple(state[i] for i in a_idx)
        distinct_a.add(a_in)
        bucket = by_b.get(b_key)
        if bucket is None:
            by_b[b_key] = {a_in: sw}
        else:
            prev = bucket.get(a_in)
            bucket[a_in] = sw if prev is None else add(prev, sw)

    if not by_b:
        return {}

    if len(by_b) == 1:
        (b_key, active), = by_b.items()
        inner_out = _exec_ops(
            phase.inner_ops, active, semiring, const_vals, plan, query, max_frontier_states
        )
        if not inner_out:
            return {}
        return {
            _merge_bypass_key(b_key, a_out, phase): w_trans
            for a_out, w_trans in inner_out.items()
            if not is_zero(w_trans)
        }

    norm_groups: dict[
        tuple[tuple[tuple[Any, ...], Any], ...],
        list[tuple[tuple[Any, ...], Any]],
    ] = {}
    use_basis = False
    for b_key, active in by_b.items():
        scale, norm_key = _normalize_active_frontier(active, semiring)
        norm_groups.setdefault(norm_key, []).append((b_key, scale))
        if len(norm_groups) > len(distinct_a):
            use_basis = True
            break

    nxt = {}
    if not use_basis:
        # Memoized nested active execution: run inner phase once per distinct
        # normalized active boundary across all bypass keys.
        for norm_key, b_entries in norm_groups.items():
            inner_out = _exec_ops(
                phase.inner_ops, dict(norm_key), semiring, const_vals, plan, query, max_frontier_states
            )
            if not inner_out:
                continue
            for b_key, scale in b_entries:
                for a_out, w_trans in inner_out.items():
                    nw = mul(scale, w_trans)
                    if is_zero(nw):
                        continue
                    out_key = _merge_bypass_key(b_key, a_out, phase)
                    prev = nxt.get(out_key)
                    nxt[out_key] = nw if prev is None else add(prev, nw)
                    if max_frontier_states is not None and len(nxt) > max_frontier_states:
                        raise _format_frontier_error(
                            plan,
                            query=query,
                            actual_frontier_states=len(nxt),
                            max_frontier_states=max_frontier_states,
                            step_index=phase.end - 1,
                            step_live_vars=_step_live_labels(plan, plan.steps[phase.end - 1]),
                        )
    else:
        # Basis decomposition over active boundary states when |A_in| < |norm_groups|.
        basis_out: dict[tuple[Any, ...], dict[tuple[Any, ...], Any]] = {}
        for a_in in distinct_a:
            basis_out[a_in] = _exec_ops(
                phase.inner_ops, {a_in: semiring.one}, semiring, const_vals, plan, query, max_frontier_states
            )
        for b_key, active in by_b.items():
            for a_in, w_in in active.items():
                out_dist = basis_out[a_in]
                if not out_dist:
                    continue
                for a_out, w_trans in out_dist.items():
                    nw = mul(w_in, w_trans)
                    if is_zero(nw):
                        continue
                    out_key = _merge_bypass_key(b_key, a_out, phase)
                    prev = nxt.get(out_key)
                    nxt[out_key] = nw if prev is None else add(prev, nw)
                    if max_frontier_states is not None and len(nxt) > max_frontier_states:
                        raise _format_frontier_error(
                            plan,
                            query=query,
                            actual_frontier_states=len(nxt),
                            max_frontier_states=max_frontier_states,
                            step_index=phase.end - 1,
                            step_live_vars=_step_live_labels(plan, plan.steps[phase.end - 1]),
                        )
    return nxt


def _compile_phase_ops(
    plan: CompiledPlan,
    const_vals: dict[int, Any],
) -> tuple[tuple[int, Step] | _BypassPhase, ...]:
    branch_prefix = [0]
    for step in plan.steps:
        branch_prefix.append(branch_prefix[-1] + (step.kind in ("CHOOSE", "DECIDE")))
    return _build_phase_ops(
        plan.steps,
        plan.bypass_wires,
        0,
        len(plan.steps),
        frozenset(),
        branch_prefix,
        set(const_vals),
    )


def run_forward(
    plan: CompiledPlan,
    semiring: Semiring[Any],
    *,
    terminal_weight_fn: Callable[[Any], Any] | None = None,
    use_bypass_wires: bool = True,
    max_frontier_states: int | None = None,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    query: str | None = None,
    _phase_ops: tuple[tuple[int, Step] | _BypassPhase, ...] | None = None,
) -> dict[tuple[Any, ...], Any]:
    """Run the compiled frontier-DP forward pass over `semiring`.

    Returns a dictionary mapping final frontier tuples to accumulated semiring weights.
    If `plan.keep_output` is True and `output_nid` is non-constant, keys are 1-tuples `(out_val,)`.
    If `plan.keep_output` is False, keys are `()`.
    """
    limit = check_plan_budget(
        plan,
        query=query,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )
    const_vals = {n.nid: n.data for n in plan.nodes if n.op == "CONST"}
    frontier: dict[tuple[Any, ...], Any] = {(): semiring.one}
    add = semiring.add
    mul = semiring.mul
    is_zero = semiring.is_zero

    if use_bypass_wires and plan.bypass_wires:
        ops = _phase_ops if _phase_ops is not None else _compile_phase_ops(plan, const_vals)
        frontier = _exec_ops(ops, frontier, semiring, const_vals, plan, query, limit)
    else:
        for step_idx, step in enumerate(plan.steps):
            if not frontier:
                return {}
            frontier = _exec_single_step(
                step_idx, step, frontier, semiring, const_vals, plan, query, limit
            )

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


def count_bound(plan: CompiledPlan) -> int | None:
    """Total unconstrained integer mass, or None if CRT cannot be justified."""
    bound = 1
    for step in plan.steps:
        if step.kind == "WEIGHT":
            return None
        if step.kind == "CHOOSE":
            dom, wts = step.node.data
            if wts is None:
                bound *= len(dom)
            elif all(isinstance(w, int) and w >= 0 for w in wts):
                bound *= sum(wts)
            else:
                return None
    return bound


def run_crt_count(
    plan: CompiledPlan,
    *,
    use_crt: bool = True,
    max_frontier_states: int | None = None,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> int | Fraction:
    """Use direct arithmetic for unknown, signed or rational path masses."""
    limit = check_plan_budget(
        plan,
        query="count",
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )
    upper_bound = count_bound(plan)
    if upper_bound is None:
        mass = run_forward(
            plan, FractionSemiring(), max_frontier_states=limit, query="count"
        ).get((), Fraction(0))
        return mass.numerator if mass.denominator == 1 else mass
    if not use_crt:
        return run_forward(
            plan, ExactIntSemiring(), max_frontier_states=limit, query="count"
        ).get((), 0)
    primes = select_ntt_primes(upper_bound)
    moduli = [p for p, _ in primes]
    const_vals = {n.nid: n.data for n in plan.nodes if n.op == "CONST"}
    phase_ops = _compile_phase_ops(plan, const_vals) if plan.bypass_wires else None
    residues: list[int] = []
    for p, _ in primes:
        res = run_forward(
            plan,
            ModPSemiring(p),
            max_frontier_states=limit,
            query="count",
            _phase_ops=phase_ops,
        )
        residues.append(res.get((), 0))
    return crt_reconstruct(residues, moduli, signed=False)


State = tuple[Any, ...]
Edge = tuple[Any, State, Fraction]
IntEdge = tuple[int, State, int]

# These operations are total on integers. They can run on combinations that
# pruning or zero modular weights would skip in an ordinary sweep.
TOTAL_INT_OPS = {
    "ADD", "SUB", "MUL", "NEG", "BAND", "BOR", "XOR", "LAND", "LOR", "LNOT",
    "EQ", "NE", "LT", "LE", "GT", "GE", "WHERE",
}


@dataclass
class _Block:
    """One branch and its deterministic suffix, using local register numbers."""

    actions: tuple[tuple[int, int], ...]
    body: list[tuple[Node | None, tuple[int, ...]]]
    outputs: tuple[int, ...]
    constants: dict[int, int]
    rows: dict[State, list[IntEdge]] = field(default_factory=dict)
    limit: int = 0

    def edges(self, state: State) -> list[IntEdge]:
        cached = self.rows.get(state)
        if cached is not None:
            return cached
        result = []
        for action, weight in self.actions:
            registers = list(state)
            registers.append(action)
            for node, sources in self.body:
                if node is None:  # REQUIRE reads a register and writes nothing.
                    if not registers[sources[0]]:
                        break
                    continue
                args = [registers[i] if i >= 0 else self.constants[i] for i in sources]
                registers.append(_eval_op(node, args))
            else:
                result.append((action, tuple(registers[i] for i in self.outputs), weight))
        if len(self.rows) < self.limit:
            self.rows[state] = result
        return result


def repeated_blocks(plan: CompiledPlan) -> list[tuple[Step, _Block]] | None:
    """Share integer transitions across rounds with identical local computations.

    The cache lives for one query. Include input wiring, constants, projections
    and domain multiplicities in the signature. Never memoize user callbacks.
    """
    constants = {}
    starts = []
    for i, step in enumerate(plan.steps):
        if step.kind == "CONST" and not starts and type(step.node.data) in (int, bool):
            constants[-step.nid - 1] = step.node.data
        elif step.kind in ("CHOOSE", "DECIDE"):
            domain, weights = step.node.data
            if len(domain) > 64 or any(type(x) is not int for x in domain):
                return None
            if step.kind == "CHOOSE" and weights and any(type(w) is not int for w in weights):
                return None
            starts.append(i)
        elif not starts or step.kind not in ("OP", "REQUIRE") or step.node.op not in TOTAL_INT_OPS:
            return None
    if len(starts) < 2 or (not plan.has_decisions and not any(s.kind == "REQUIRE" for s in plan.steps)):
        return None

    blocks = []
    shared = {}
    for start, end in zip(starts, starts[1:] + [len(plan.steps)]):
        branch = plan.steps[start]
        domain, weights = branch.node.data
        if branch.kind == "DECIDE" or weights is None:
            weights = (1,) * len(domain)
        actions = tuple((x, w) for x, w in zip(domain, weights) if w)
        slots = dict(branch.in_index)
        slots[branch.nid] = len(slots)
        body: list[tuple[Node | None, tuple[int, ...]]] = []
        for step in plan.steps[start + 1:end]:
            if step.kind == "REQUIRE":
                body.append((None, (slots[step.nid],)))
            else:
                sources = tuple(slots.get(a, -a - 1) for a in step.node.args)
                body.append((step.node, sources))
                slots[step.nid] = len(slots)
        outputs = tuple(slots[i] for i in plan.steps[end - 1].live_out)
        code = tuple((n.op if n else "REQUIRE", args) for n, args in body)
        key = (len(branch.live_in), actions, code, outputs)
        block = shared.get(key)
        if block is None:
            block = shared[key] = _Block(actions, body, outputs, constants)
        blocks.append((branch, block))
    if len(shared) == len(blocks):
        return None
    # Bound retained rows even when every round discovers new states.
    for block in shared.values():
        block.limit = 32768 // (len(shared) * len(block.actions))
    return blocks


def count_blocks(
    blocks: list[tuple[Step, _Block]],
    mod: int | None,
    *,
    plan: CompiledPlan | None = None,
    max_frontier_states: int | None = None,
) -> int:
    """Only merge at branch boundaries. Python integers need no reconstruction."""
    frontier: dict[State, int] = {(): 1}
    for block_idx, (step, block) in enumerate(blocks):
        nxt: dict[State, int] = {}
        for state, mass in frontier.items():
            for _, target, weight in block.edges(state):
                nxt[target] = nxt.get(target, 0) + mass * weight
                if max_frontier_states is not None and len(nxt) > max_frontier_states:
                    if plan is not None:
                        raise _format_frontier_error(
                            plan,
                            query="count",
                            actual_frontier_states=len(nxt),
                            max_frontier_states=max_frontier_states,
                            step_index=block_idx,
                            step_live_vars=_step_live_labels(plan, step),
                        )
                    raise FrontierTooWideError(
                        f"Frontier exceeded max_frontier_states={max_frontier_states:,}.",
                        program_name="unknown",
                        query="count",
                        actual_frontier_states=len(nxt),
                        max_frontier_states=max_frontier_states,
                    )
        if mod is not None:
            for target in nxt:
                nxt[target] %= mod
        frontier = nxt
        if not frontier:
            return 0
    return frontier[()]


def _edges(step: Step, state: State, constants: dict[int, Any]) -> Iterator[Edge]:
    """Yield positive-mass transitions, retaining choices even when states merge."""
    node = step.node
    keep = step.keep_indices
    if step.kind == "CONST":
        yield None, state, Fraction(1)
    elif step.kind in ("CHOOSE", "DECIDE"):
        domain, weights = node.data
        semiring = ProbabilitySemiring()
        for i, val in enumerate(domain):
            mass = Fraction(1) if weights is None or step.kind == "DECIDE" else semiring.coerce(weights[i])
            if mass:
                yield val, _project(state + (val,), keep), mass
    elif step.kind == "OP":
        args = [constants[a] if a in constants else state[step.in_index[a]] for a in node.args]
        val = _eval_op(node, args)
        yield val, _project(state + (val,), keep), Fraction(1)
    else:
        val = constants[step.nid] if step.nid in constants else state[step.in_index[step.nid]]
        if step.kind == "REQUIRE":
            if val:
                yield None, _project(state, keep), Fraction(1)
        elif step.kind == "WEIGHT":
            mass = ProbabilitySemiring().coerce(val)
            if mass:
                yield None, _project(state, keep), mass


def _is_assignment(step: Step) -> bool:
    return step.kind in ("CHOOSE", "DECIDE") or (
        step.kind == "OP" and step.node.op in ("AFFINE_MOD", "AFFINE_BIT", "AFFINE_XOR")
    )


def _partition(
    plan: CompiledPlan,
    *,
    query: str | None = None,
    max_frontier_states: int | None = None,
) -> tuple[list[dict[State, list[Edge]]], list[dict[State, Fraction]]]:
    """Record reachable transitions, then sum completion masses backwards."""
    constants = {n.nid: n.data for n in plan.nodes if n.op == "CONST"}
    frontier: set[State] = {()}
    transitions = []
    for step_idx, step in enumerate(plan.steps):
        layer: dict[State, list[Edge]] = {}
        nxt_frontier: set[State] = set()
        for s in frontier:
            edges = list(_edges(step, s, constants))
            layer[s] = edges
            for _, ns, _ in edges:
                nxt_frontier.add(ns)
                if max_frontier_states is not None and len(nxt_frontier) > max_frontier_states:
                    raise _format_frontier_error(
                        plan,
                        query=query,
                        actual_frontier_states=len(nxt_frontier),
                        max_frontier_states=max_frontier_states,
                        step_index=step_idx,
                        step_live_vars=_step_live_labels(plan, step),
                    )
        transitions.append(layer)
        frontier = nxt_frontier
        if not frontier:
            return [], [{}]

    back: list[dict[State, Fraction]] = [{} for _ in range(len(transitions) + 1)]
    back[-1] = {s: Fraction(1) for s in frontier}
    for t in reversed(range(len(transitions))):
        suffix = back[t + 1]
        for state, edges in transitions[t].items():
            mass = sum((w * suffix[ns] for _, ns, w in edges if ns in suffix), Fraction(0))
            if mass:
                back[t][state] = mass
    return transitions, back


def run_marginals(
    prog: TracedProgram,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> dict[int, dict[Any, Fraction]]:
    """Combine prefix and suffix masses once per edge for every choice."""
    plan = compile_program(prog, keep_output=False, keep_assignments=True)
    limit = check_plan_budget(
        plan,
        query="marginals",
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )
    transitions, back = _partition(plan, query="marginals", max_frontier_states=limit)
    if not back[0]:
        return {}
    total = back[0][()]
    prefix = {(): Fraction(1)}
    result = {}
    for t, step in enumerate(plan.steps):
        nxt: dict[State, Fraction] = {}
        masses: dict[Any, Fraction] = {}
        for state, prior in prefix.items():
            for val, ns, weight in transitions[t][state]:
                if ns not in back[t + 1]:
                    continue
                mass = prior * weight
                nxt[ns] = nxt.get(ns, Fraction(0)) + mass
                if _is_assignment(step):
                    masses[val] = masses.get(val, Fraction(0)) + mass * back[t + 1][ns]
        if masses:
            result[step.nid] = {v: w / total for v, w in masses.items()}
        prefix = nxt
    return result


def _distinct_edges(edges: Iterator[Edge]) -> Iterator[Edge]:
    seen = set()
    for edge in edges:
        if edge[0] not in seen:
            seen.add(edge[0])
            yield edge


def run_solutions(
    prog: TracedProgram,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
) -> Iterator[dict[int, Any]]:
    """Depth-first traversal. Suspend at each solution without building a joint table."""
    plan = compile_program(prog, keep_output=False, keep_assignments=True)
    # DFS does not materialize a frontier table, so bound only the dead-state cache.
    dead_limit = resolve_frontier_limit(
        plan,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
    )
    constants = {n.nid: n.data for n in plan.nodes if n.op == "CONST"}
    assignment = {}
    # Use an explicit stack so long traces do not hit Python's recursion limit.
    # Identical live states have identical suffixes. Cache failures only, since
    # successful suffixes must still be emitted for every distinct prefix.
    dead: set[tuple[int, State]] = set()
    emitted = 0
    stack: list[tuple[Iterator[Edge], State, int]] = [(iter([(None, (), Fraction(1))]), (), 0)]
    while stack:
        pending, start, before = stack[-1]
        edge = next(pending, None)
        if edge is None:
            stack.pop()
            if before == emitted and (dead_limit is None or len(dead) < dead_limit):
                dead.add((len(stack) - 1, start))
            continue
        val, state, _ = edge
        t = len(stack) - 1
        if t and _is_assignment(plan.steps[t - 1]):
            assignment[plan.steps[t - 1].nid] = val
        if t == len(plan.steps):
            emitted += 1
            yield assignment.copy()
        elif (t, state) not in dead:
            step = plan.steps[t]
            edges = _edges(step, state, constants)
            if step.kind in ("CHOOSE", "DECIDE"):
                edges = _distinct_edges(edges)
            stack.append((edges, state, emitted))


def run_extreme(
    prog: TracedProgram,
    *,
    maximize: bool,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> tuple[Fraction, dict[int, Any]]:
    """Keep one predecessor per reachable state, then recover an optimal witness."""
    query = "maximize" if maximize else "minimize"
    plan = compile_program(prog, keep_output=True, keep_assignments=True)
    limit = check_plan_budget(
        plan,
        query=query,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )
    constants = {n.nid: n.data for n in plan.nodes if n.op == "CONST"}
    frontier: dict[State, Any] = {(): None}
    history = []
    for step_idx, step in enumerate(plan.steps):
        layer: dict[State, tuple[State, Any]] = {}
        for state in frontier:
            for value, ns, _ in _edges(step, state, constants):
                layer.setdefault(ns, (state, value))
                if limit is not None and len(layer) > limit:
                    raise _format_frontier_error(
                        plan,
                        query=query,
                        actual_frontier_states=len(layer),
                        max_frontier_states=limit,
                        step_index=step_idx,
                        step_live_vars=_step_live_labels(plan, step),
                    )
        if not layer:
            raise ValueError("No feasible assignment")
        history.append(layer)
        frontier = layer

    def score(state: State) -> Fraction:
        raw = constants[plan.output_nid] if plan.output_nid in constants else state[0]
        return FractionSemiring().coerce(raw)

    state = (max if maximize else min)(frontier, key=score)
    optimum = score(state)
    assignment = {}
    for step, layer in zip(reversed(plan.steps), reversed(history)):
        state, value = layer[state]
        if _is_assignment(step):
            assignment[step.nid] = value
    return optimum, assignment


def run_sample(
    prog: TracedProgram,
    n: int = 1,
    *,
    seed: int | None = None,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> list[Any]:
    """Draw independent samples with exact integer tickets for rational masses."""
    plan = compile_program(prog, keep_output=False)
    if plan.has_decisions:
        raise TypeError("Cannot call `sample()` on a program with `decide()` nodes; use `best()`.")
    limit = check_plan_budget(
        plan,
        query="sample",
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )
    transitions, z_back = _partition(plan, query="sample", max_frontier_states=limit)
    if not z_back[0]:
        raise ValueError("Cannot sample from a program with zero valid paths.")
    num_steps = len(plan.steps)
    step_choice_nid = [s.nid if _is_assignment(s) else None for s in plan.steps]
    # Re-evaluate only the output DAG. Dead table calls and constraint-only
    # expressions are not part of the sampled value.
    output_nodes = dependency_order(plan.nodes, [] if prog.output_nid is None else [prog.output_nid])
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
                scale = math.lcm(*(w.denominator for _, _, w in valid_edges))
                tickets = [w.numerator * (scale // w.denominator) for _, _, w in valid_edges]
                draw = rng.randrange(sum(tickets))
                for (cval, nxt_state, _), size in zip(valid_edges, tickets):
                    if draw < size:
                        break
                    draw -= size
            cid = step_choice_nid[t]
            if cid is not None:
                assignment[cid] = cval
            state = nxt_state
        samples.append(eval_concrete(output_nodes, prog.output_nid, prog.output_structure, assignment))
    return samples


@dataclass(frozen=True)
class BestResult:
    """Result of exact Tropical / Expectimax optimization via `best()`."""

    value: float | Fraction
    decisions: dict[str, Any]
    output: Any


def run_expectimax(
    prog: TracedProgram,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> BestResult:
    """Exact backward Bellman DP mixing `choose` (expectation) and `decide` (max/min)."""
    plan = compile_program(prog, keep_output=True, use_abelian_pass=False, use_geometric_planner=False)
    limit = check_plan_budget(
        plan,
        query="best",
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )
    constants = {nd.nid: nd.data for nd in plan.nodes if nd.op == "CONST"}
    rational = FractionSemiring()
    blocks = repeated_blocks(plan)
    schedule = blocks or [(s, None) for s in plan.steps if s.kind != "CONST"]
    reachable: set[State] = {()}
    transitions = []
    for sched_idx, (step, block) in enumerate(schedule):
        if block is not None:
            layer = {s: block.edges(s) for s in reachable}
        elif step.kind == "WEIGHT":
            # A signed or zero payoff multiplier does not remove a strategy.
            layer = {}
            for s in reachable:
                raw = constants[step.nid] if step.nid in constants else s[step.in_index[step.nid]]
                layer[s] = [(None, _project(s, step.keep_indices), rational.coerce(raw))]
        else:
            layer = {s: list(_edges(step, s, constants)) for s in reachable}
        transitions.append(layer)
        nxt_reachable: set[State] = set()
        for edges in layer.values():
            for _, ns, _ in edges:
                nxt_reachable.add(ns)
                if limit is not None and len(nxt_reachable) > limit:
                    raise _format_frontier_error(
                        plan,
                        query="best",
                        actual_frontier_states=len(nxt_reachable),
                        max_frontier_states=limit,
                        step_index=sched_idx,
                        step_live_vars=_step_live_labels(plan, step),
                    )
        reachable = nxt_reachable
        if not reachable:
            raise ValueError("No feasible paths satisfy `require(...)` constraints.")

    # Keep only adjacent value layers. Store one successor per feasible state
    # for the witness, including the first surviving outcome at chance nodes.
    values: dict[State, int | Fraction] = {}
    for state in reachable:
        raw = constants.get(plan.output_nid, state[0] if state else 0)
        values[state] = raw if type(raw) is int else rational.coerce(raw)
    scale = 1
    policies = []
    for step, _ in reversed(schedule):
        current: dict[State, int | Fraction] = {}
        policy = {}
        denominators = {}
        for state, edges in transitions.pop().items():
            if step.kind == "CHOOSE":
                mass = score = 0
                for action, ns, w in edges:
                    if ns in values:
                        if not mass:
                            policy[state] = (action, ns)
                        score += w * values[ns]
                        mass += w
                if mass:
                    current[state] = score
                    denominators[state] = mass
            elif step.kind == "DECIDE":
                maximize = step.node.data[1] == "max"
                for action, ns, _ in edges:
                    if ns not in values:
                        continue
                    candidate = values[ns]
                    if state not in current or (candidate > current[state] if maximize else candidate < current[state]):
                        current[state] = candidate
                        policy[state] = (action, ns)
            else:
                for _, ns, w in edges:
                    if ns in values:
                        current[state] = w * values[ns] if step.kind == "WEIGHT" else values[ns]
                        policy[state] = (None, ns)

        if denominators:
            # A common positive divisor commutes with max, min and expectation.
            # Pruning can leave different valid masses, so check every state.
            divisor = next(iter(denominators.values()))
            if type(divisor) is int and all(d == divisor for d in denominators.values()):
                scale *= divisor
            else:
                for s, d in denominators.items():
                    current[s] = Fraction(current[s], d)
        values = current
        policies.append(policy)

    if () not in values:
        raise ValueError("No feasible strategy satisfies all `require(...)` constraints.")
    decisions = {}
    state = ()
    for (step, _), policy in zip(schedule, reversed(policies)):
        action, state = policy[state]
        if step.kind == "DECIDE":
            decisions[step.node.name or f"decide_{step.nid}"] = action
    raw = constants.get(plan.output_nid, state[0] if state else None)
    output = _reconstruct_output(plan.output_structure, raw)
    return BestResult(Fraction(values[()], scale), decisions, output)
