"""Frontier-DP execution engine for twofoil."""

from __future__ import annotations

import bisect
import math
import operator
import random
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Literal

from twofoil.compiler import (
    BypassWire,
    CompiledPlan,
    NttSubdagFold,
    Step,
    _is_known_int_node,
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
    FloatSemiring,
    FractionSemiring,
    ModPSemiring,
    Poly,
    ProbabilitySemiring,
    Semiring,
)

DEFAULT_MAX_FRONTIER_STATES = 2_000_000


@dataclass(frozen=True)
class ExecutionStats:
    """Measured runtime statistics for a Twofoil query execution."""

    query: str
    program_name: str
    backend: str
    planning_time_s: float
    execution_time_s: float
    peak_frontier_states: int
    total_expanded_states: int
    total_merged_states: int
    num_steps: int
    estimated_peak_cut_bits: float = 0.0
    estimated_total_work_bits: float = 0.0
    selected_planner: str = "trace"
    estimated_memory_mb: float = 0.0

    def summary(self) -> str:
        lines = [
            f"Twofoil Stats: {self.query}({self.program_name}) [{self.backend}]",
            f"  planning time: {self.planning_time_s * 1000:.2f} ms (planner={self.selected_planner})",
            f"  execution time: {self.execution_time_s * 1000:.2f} ms ({self.num_steps} steps)",
            f"  peak actual frontier states: {self.peak_frontier_states:,}",
            f"  total expanded states: {self.total_expanded_states:,}",
            f"  total merged states: {self.total_merged_states:,}",
        ]
        if self.estimated_memory_mb > 0.0:
            lines.append(f"  estimated peak frontier RAM: {self.estimated_memory_mb:.2f} MiB")
        if self.estimated_peak_cut_bits > 0.0 or self.estimated_total_work_bits > 0.0:
            lines.append(
                f"  estimated cut / work: {self.estimated_peak_cut_bits:.2f} / "
                f"{self.estimated_total_work_bits:.2f} bits"
            )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


@dataclass
class _StatsTracker:
    """Mutable accumulator passed into hot execution loops only when stats are requested."""

    peak_frontier_states: int = 0
    total_expanded_states: int = 0
    total_merged_states: int = 0

    def observe_frontier(self, size: int) -> None:
        if size > self.peak_frontier_states:
            self.peak_frontier_states = size

    def record_step(self, expanded: int, merged: int, frontier_size: int) -> None:
        self.total_expanded_states += expanded
        self.total_merged_states += merged
        if frontier_size > self.peak_frontier_states:
            self.peak_frontier_states = frontier_size

    def freeze(
        self,
        *,
        query: str,
        program_name: str,
        backend: str,
        planning_time_s: float,
        execution_time_s: float,
        num_steps: int,
        plan: CompiledPlan | None = None,
        estimated_memory_mb: float | None = None,
    ) -> ExecutionStats:
        est_mem = estimated_memory_mb
        if est_mem is None:
            est_mem = (
                plan.estimate_memory_mb(self.peak_frontier_states)
                if (plan is not None and self.peak_frontier_states)
                else 0.0
            )
        return ExecutionStats(
            query=query,
            program_name=program_name,
            backend=backend,
            planning_time_s=planning_time_s,
            execution_time_s=execution_time_s,
            peak_frontier_states=self.peak_frontier_states,
            total_expanded_states=self.total_expanded_states,
            total_merged_states=self.total_merged_states,
            num_steps=num_steps,
            estimated_peak_cut_bits=plan.peak_cut_bits if plan is not None else 0.0,
            estimated_total_work_bits=plan.total_work_bits if plan is not None else 0.0,
            selected_planner=plan.selected_planner if plan is not None else "none",
            estimated_memory_mb=est_mem,
        )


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
        f"(estimated width {plan.peak_cut_bits:.1f} bits)."
    )
    parts.append(metrics)
    if bottlenecks:
        suffix = " …" if (not step_live_vars and len(all_bottlenecks) > len(bottlenecks)) else ""
        parts.append("Bottleneck variables: " + ", ".join(bottlenecks) + suffix + ".")
    parts.append(
        "Inspect with tw.explain(), reduce live state across cuts, "
        "or pass a larger max_frontier_states (or max_frontier_states=None to disable the guard)."
    )
    return FrontierTooWideError(
        " ".join(parts),
        program_name=plan.program_name,
        query=query,
        estimated_cut_bits=plan.peak_cut_bits,
        unconstrained_cut_bits=plan.unconstrained_cut_bits,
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


_BINARY_OP_FUNCS: dict[str, Callable[[Any, Any], Any]] = {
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
    "LAND": lambda a, b: bool(a) and bool(b),
    "LOR": lambda a, b: bool(a) or bool(b),
}


class _NonNegIntSemiring(ExactIntSemiring):
    """Exact nonnegative integer semiring used for deferred-normalization probability queries."""

    def coerce(self, value: Any) -> int:
        if type(value) is bool:
            return int(value)
        if type(value) is int:
            if value < 0:
                raise ValueError("Probability weights must be nonnegative")
            return value
        mass = ProbabilitySemiring().coerce(value)
        if mass.denominator != 1:
            raise TypeError("Expected integer weight in scaled integer mass mode")
        return mass.numerator


@dataclass(frozen=True)
class _ScaledIntMasses:
    """Exact integer-scaled weights for `prob()`, `dist()`, `marginals()`, and `sample()`."""

    # Map choice nid -> tuple of nonnegative integer weights (None means all-1s).
    choice_weights: dict[int, tuple[int, ...] | None]
    # Map PRIOR op nid -> tuple of nonnegative integer weights.
    prior_tables: dict[int, tuple[int, ...]]
    # Map constant WEIGHT nid -> nonnegative integer numerator.
    const_weights: dict[int, int]
    # Product of denominators of constant explicit WEIGHT steps (for prob() denominator).
    extra_denom_scale: int
    # Undo choice and PRIOR scaling when combining unnormalized slices.
    prior_scale: int


def _prepare_scaled_int_masses(plan: CompiledPlan) -> _ScaledIntMasses | None:
    """Scale rational choice/PRIOR/const weights to exact ints, or return None if Fraction is needed."""
    prob_sr = ProbabilitySemiring()
    const_vals = {n.nid: n.data for n in plan.nodes if n.op == "CONST"}

    # Check if every PRIOR node is only ever consumed by WEIGHT steps (never read by an OP).
    prior_nids = {step.nid for step in plan.steps if step.kind == "OP" and step.node.op == "PRIOR"}
    if prior_nids:
        for step in plan.steps:
            if step.kind == "OP":
                for a in step.node.args:
                    if a in prior_nids:
                        return None
            elif step.kind == "REQUIRE" and step.nid in prior_nids:
                return None

    choice_weights: dict[int, tuple[int, ...] | None] = {}
    prior_tables: dict[int, tuple[int, ...]] = {}
    const_weights: dict[int, int] = {}
    extra_denom_scale = 1
    prior_scale = 1
    dynamic_weights = []

    for step in plan.steps:
        kind = step.kind
        if kind == "CHOOSE":
            _, wts = step.node.data
            if wts is None:
                choice_weights[step.nid] = None
            elif all(type(w) is int and w >= 0 for w in wts):
                choice_weights[step.nid] = tuple(wts)
            else:
                coerced = [prob_sr.coerce(w) for w in wts]
                scale = math.lcm(*(w.denominator for w in coerced))
                prior_scale *= scale
                choice_weights[step.nid] = tuple(w.numerator * (scale // w.denominator) for w in coerced)
        elif kind == "OP" and step.node.op == "PRIOR":
            tbl = step.node.data
            if all(type(w) is int and w >= 0 for w in tbl):
                prior_tables[step.nid] = tuple(tbl)
            else:
                coerced = [prob_sr.coerce(w) for w in tbl]
                scale = math.lcm(*(w.denominator for w in coerced))
                prior_scale *= scale
                prior_tables[step.nid] = tuple(w.numerator * (scale // w.denominator) for w in coerced)
        elif kind == "WEIGHT":
            if step.nid in const_vals:
                cw = prob_sr.coerce(const_vals[step.nid])
                const_weights[step.nid] = cw.numerator
                extra_denom_scale *= cw.denominator
            elif step.nid in prior_tables:
                continue
            else:
                dynamic_weights.append(step.nid)

    # An arithmetic opcode alone does not prove integrality (x + 1/3).
    # Check all inputs once, including both branches of guarded weights.
    if dynamic_weights:
        for node in dependency_order(plan.nodes, dynamic_weights):
            if node.op != "WHERE" and not _is_known_int_node(plan.nodes, node.nid):
                return None

    return _ScaledIntMasses(
        choice_weights=choice_weights,
        prior_tables=prior_tables,
        const_weights=const_weights,
        extra_denom_scale=extra_denom_scale,
        prior_scale=prior_scale,
    )


def _compile_keep_no_append(
    n_in: int, keep: tuple[int, ...]
) -> tuple[str, Callable[[State], State] | None]:
    """Compile projection `state -> key` when no new value is appended."""
    k = len(keep)
    if k == 0:
        return "empty", None
    if k == n_in and keep == tuple(range(n_in)):
        return "identity", None
    if k == 1:
        i0 = keep[0]
        return "fn", (lambda s, i0=i0: (s[i0],))
    return "fn", operator.itemgetter(*keep)


def _compile_keep_append(
    n_in: int, keep: tuple[int, ...]
) -> tuple[str, Callable[[State, Any], State] | None]:
    """Compile projection `(state, val) -> key` where `val` sits at slot `n_in`."""
    k = len(keep)
    if k == 0:
        return "empty", None
    if k == n_in + 1 and keep == tuple(range(n_in + 1)):
        return "append", None
    if k == n_in and keep == tuple(range(n_in)):
        return "identity", None
    if k == 1:
        i0 = keep[0]
        if i0 == n_in:
            return "only_val", None
        return "fn", (lambda s, v, i0=i0: (s[i0],))
    if keep[-1] == n_in:
        prefix = keep[:-1]
        if len(prefix) == 1:
            i0 = prefix[0]
            return "fn", (lambda s, v, i0=i0: (s[i0], v))
        if len(prefix) == 2:
            i0, i1 = prefix
            return "fn", (lambda s, v, i0=i0, i1=i1: (s[i0], s[i1], v))
        if len(prefix) == 3:
            i0, i1, i2 = prefix
            return "fn", (lambda s, v, i0=i0, i1=i1, i2=i2: (s[i0], s[i1], s[i2], v))
        getter = operator.itemgetter(*prefix)
        return "fn", (lambda s, v, g=getter: g(s) + (v,))
    if n_in not in keep:
        getter = operator.itemgetter(*keep)
        return "fn", (lambda s, v, g=getter: g(s))
    getter = operator.itemgetter(*keep)
    return "fn", (lambda s, v, g=getter: g(s + (v,)))


def _compile_op_eval(
    node: Node,
    in_index: dict[int, int],
    const_vals: dict[int, Any],
    *,
    prior_tables: dict[int, tuple[int, ...]] | None = None,
) -> Callable[[Sequence[Any]], Any]:
    """Compile a single SSA `OP` node into a specialized closure reading from a state/register tuple."""
    op = node.op
    args = node.args

    bin_fn = _BINARY_OP_FUNCS.get(op)
    if bin_fn is not None:
        a0, a1 = args
        c0_in = a0 in const_vals
        c1_in = a1 in const_vals
        if not c0_in and not c1_in:
            i0, i1 = in_index[a0], in_index[a1]
            return lambda s, i0=i0, i1=i1, f=bin_fn: f(s[i0], s[i1])
        if c0_in and not c1_in:
            c0, i1 = const_vals[a0], in_index[a1]
            return lambda s, c0=c0, i1=i1, f=bin_fn: f(c0, s[i1])
        if not c0_in and c1_in:
            i0, c1 = in_index[a0], const_vals[a1]
            return lambda s, i0=i0, c1=c1, f=bin_fn: f(s[i0], c1)
        val = bin_fn(const_vals[a0], const_vals[a1])
        return lambda s, v=val: v

    if op == "NEG":
        a0 = args[0]
        if a0 in const_vals:
            v = -const_vals[a0]
            return lambda s, v=v: v
        i0 = in_index[a0]
        return lambda s, i0=i0: -s[i0]

    if op == "LNOT":
        a0 = args[0]
        if a0 in const_vals:
            v = not bool(const_vals[a0])
            return lambda s, v=v: v
        i0 = in_index[a0]
        return lambda s, i0=i0: not bool(s[i0])

    if op == "PRIOR":
        tbl = prior_tables[node.nid] if (prior_tables is not None and node.nid in prior_tables) else node.data
        a0 = args[0]
        if a0 in const_vals:
            v = tbl[const_vals[a0]]
            return lambda s, v=v: v
        i0 = in_index[a0]
        return lambda s, i0=i0, tbl=tbl: tbl[s[i0]]

    if op == "WHERE":
        a0, a1, a2 = args
        c0_in, c1_in, c2_in = a0 in const_vals, a1 in const_vals, a2 in const_vals
        if c0_in:
            pick = a1 if const_vals[a0] else a2
            if pick in const_vals:
                v = const_vals[pick]
                return lambda s, v=v: v
            ip = in_index[pick]
            return lambda s, ip=ip: s[ip]
        i0 = in_index[a0]
        if not c1_in and not c2_in:
            i1, i2 = in_index[a1], in_index[a2]
            return lambda s, i0=i0, i1=i1, i2=i2: s[i1] if s[i0] else s[i2]
        if c1_in and not c2_in:
            c1, i2 = const_vals[a1], in_index[a2]
            return lambda s, i0=i0, c1=c1, i2=i2: c1 if s[i0] else s[i2]
        if not c1_in and c2_in:
            i1, c2 = in_index[a1], const_vals[a2]
            return lambda s, i0=i0, i1=i1, c2=c2: s[i1] if s[i0] else c2
        c1, c2 = const_vals[a1], const_vals[a2]
        return lambda s, i0=i0, c1=c1, c2=c2: c1 if s[i0] else c2

    if op == "CALL":
        fn = node.data
        n_args = len(args)
        if n_args == 1:
            a0 = args[0]
            if a0 in const_vals:
                c0 = const_vals[a0]
                return lambda s, fn=fn, c0=c0: fn(c0)
            i0 = in_index[a0]
            return lambda s, fn=fn, i0=i0: fn(s[i0])
        if n_args == 2:
            a0, a1 = args
            c0_in, c1_in = a0 in const_vals, a1 in const_vals
            if not c0_in and not c1_in:
                i0, i1 = in_index[a0], in_index[a1]
                return lambda s, fn=fn, i0=i0, i1=i1: fn(s[i0], s[i1])
            if c0_in and not c1_in:
                c0, i1 = const_vals[a0], in_index[a1]
                return lambda s, fn=fn, c0=c0, i1=i1: fn(c0, s[i1])
            if not c0_in and c1_in:
                i0, c1 = in_index[a0], const_vals[a1]
                return lambda s, fn=fn, i0=i0, c1=c1: fn(s[i0], c1)
            c0, c1 = const_vals[a0], const_vals[a1]
            return lambda s, fn=fn, c0=c0, c1=c1: fn(c0, c1)
        if n_args == 3 and all(a not in const_vals for a in args):
            i0, i1, i2 = in_index[args[0]], in_index[args[1]], in_index[args[2]]
            return lambda s, fn=fn, i0=i0, i1=i1, i2=i2: fn(s[i0], s[i1], s[i2])

    if op == "TUPLE":
        n_args = len(args)
        if n_args == 0:
            return lambda s: ()
        if all(a not in const_vals for a in args):
            if n_args == 1:
                i0 = in_index[args[0]]
                return lambda s, i0=i0: (s[i0],)
            getter = operator.itemgetter(*(in_index[a] for a in args))
            return getter

    if op == "AFFINE_XOR":
        base = node.data
        live_idxs: list[int] = []
        for a in args:
            if a in const_vals:
                base ^= const_vals[a]
            else:
                live_idxs.append(in_index[a])
        m = len(live_idxs)
        if m == 0:
            return lambda s, base=base: base
        if m == 1:
            i0 = live_idxs[0]
            return lambda s, i0=i0, base=base: base ^ s[i0]
        if m == 2:
            i0, i1 = live_idxs
            return lambda s, i0=i0, i1=i1, base=base: base ^ s[i0] ^ s[i1]
        if m == 3:
            i0, i1, i2 = live_idxs
            return lambda s, i0=i0, i1=i1, i2=i2, base=base: base ^ s[i0] ^ s[i1] ^ s[i2]
        idxs_t = tuple(live_idxs)

        def _eval_axor(s: Sequence[Any], idxs: tuple[int, ...] = idxs_t, b: int = base) -> int:
            res = b
            for idx in idxs:
                res ^= s[idx]
            return res

        return _eval_axor

    if op in ("AFFINE_MOD", "AFFINE_BIT"):
        mod_p, coeffs, const_rhs = node.data
        rhs = const_rhs
        pairs: list[tuple[int, int]] = []
        for a, c in zip(args, coeffs):
            if a in const_vals:
                rhs -= c * const_vals[a]
            else:
                pairs.append((in_index[a], c))
        rhs %= mod_p
        is_bit = op == "AFFINE_BIT"
        half_p = mod_p // 2
        m = len(pairs)
        if m == 0:
            v = rhs // half_p if is_bit else rhs
            return lambda s, v=v: v
        if m == 1:
            i0, c0 = pairs[0]
            if is_bit:
                return lambda s, i0=i0, c0=c0, rhs=rhs, mod_p=mod_p, hp=half_p: ((rhs - c0 * s[i0]) % mod_p) // hp
            return lambda s, i0=i0, c0=c0, rhs=rhs, mod_p=mod_p: (rhs - c0 * s[i0]) % mod_p
        if m == 2:
            (i0, c0), (i1, c1) = pairs
            if is_bit:
                return lambda s, i0=i0, c0=c0, i1=i1, c1=c1, rhs=rhs, mod_p=mod_p, hp=half_p: (
                    (rhs - c0 * s[i0] - c1 * s[i1]) % mod_p
                ) // hp
            return lambda s, i0=i0, c0=c0, i1=i1, c1=c1, rhs=rhs, mod_p=mod_p: (
                rhs - c0 * s[i0] - c1 * s[i1]
            ) % mod_p
        pairs_t = tuple(pairs)

        def _eval_amod(
            s: Sequence[Any],
            ps: tuple[tuple[int, int], ...] = pairs_t,
            r: int = rhs,
            mp: int = mod_p,
            bit: bool = is_bit,
            hp: int = half_p,
        ) -> int:
            acc = r
            for idx, c in ps:
                acc -= c * s[idx]
            res = acc % mp
            return res // hp if bit else res

        return _eval_amod

    arg_sources = tuple(
        (True, const_vals[a]) if a in const_vals else (False, in_index[a])
        for a in args
    )
    return lambda s, n=node, srcs=arg_sources: _eval_op(n, [src if is_c else s[src] for is_c, src in srcs])


@dataclass(frozen=True)
class _FusedDetChain:
    """Contiguous chain of pure non-CALL `OP` and `REQUIRE` steps executed without intermediate dicts."""

    first_step_idx: int
    last_step_idx: int
    # Tuple of (is_require, eval_fn_or_reg_idx, const_req_val)
    # For OP: (False, eval_fn, False) -> appends eval_fn(regs) to regs
    # For REQUIRE: (True, reg_idx_or_neg1, const_bool) -> fails if falsy
    ops: tuple[tuple[bool, Any, bool], ...]
    # Output projection from final register list `regs`
    out_mode: str  # "empty", "identity", "single", "getter"
    out_getter: Any  # None, int slot, or itemgetter
    # True when output equals input state verbatim (pure filter, collision-free)
    pure_filter_identity: bool


def _fuse_det_chains(
    items: Sequence[tuple[int, Step] | _BypassPhase],
    const_vals: dict[int, Any],
    *,
    prior_tables: dict[int, tuple[int, ...]] | None = None,
) -> tuple[tuple[int, Step] | _BypassPhase | _FusedDetChain, ...]:
    """Coalesce contiguous pure non-CALL `OP` + `REQUIRE` runs into `_FusedDetChain`s."""
    out: list[tuple[int, Step] | _BypassPhase | _FusedDetChain] = []
    n = len(items)
    i = 0
    while i < n:
        item = items[i]
        if isinstance(item, _BypassPhase):
            fused_inner = _fuse_det_chains(item.inner_ops, const_vals, prior_tables=prior_tables)
            out.append(
                _BypassPhase(
                    start=item.start,
                    end=item.end,
                    bypass_vars=item.bypass_vars,
                    bypass_in_indices=item.bypass_in_indices,
                    active_in_indices=item.active_in_indices,
                    merge_mode=item.merge_mode,
                    merge_sources=item.merge_sources,
                    inner_ops=fused_inner,  # type: ignore[arg-type]
                )
            )
            i += 1
            continue

        step_idx, step = item
        if not (step.kind == "REQUIRE" or (step.kind == "OP" and step.node.op != "CALL")):
            out.append(item)
            i += 1
            continue

        # Collect maximal contiguous run of pure non-CALL OP / REQUIRE steps.
        j = i + 1
        while j < n:
            nxt_item = items[j]
            if isinstance(nxt_item, _BypassPhase):
                break
            _, nxt_step = nxt_item
            if nxt_step.kind == "REQUIRE" or (nxt_step.kind == "OP" and nxt_step.node.op != "CALL"):
                j += 1
            else:
                break

        if j - i < 2:
            out.append(item)
            i = j
            continue

        # Build register-based fused chain over items[i:j].
        run = items[i:j]
        first_idx, first_step = run[0]  # type: ignore[misc]
        last_idx, last_step = run[-1]  # type: ignore[misc]
        slots: dict[int, int] = dict(first_step.in_index)
        n_in = len(first_step.live_in)
        next_reg = n_in
        chain_ops: list[tuple[bool, Any, bool]] = []
        for _, st in run:  # type: ignore[misc]
            if st.kind == "REQUIRE":
                if st.nid in const_vals:
                    chain_ops.append((True, -1, bool(const_vals[st.nid])))
                else:
                    chain_ops.append((True, slots[st.nid], False))
            else:
                ev = _compile_op_eval(st.node, slots, const_vals, prior_tables=prior_tables)
                chain_ops.append((False, ev, False))
                slots[st.nid] = next_reg
                next_reg += 1

        out_slots = tuple(slots[v] for v in last_step.live_out)
        pure_filter_identity = (
            len(out_slots) == n_in and out_slots == tuple(range(n_in))
        )
        if not out_slots:
            out_mode, out_getter = "empty", None
        elif pure_filter_identity:
            out_mode, out_getter = "identity", None
        elif len(out_slots) == 1:
            out_mode, out_getter = "single", out_slots[0]
        else:
            out_mode, out_getter = "getter", operator.itemgetter(*out_slots)

        out.append(
            _FusedDetChain(
                first_step_idx=first_idx,
                last_step_idx=last_idx,
                ops=tuple(chain_ops),
                out_mode=out_mode,
                out_getter=out_getter,
                pure_filter_identity=pure_filter_identity,
            )
        )
        i = j
    return tuple(out)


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
    if tag == "DICT":
        keys, val_structs = payload
        return {k: _reconstruct_output(s, v) for k, s, v in zip(keys, val_structs, value)}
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
        if node.op in ("CHOOSE", "DECIDE", "NTT_FOLD"):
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
    writes = step.kind in ("CHOOSE", "DECIDE", "NTT_FOLD", "OP")
    nids = step.live_in + ((step.nid,) if writes and step.nid not in step.in_index else ())
    return tuple(
        plan.nodes[i].name or f"{plan.nodes[i].op.lower()}#{i}"
        for i in nids[:8]
    )


def _exec_fused_chain(
    chain: _FusedDetChain,
    frontier: dict[tuple[Any, ...], Any],
    semiring: Semiring[Any],
    stats: _StatsTracker | None = None,
) -> dict[tuple[Any, ...], Any]:
    """Execute a fused contiguous chain of pure non-CALL `OP` and `REQUIRE` steps."""
    ops = chain.ops
    out_mode = chain.out_mode
    out_getter = chain.out_getter
    is_int = isinstance(semiring, ExactIntSemiring)
    is_mod = type(semiring) is ModPSemiring
    mod = semiring.mod if is_mod else 0
    add = semiring.add
    nxt: dict[tuple[Any, ...], Any] = {}
    expanded = 0
    merged = 0

    if chain.pure_filter_identity:
        # Pure filter: output key is verbatim input `state` (unique in `frontier` -> zero collisions).
        for state, sw in frontier.items():
            regs = list(state)
            for is_req, fn_or_idx, const_ok in ops:
                if is_req:
                    if not (const_ok if fn_or_idx < 0 else regs[fn_or_idx]):
                        break
                else:
                    regs.append(fn_or_idx(regs))
            else:
                nxt[state] = sw
                if stats is not None:
                    expanded += 1
        if stats is not None:
            stats.record_step(expanded, 0, len(nxt))
        return nxt

    for state, sw in frontier.items():
        regs = list(state)
        for is_req, fn_or_idx, const_ok in ops:
            if is_req:
                if not (const_ok if fn_or_idx < 0 else regs[fn_or_idx]):
                    break
            else:
                regs.append(fn_or_idx(regs))
        else:
            if out_mode == "empty":
                key: tuple[Any, ...] = ()
            elif out_mode == "single":
                key = (regs[out_getter],)
            else:
                key = out_getter(regs)
            prev = nxt.get(key)
            if prev is None:
                nxt[key] = sw
            elif is_int:
                nxt[key] = prev + sw
                if stats is not None:
                    merged += 1
            elif is_mod:
                nxt[key] = (prev + sw) % mod
                if stats is not None:
                    merged += 1
            else:
                nxt[key] = add(prev, sw)
                if stats is not None:
                    merged += 1
            if stats is not None:
                expanded += 1
    if stats is not None:
        stats.record_step(expanded, merged, len(nxt))
    return nxt


def _exec_single_step(
    step_idx: int,
    step: Step,
    frontier: dict[tuple[Any, ...], Any],
    semiring: Semiring[Any],
    const_vals: dict[int, Any],
    plan: CompiledPlan,
    query: str | None,
    max_frontier_states: int | None,
    stats: _StatsTracker | None = None,
    fold_cache: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] | None = None,
    scaled_int: _ScaledIntMasses | None = None,
) -> dict[tuple[Any, ...], Any]:
    kind = step.kind
    if kind == "CONST":
        return frontier

    node = step.node
    in_index = step.in_index
    keep = step.keep_indices
    n_in = len(step.live_in)
    is_int = isinstance(semiring, ExactIntSemiring)
    is_mod = type(semiring) is ModPSemiring
    mod = semiring.mod if is_mod else 0
    add = semiring.add
    mul = semiring.mul
    is_zero = semiring.is_zero
    coerce = semiring.coerce

    if kind in ("CHOOSE", "DECIDE", "NTT_FOLD"):
        if kind == "DECIDE":
            raise TypeError("Program contains `decide()` nodes; use `best()` instead.")
        if kind == "NTT_FOLD":
            dom, wts = _get_fold_distribution(node.nid, node.data, fold_cache)
        elif scaled_int is not None and node.nid in scaled_int.choice_weights:
            dom = node.data[0]
            wts = scaled_int.choice_weights[node.nid]
        else:
            dom, wts = node.data

        if wts is None:
            active_items: list[tuple[Any, Any]] = [(val, semiring.one) for val in dom]
            all_unit = True
        else:
            active_items = []
            all_unit = True
            for val, w in zip(dom, wts):
                cw = w if (is_int and type(w) is int and w >= 0) else coerce(w)
                if not (cw == 0 if (is_int or is_mod) else is_zero(cw)):
                    active_items.append((val, cw))
                    if cw != 1:
                        all_unit = False

        if not active_items:
            if stats is not None:
                stats.record_step(0, 0, 0)
            return {}

        # Pre-aggregate duplicate values when all weights are simple ints/Fractions and types match
        # is not required for correctness; only detect distinctness for collision-free append.
        keep_mode, keep_fn = _compile_keep_append(n_in, keep)
        distinct_dom = False
        if keep_mode == "append":
            try:
                distinct_dom = len({(type(v), v) for v, _ in active_items}) == len(active_items)
            except TypeError:
                distinct_dom = False

        nxt: dict[tuple[Any, ...], Any] = {}
        expanded = 0
        merged = 0

        if is_int:
            if keep_mode == "append" and distinct_dom:
                if all_unit:
                    for state, sw in frontier.items():
                        for val, _ in active_items:
                            nxt[state + (val,)] = sw
                        if stats is not None:
                            expanded += len(active_items)
                        if max_frontier_states is not None and len(nxt) > max_frontier_states:
                            raise _format_frontier_error(
                                plan,
                                query=query,
                                actual_frontier_states=len(nxt),
                                max_frontier_states=max_frontier_states,
                                step_index=step_idx,
                                step_live_vars=_step_live_labels(plan, plan.steps[step_idx]),
                            )
                else:
                    for state, sw in frontier.items():
                        for val, vw in active_items:
                            nw = sw * vw
                            if nw:
                                nxt[state + (val,)] = nw
                                if stats is not None:
                                    expanded += 1
                        if max_frontier_states is not None and len(nxt) > max_frontier_states:
                            raise _format_frontier_error(
                                plan,
                                query=query,
                                actual_frontier_states=len(nxt),
                                max_frontier_states=max_frontier_states,
                                step_index=step_idx,
                                step_live_vars=_step_live_labels(plan, plan.steps[step_idx]),
                            )
                if stats is not None:
                    stats.record_step(expanded, 0, len(nxt))
                return nxt

            if keep_mode == "identity" or keep_mode == "empty":
                total_vw = len(active_items) if all_unit else sum(vw for _, vw in active_items)
                if total_vw == 0:
                    if stats is not None:
                        stats.record_step(0, 0, 0)
                    return {}
                n_act = len(active_items)
                if keep_mode == "identity":
                    if total_vw == 1:
                        nxt = dict(frontier)
                    else:
                        nxt = {state: sw * total_vw for state, sw in frontier.items() if sw * total_vw}
                    if stats is not None:
                        stats.record_step(len(frontier) * n_act, len(frontier) * (n_act - 1), len(nxt))
                    return nxt
                # keep_mode == "empty"
                total_mass = sum(frontier.values()) * total_vw
                nxt = {(): total_mass} if total_mass else {}
                if stats is not None:
                    exp_n = len(frontier) * n_act
                    stats.record_step(exp_n, max(0, exp_n - (1 if nxt else 0)), len(nxt))
                return nxt

            for state, sw in frontier.items():
                for val, vw in active_items:
                    nw = sw if all_unit else sw * vw
                    if not nw:
                        continue
                    if keep_mode == "append":
                        key: tuple[Any, ...] = state + (val,)
                    elif keep_mode == "only_val":
                        key = (val,)
                    else:
                        key = keep_fn(state, val)  # type: ignore[misc]
                    prev = nxt.get(key)
                    if prev is None:
                        nxt[key] = nw
                    else:
                        nxt[key] = prev + nw
                        if stats is not None:
                            merged += 1
                    if stats is not None:
                        expanded += 1
                    if max_frontier_states is not None and len(nxt) > max_frontier_states:
                        raise _format_frontier_error(
                            plan,
                            query=query,
                            actual_frontier_states=len(nxt),
                            max_frontier_states=max_frontier_states,
                            step_index=step_idx,
                            step_live_vars=_step_live_labels(plan, plan.steps[step_idx]),
                        )
            if stats is not None:
                stats.record_step(expanded, merged, len(nxt))
            return nxt

        if is_mod:
            for state, sw in frontier.items():
                for val, vw in active_items:
                    nw = sw if all_unit else (sw * vw) % mod
                    if not nw:
                        continue
                    if keep_mode == "append":
                        key = state + (val,)
                    elif keep_mode == "identity":
                        key = state
                    elif keep_mode == "empty":
                        key = ()
                    elif keep_mode == "only_val":
                        key = (val,)
                    else:
                        key = keep_fn(state, val)  # type: ignore[misc]
                    prev = nxt.get(key)
                    if prev is None:
                        nxt[key] = nw
                    else:
                        nxt[key] = (prev + nw) % mod
                        if stats is not None:
                            merged += 1
                    if stats is not None:
                        expanded += 1
                    if max_frontier_states is not None and len(nxt) > max_frontier_states:
                        raise _format_frontier_error(
                            plan,
                            query=query,
                            actual_frontier_states=len(nxt),
                            max_frontier_states=max_frontier_states,
                            step_index=step_idx,
                            step_live_vars=_step_live_labels(plan, plan.steps[step_idx]),
                        )
            if stats is not None:
                stats.record_step(expanded, merged, len(nxt))
            return nxt

        for state, sw in frontier.items():
            for val, vw in active_items:
                nw = sw if all_unit else mul(sw, vw)
                if is_zero(nw):
                    continue
                if keep_mode == "append":
                    key = state + (val,)
                elif keep_mode == "identity":
                    key = state
                elif keep_mode == "empty":
                    key = ()
                elif keep_mode == "only_val":
                    key = (val,)
                else:
                    key = keep_fn(state, val)  # type: ignore[misc]
                prev = nxt.get(key)
                if prev is None:
                    nxt[key] = nw
                else:
                    nxt[key] = add(prev, nw)
                    if stats is not None:
                        merged += 1
                if stats is not None:
                    expanded += 1
                if max_frontier_states is not None and len(nxt) > max_frontier_states:
                    raise _format_frontier_error(
                        plan,
                        query=query,
                        actual_frontier_states=len(nxt),
                        max_frontier_states=max_frontier_states,
                        step_index=step_idx,
                        step_live_vars=_step_live_labels(plan, plan.steps[step_idx]),
                    )
        if stats is not None:
            stats.record_step(expanded, merged, len(nxt))
        return nxt

    if kind == "OP":
        prior_tables = scaled_int.prior_tables if scaled_int is not None else None
        eval_fn = _compile_op_eval(node, in_index, const_vals, prior_tables=prior_tables)
        keep_mode, keep_fn = _compile_keep_append(n_in, keep)
        nxt = {}
        expanded = 0
        merged = 0

        if keep_mode == "append":
            # Input states are unique, so appending `res` never collides!
            for state, sw in frontier.items():
                nxt[state + (eval_fn(state),)] = sw
            if stats is not None:
                stats.record_step(len(nxt), 0, len(nxt))
            return nxt

        if is_int:
            for state, sw in frontier.items():
                res = eval_fn(state)
                if keep_mode == "only_val":
                    key = (res,)
                elif keep_mode == "empty":
                    key = ()
                elif keep_mode == "identity":
                    key = state
                else:
                    key = keep_fn(state, res)  # type: ignore[misc]
                prev = nxt.get(key)
                if prev is None:
                    nxt[key] = sw
                else:
                    nxt[key] = prev + sw
                    if stats is not None:
                        merged += 1
                if stats is not None:
                    expanded += 1
            if stats is not None:
                stats.record_step(expanded, merged, len(nxt))
            return nxt

        if is_mod:
            for state, sw in frontier.items():
                res = eval_fn(state)
                if keep_mode == "only_val":
                    key = (res,)
                elif keep_mode == "empty":
                    key = ()
                elif keep_mode == "identity":
                    key = state
                else:
                    key = keep_fn(state, res)  # type: ignore[misc]
                prev = nxt.get(key)
                if prev is None:
                    nxt[key] = sw
                else:
                    nxt[key] = (prev + sw) % mod
                    if stats is not None:
                        merged += 1
                if stats is not None:
                    expanded += 1
            if stats is not None:
                stats.record_step(expanded, merged, len(nxt))
            return nxt

        for state, sw in frontier.items():
            res = eval_fn(state)
            if keep_mode == "only_val":
                key = (res,)
            elif keep_mode == "empty":
                key = ()
            elif keep_mode == "identity":
                key = state
            else:
                key = keep_fn(state, res)  # type: ignore[misc]
            prev = nxt.get(key)
            if prev is None:
                nxt[key] = sw
            else:
                nxt[key] = add(prev, sw)
                if stats is not None:
                    merged += 1
            if stats is not None:
                expanded += 1
        if stats is not None:
            stats.record_step(expanded, merged, len(nxt))
        return nxt

    if kind == "REQUIRE":
        if step.nid in const_vals:
            res = frontier if const_vals[step.nid] else {}
            if stats is not None:
                stats.record_step(len(res), 0, len(res))
            return res
        idx = in_index[step.nid]
        keep_mode, keep_fn = _compile_keep_no_append(n_in, keep)
        if keep_mode == "identity":
            nxt = {state: sw for state, sw in frontier.items() if state[idx]}
            if stats is not None:
                stats.record_step(len(nxt), 0, len(nxt))
            return nxt
        nxt = {}
        expanded = 0
        merged = 0
        if is_int:
            for state, sw in frontier.items():
                if not state[idx]:
                    continue
                key = () if keep_mode == "empty" else keep_fn(state)  # type: ignore[misc]
                prev = nxt.get(key)
                if prev is None:
                    nxt[key] = sw
                else:
                    nxt[key] = prev + sw
                    if stats is not None:
                        merged += 1
                if stats is not None:
                    expanded += 1
        elif is_mod:
            for state, sw in frontier.items():
                if not state[idx]:
                    continue
                key = () if keep_mode == "empty" else keep_fn(state)  # type: ignore[misc]
                prev = nxt.get(key)
                if prev is None:
                    nxt[key] = sw
                else:
                    nxt[key] = (prev + sw) % mod
                    if stats is not None:
                        merged += 1
                if stats is not None:
                    expanded += 1
        else:
            for state, sw in frontier.items():
                if not state[idx]:
                    continue
                key = () if keep_mode == "empty" else keep_fn(state)  # type: ignore[misc]
                prev = nxt.get(key)
                if prev is None:
                    nxt[key] = sw
                else:
                    nxt[key] = add(prev, sw)
                    if stats is not None:
                        merged += 1
                if stats is not None:
                    expanded += 1
        if stats is not None:
            stats.record_step(expanded, merged, len(nxt))
        return nxt

    if kind == "WEIGHT":
        if step.nid in const_vals:
            if scaled_int is not None and step.nid in scaled_int.const_weights:
                cw: Any = scaled_int.const_weights[step.nid]
            else:
                cw = coerce(const_vals[step.nid])
            if is_zero(cw):
                if stats is not None:
                    stats.record_step(0, 0, 0)
                return {}
            if is_int:
                res = {k: sw * cw for k, sw in frontier.items()} if cw != 1 else dict(frontier)
            else:
                res = {k: mul(sw, cw) for k, sw in frontier.items()}
            if stats is not None:
                stats.record_step(len(res), 0, len(res))
            return res
        idx = in_index[step.nid]
        keep_mode, keep_fn = _compile_keep_no_append(n_in, keep)
        nxt = {}
        expanded = 0
        merged = 0
        for state, sw in frontier.items():
            vw = coerce(state[idx])
            if is_zero(vw):
                continue
            nw = sw * vw if is_int else ((sw * vw) % mod if is_mod else mul(sw, vw))
            if is_zero(nw):
                continue
            if keep_mode == "identity":
                key = state
            elif keep_mode == "empty":
                key = ()
            else:
                key = keep_fn(state)  # type: ignore[misc]
            prev = nxt.get(key)
            if prev is None:
                nxt[key] = nw
            elif is_int:
                nxt[key] = prev + nw
                if stats is not None:
                    merged += 1
            elif is_mod:
                nxt[key] = (prev + nw) % mod
                if stats is not None:
                    merged += 1
            else:
                nxt[key] = add(prev, nw)
                if stats is not None:
                    merged += 1
            if stats is not None:
                expanded += 1
        if stats is not None:
            stats.record_step(expanded, merged, len(nxt))
        return nxt

    raise ValueError(f"Unsupported step kind: {kind}")


def _exec_ops(
    ops: tuple[tuple[int, Step] | _BypassPhase | _FusedDetChain, ...],
    frontier: dict[tuple[Any, ...], Any],
    semiring: Semiring[Any],
    const_vals: dict[int, Any],
    plan: CompiledPlan,
    query: str | None,
    max_frontier_states: int | None,
    stats: _StatsTracker | None = None,
    fold_cache: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] | None = None,
    scaled_int: _ScaledIntMasses | None = None,
) -> dict[tuple[Any, ...], Any]:
    for item in ops:
        if not frontier:
            return {}
        if isinstance(item, _FusedDetChain):
            frontier = _exec_fused_chain(item, frontier, semiring, stats)
        elif isinstance(item, _BypassPhase):
            frontier = _exec_bypass_phase(
                item, frontier, semiring, const_vals, plan, query, max_frontier_states, stats, fold_cache, scaled_int
            )
        else:
            step_idx, step = item
            frontier = _exec_single_step(
                step_idx, step, frontier, semiring, const_vals, plan, query, max_frontier_states, stats, fold_cache, scaled_int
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
    stats: _StatsTracker | None = None,
    fold_cache: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] | None = None,
    scaled_int: _ScaledIntMasses | None = None,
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
                phase.inner_ops, {(): sw}, semiring, const_vals, plan, query, max_frontier_states, stats, fold_cache, scaled_int
            )
            if not inner_out:
                return {}
            out = {
                _merge_bypass_key(b_key, a_out, phase): w_trans
                for a_out, w_trans in inner_out.items()
                if not is_zero(w_trans)
            }
            if stats is not None:
                stats.observe_frontier(len(out))
            return out
        inner_out = _exec_ops(
            phase.inner_ops, {(): semiring.one}, semiring, const_vals, plan, query, max_frontier_states, stats, fold_cache, scaled_int
        )
        if not inner_out:
            return {}
        nxt: dict[tuple[Any, ...], Any] = {}
        expanded = 0
        merged = 0
        for b_key, sw in frontier.items():
            if is_zero(sw):
                continue
            for a_out, w_trans in inner_out.items():
                nw = mul(sw, w_trans)
                if is_zero(nw):
                    continue
                out_key = _merge_bypass_key(b_key, a_out, phase)
                prev = nxt.get(out_key)
                if prev is None:
                    nxt[out_key] = nw
                else:
                    nxt[out_key] = add(prev, nw)
                    if stats is not None:
                        merged += 1
                if stats is not None:
                    expanded += 1
                if max_frontier_states is not None and len(nxt) > max_frontier_states:
                    raise _format_frontier_error(
                        plan,
                        query=query,
                        actual_frontier_states=len(nxt),
                        max_frontier_states=max_frontier_states,
                        step_index=phase.end - 1,
                        step_live_vars=_step_live_labels(plan, plan.steps[phase.end - 1]),
                    )
        if stats is not None:
            stats.record_step(expanded, merged, len(nxt))
        return nxt

    # General path: factor outer frontier into nested table by_b[b_key][a_in] = w.
    if len(frontier) == 1:
        (state, sw), = frontier.items()
        if is_zero(sw):
            return {}
        b_key = tuple(state[i] for i in phase.bypass_in_indices)
        a_in = tuple(state[i] for i in phase.active_in_indices)
        inner_out = _exec_ops(
            phase.inner_ops, {a_in: sw}, semiring, const_vals, plan, query, max_frontier_states, stats, fold_cache, scaled_int
        )
        if not inner_out:
            return {}
        out = {
            _merge_bypass_key(b_key, a_out, phase): w_trans
            for a_out, w_trans in inner_out.items()
            if not is_zero(w_trans)
        }
        if stats is not None:
            stats.observe_frontier(len(out))
        return out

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
            phase.inner_ops, active, semiring, const_vals, plan, query, max_frontier_states, stats, fold_cache, scaled_int
        )
        if not inner_out:
            return {}
        out = {
            _merge_bypass_key(b_key, a_out, phase): w_trans
            for a_out, w_trans in inner_out.items()
            if not is_zero(w_trans)
        }
        if stats is not None:
            stats.observe_frontier(len(out))
        return out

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
    expanded = 0
    merged = 0
    if not use_basis:
        # Memoized nested active execution: run inner phase once per distinct
        # normalized active boundary across all bypass keys.
        for norm_key, b_entries in norm_groups.items():
            inner_out = _exec_ops(
                phase.inner_ops, dict(norm_key), semiring, const_vals, plan, query, max_frontier_states, stats, fold_cache, scaled_int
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
                    if prev is None:
                        nxt[out_key] = nw
                    else:
                        nxt[out_key] = add(prev, nw)
                        if stats is not None:
                            merged += 1
                    if stats is not None:
                        expanded += 1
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
                phase.inner_ops, {a_in: semiring.one}, semiring, const_vals, plan, query, max_frontier_states, stats, fold_cache, scaled_int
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
                    if prev is None:
                        nxt[out_key] = nw
                    else:
                        nxt[out_key] = add(prev, nw)
                        if stats is not None:
                            merged += 1
                    if stats is not None:
                        expanded += 1
                    if max_frontier_states is not None and len(nxt) > max_frontier_states:
                        raise _format_frontier_error(
                            plan,
                            query=query,
                            actual_frontier_states=len(nxt),
                            max_frontier_states=max_frontier_states,
                            step_index=phase.end - 1,
                            step_live_vars=_step_live_labels(plan, plan.steps[phase.end - 1]),
                        )
    if stats is not None:
        stats.record_step(expanded, merged, len(nxt))
    return nxt


def _compile_phase_ops(
    plan: CompiledPlan,
    const_vals: dict[int, Any],
) -> tuple[tuple[int, Step] | _BypassPhase, ...]:
    branch_prefix = [0]
    for step in plan.steps:
        branch_prefix.append(branch_prefix[-1] + (step.kind in ("CHOOSE", "DECIDE", "NTT_FOLD")))
    return _build_phase_ops(
        plan.steps,
        plan.bypass_wires,
        0,
        len(plan.steps),
        frozenset(),
        branch_prefix,
        set(const_vals),
    )


def eval_ntt_fold(
    fold: NttSubdagFold,
    *,
    _stats: _StatsTracker | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Materialize an `NttSubdagFold` into exact nonnegative integer `(domain, weights)`."""
    if fold.total_mass_bound == 0:
        if _stats is not None:
            _stats.record_step(0, 0, 0)
        return (0,), (0,)

    if fold.kind == "XOR":
        conv = xor_convolve_many(fold.arrays, mod=None)
        offset = fold.const_offset
        dom_list: list[int] = []
        wt_list: list[int] = []
        for idx, c in enumerate(conv):
            if c != 0:
                dom_list.append(idx ^ offset)
                wt_list.append(c)
        if _stats is not None:
            _stats.record_step(len(conv), 0, max(len(conv), len(dom_list)))
        return (tuple(dom_list), tuple(wt_list)) if dom_list else ((0,), (0,))

    # Additive convolution via NTT + CRT (or single prime when total_mass_bound fits).
    primes = select_ntt_primes(fold.total_mass_bound)
    offset = fold.const_offset
    if len(primes) == 1:
        p, r = primes[0]
        conv = ntt_convolve_many(fold.arrays, mod=p, root=r)
        dom_list = []
        wt_list = []
        for idx, val in enumerate(conv):
            if val != 0:
                dom_list.append(idx + offset)
                wt_list.append(val)
        if _stats is not None:
            _stats.record_step(len(conv), 0, max(len(conv), len(dom_list)))
        return (tuple(dom_list), tuple(wt_list)) if dom_list else ((0,), (0,))

    moduli = [p for p, _ in primes]
    per_prime = [ntt_convolve_many(fold.arrays, mod=p, root=r) for p, r in primes]
    out_len = len(per_prime[0])
    dom_list = []
    wt_list = []
    for idx in range(out_len):
        residues = [arr[idx] for arr in per_prime]
        val = crt_reconstruct(residues, moduli, signed=False)
        if val != 0:
            dom_list.append(idx + offset)
            wt_list.append(val)
    if _stats is not None:
        _stats.record_step(out_len * len(primes), 0, max(out_len, len(dom_list)))
    return (tuple(dom_list), tuple(wt_list)) if dom_list else ((0,), (0,))


def _get_fold_distribution(
    nid: int,
    fold: NttSubdagFold,
    fold_cache: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] | None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if fold_cache is not None:
        cached = fold_cache.get(nid)
        if cached is not None:
            return cached
        res = eval_ntt_fold(fold)
        fold_cache[nid] = res
        return res
    return eval_ntt_fold(fold)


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
    _phase_ops: tuple[tuple[int, Step] | _BypassPhase | _FusedDetChain, ...] | None = None,
    _stats: _StatsTracker | None = None,
    _fold_cache: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] | None = None,
    _scaled_int: _ScaledIntMasses | None = None,
    return_stats: bool = False,
) -> dict[tuple[Any, ...], Any] | tuple[dict[tuple[Any, ...], Any], ExecutionStats]:
    """Run the compiled frontier-DP forward pass over `semiring`.

    Returns a dictionary mapping final frontier tuples to accumulated semiring weights.
    If `plan.keep_output` is True and `output_nid` is non-constant, keys are 1-tuples `(out_val,)`.
    If `plan.keep_output` is False, keys are `()`.
    When `return_stats=True`, returns `(frontier, ExecutionStats)`.
    """
    t0 = time.perf_counter() if return_stats else 0.0
    tracker = _stats if _stats is not None else (_StatsTracker() if return_stats else None)
    limit = check_plan_budget(
        plan,
        query=query,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )
    const_vals = {n.nid: n.data for n in plan.nodes if n.op == "CONST"}
    fold_cache = _fold_cache if _fold_cache is not None else ({} if plan.ntt_folds else None)
    prior_tables = _scaled_int.prior_tables if _scaled_int is not None else None
    used_bypass = bool(use_bypass_wires and plan.bypass_wires)
    phase_ops_pre: tuple[Any, ...] | None = None
    if used_bypass and _phase_ops is None:
        phase_ops_pre = _compile_phase_ops(plan, const_vals)

    frontier: dict[tuple[Any, ...], Any] = {(): semiring.one}
    if tracker is not None:
        tracker.observe_frontier(len(frontier))
    add = semiring.add
    mul = semiring.mul
    is_zero = semiring.is_zero

    if _phase_ops is not None:
        ops = _phase_ops
    elif used_bypass:
        ops = _fuse_det_chains(
            phase_ops_pre if phase_ops_pre is not None else _compile_phase_ops(plan, const_vals),
            const_vals,
            prior_tables=prior_tables,
        )
    else:
        ops = _fuse_det_chains(
            [(idx, st) for idx, st in enumerate(plan.steps) if st.kind != "CONST"],
            const_vals,
            prior_tables=prior_tables,
        )
    frontier = _exec_ops(ops, frontier, semiring, const_vals, plan, query, limit, tracker, fold_cache, _scaled_int)

    if terminal_weight_fn is not None and frontier:
        out_frontier: dict[tuple[Any, ...], Any] = {}
        expanded = 0
        merged = 0
        for k, sw in frontier.items():
            val = const_vals[plan.output_nid] if (plan.output_nid in const_vals) else (k[0] if k else None)
            tw = terminal_weight_fn(val)
            nw = mul(sw, tw)
            if not is_zero(nw):
                prev = out_frontier.get(())
                if prev is None:
                    out_frontier[()] = nw
                else:
                    out_frontier[()] = add(prev, nw)
                    if tracker is not None:
                        merged += 1
                if tracker is not None:
                    expanded += 1
        if tracker is not None:
            tracker.record_step(expanded, merged, len(out_frontier))
        frontier = out_frontier

    if return_stats:
        assert tracker is not None
        exec_stats = tracker.freeze(
            query=query or "forward",
            program_name=plan.program_name,
            backend="bypass_dp" if used_bypass else "frontier_dp",
            planning_time_s=plan.planning_time_s,
            execution_time_s=time.perf_counter() - t0,
            num_steps=len(plan.steps),
            plan=plan,
        )
        return frontier, exec_stats
    return frontier


def run_ntt_fastpath_dist(
    plan: CompiledPlan,
    *,
    _stats: _StatsTracker | None = None,
) -> dict[int, int]:
    """Accelerate pure independent additive / XOR sums using NTT / WHT + CRT."""
    assert plan.ntt_fastpath is not None
    if plan.ntt_folds and len(plan.ntt_folds) == 1 and plan.ntt_folds[0].root_nid == plan.ntt_fastpath[1]:
        dom, wts = eval_ntt_fold(plan.ntt_folds[0], _stats=_stats)
        return {v: w for v, w in zip(dom, wts) if w != 0}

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
        result = {i: c for i, c in enumerate(conv) if c != 0}
        if _stats is not None:
            _stats.record_step(len(conv), 0, max(len(conv), len(result)))
        return result


    # Additive convolution via CRT over NTT-friendly primes
    primes = select_ntt_primes(max_coeff)
    moduli = [p for p, _ in primes]
    per_prime = [ntt_convolve_many(arrays, mod=p, root=r) for p, r in primes]
    out_len = len(per_prime[0])
    result = {}
    for idx in range(out_len):
        residues = [arr[idx] for arr in per_prime]
        val = crt_reconstruct(residues, moduli, signed=False)
        if val != 0:
            result[idx] = val
    if _stats is not None:
        _stats.record_step(out_len * len(primes), 0, max(out_len, len(result)))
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
        elif step.kind == "NTT_FOLD":
            bound *= step.node.data.total_mass_bound
    return bound


def _scaled_mass_bound(plan: CompiledPlan, scaled: _ScaledIntMasses) -> int | None:
    """Upper bound on total exact integer mass under `_ScaledIntMasses`, or None if dynamic weight."""
    bound = 1
    for step in plan.steps:
        if step.kind == "CHOOSE":
            dom, _ = step.node.data
            sw = scaled.choice_weights.get(step.nid)
            bound *= len(dom) if sw is None else max(1, sum(sw))
        elif step.kind == "NTT_FOLD":
            bound *= max(1, step.node.data.total_mass_bound)
        elif step.kind == "WEIGHT":
            if step.nid in scaled.const_weights:
                bound *= max(1, scaled.const_weights[step.nid])
            elif step.nid in scaled.prior_tables:
                tbl = scaled.prior_tables[step.nid]
                bound *= max(1, max(tbl)) if tbl else 1
            else:
                return None
    return bound


def should_use_crt(
    upper_bound: int | None,
    use_crt: bool | Literal["auto"] = "auto",
) -> bool:
    """Decide whether to run multi-prime CRT or single-pass exact Python `int`.

    In pure Python, CPython's C arbitrary-precision `int` outperforms running
    the frontier `dict` loop `k` times modulo 30-bit primes across all practical
    bit-widths (2x faster at ~50 bits, >10x at ~300 bits, >80x at ~2,500 bits).
    Accordingly, `"auto"` defaults to single-pass `ExactIntSemiring`, reserving
    multi-prime CRT for explicit `use_crt=True`. Rust selects its own arithmetic.
    """
    if use_crt not in (True, False, "auto"):
        raise ValueError("use_crt must be True, False, or 'auto'")
    if upper_bound is None:
        return False
    if use_crt is True:
        return True
    return False


def run_crt_count(
    plan: CompiledPlan,
    *,
    use_crt: bool | Literal["auto"] = "auto",
    max_frontier_states: int | None = None,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    return_stats: bool = False,
) -> int | Fraction | tuple[int | Fraction, ExecutionStats]:
    """Count valid paths using exact Python `int`, multi-prime CRT, or `Fraction`."""
    t0 = time.perf_counter() if return_stats else 0.0
    tracker = _StatsTracker() if return_stats else None
    limit = check_plan_budget(
        plan,
        query="count",
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )
    upper_bound = count_bound(plan)
    use_modular_crt = should_use_crt(upper_bound, use_crt)

    if upper_bound is None:
        mass = run_forward(
            plan, FractionSemiring(), max_frontier_states=limit, query="count", _stats=tracker
        ).get((), Fraction(0))
        ans: int | Fraction = mass.numerator if mass.denominator == 1 else mass
        backend = "fraction_dp"
    elif not use_modular_crt:
        ans = run_forward(
            plan, ExactIntSemiring(), max_frontier_states=limit, query="count", _stats=tracker
        ).get((), 0)
        backend = "exact_int_dp"
    else:
        primes = select_ntt_primes(upper_bound)
        moduli = [p for p, _ in primes]
        const_vals = {n.nid: n.data for n in plan.nodes if n.op == "CONST"}
        phase_ops = _fuse_det_chains(
            _compile_phase_ops(plan, const_vals)
            if plan.bypass_wires
            else [(idx, st) for idx, st in enumerate(plan.steps) if st.kind != "CONST"],
            const_vals,
        )
        fold_cache: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] | None = {} if plan.ntt_folds else None
        residues: list[int] = []
        for p, _ in primes:
            res = run_forward(
                plan,
                ModPSemiring(p),
                max_frontier_states=limit,
                query="count",
                _phase_ops=phase_ops,
                _stats=tracker,
                _fold_cache=fold_cache,
            )
            residues.append(res.get((), 0))
        ans = crt_reconstruct(residues, moduli, signed=False)
        backend = f"crt_dp({len(primes)} primes)"
    if return_stats:
        assert tracker is not None
        return ans, tracker.freeze(
            query="count",
            program_name=plan.program_name,
            backend=backend,
            planning_time_s=plan.planning_time_s,
            execution_time_s=time.perf_counter() - t0,
            num_steps=len(plan.steps),
            plan=plan,
        )
    return ans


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
        block.limit = max(1, 32768 // (len(shared) * max(1, len(block.actions))))
    return blocks


def count_blocks(
    blocks: list[tuple[Step, _Block]],
    mod: int | None,
    *,
    plan: CompiledPlan | None = None,
    max_frontier_states: int | None = None,
    _stats: _StatsTracker | None = None,
) -> int:
    """Only merge at branch boundaries."""
    frontier: dict[State, int] = {(): 1}
    if _stats is not None:
        _stats.observe_frontier(1)
    for block_idx, (step, block) in enumerate(blocks):
        nxt: dict[State, int] = {}
        expanded = 0
        merged = 0
        for state, mass in frontier.items():
            for _, target, weight in block.edges(state):
                prev = nxt.get(target)
                if prev is None:
                    nxt[target] = mass * weight
                else:
                    nxt[target] = prev + mass * weight
                    if _stats is not None:
                        merged += 1
                if _stats is not None:
                    expanded += 1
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
        if _stats is not None:
            _stats.record_step(expanded, merged, len(nxt))
        if mod is not None:
            for target in nxt:
                nxt[target] %= mod
        frontier = nxt
        if not frontier:
            return 0
    return frontier[()]


def _edges(
    step: Step,
    state: State,
    constants: dict[int, Any],
    fold_cache: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] | None = None,
) -> Iterator[Edge]:
    """Yield positive-mass transitions, retaining choices even when states merge."""
    node = step.node
    keep = step.keep_indices
    if step.kind == "CONST":
        yield None, state, Fraction(1)
    elif step.kind in ("CHOOSE", "DECIDE", "NTT_FOLD"):
        if step.kind == "NTT_FOLD":
            domain, weights = _get_fold_distribution(node.nid, node.data, fold_cache)
        else:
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
    return step.kind in ("CHOOSE", "DECIDE", "NTT_FOLD") or (
        step.kind == "OP" and step.node.op in ("AFFINE_MOD", "AFFINE_BIT", "AFFINE_XOR")
    )


def _partition(
    plan: CompiledPlan,
    *,
    query: str | None = None,
    max_frontier_states: int | None = None,
    _stats: _StatsTracker | None = None,
) -> tuple[list[dict[State, list[tuple[Any, State, Any]]]], list[dict[State, Any]], bool]:
    """Record reachable transitions, then sum completion masses backwards.

    Uses exact scaled integer masses whenever all choice/PRIOR/weight factors
    are rational with a finite common denominator (falling back to `Fraction`
    otherwise). Returns `(transitions, back, use_int_masses)`.
    """
    constants = {n.nid: n.data for n in plan.nodes if n.op == "CONST"}
    fold_cache: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] | None = {} if plan.ntt_folds else None
    scaled = _prepare_scaled_int_masses(plan)
    use_int = scaled is not None
    prob_sr = ProbabilitySemiring()
    nonneg_int = _NonNegIntSemiring()
    one_mass: Any = 1 if use_int else Fraction(1)
    prior_tables = scaled.prior_tables if scaled is not None else None

    frontier: set[State] = {()}
    if _stats is not None:
        _stats.observe_frontier(1)
    transitions: list[dict[State, list[tuple[Any, State, Any]]]] = []
    for step_idx, step in enumerate(plan.steps):
        kind = step.kind
        node = step.node
        keep = step.keep_indices
        n_in = len(step.live_in)
        layer: dict[State, list[tuple[Any, State, Any]]] = {}
        nxt_frontier: set[State] = set()
        expanded = 0
        merged = 0

        if kind == "CONST":
            for s in frontier:
                layer[s] = [(None, s, one_mass)]
            transitions.append(layer)
            continue

        if kind in ("CHOOSE", "DECIDE", "NTT_FOLD"):
            if kind == "NTT_FOLD":
                domain, weights = _get_fold_distribution(node.nid, node.data, fold_cache)
            elif use_int and kind == "CHOOSE" and scaled is not None and node.nid in scaled.choice_weights:
                domain = node.data[0]
                weights = scaled.choice_weights[node.nid]
            else:
                domain, weights = node.data
            if weights is None or kind == "DECIDE":
                active_pairs = [(val, one_mass) for val in domain]
            elif use_int:
                active_pairs = [(val, w) for val, w in zip(domain, weights) if w]
            else:
                active_pairs = []
                for val, w in zip(domain, weights):
                    m = prob_sr.coerce(w)
                    if m:
                        active_pairs.append((val, m))

            keep_mode, keep_fn = _compile_keep_append(n_in, keep)
            for s in frontier:
                edges: list[tuple[Any, State, Any]] = []
                for val, m in active_pairs:
                    if keep_mode == "append":
                        ns: State = s + (val,)
                    elif keep_mode == "identity":
                        ns = s
                    elif keep_mode == "empty":
                        ns = ()
                    elif keep_mode == "only_val":
                        ns = (val,)
                    else:
                        ns = keep_fn(s, val)  # type: ignore[misc]
                    edges.append((val, ns, m))
                    if _stats is not None:
                        expanded += 1
                        if ns in nxt_frontier:
                            merged += 1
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
                layer[s] = edges
        elif kind == "OP":
            eval_fn = _compile_op_eval(node, step.in_index, constants, prior_tables=prior_tables)
            keep_mode, keep_fn = _compile_keep_append(n_in, keep)
            for s in frontier:
                val = eval_fn(s)
                if keep_mode == "append":
                    ns = s + (val,)
                elif keep_mode == "identity":
                    ns = s
                elif keep_mode == "empty":
                    ns = ()
                elif keep_mode == "only_val":
                    ns = (val,)
                else:
                    ns = keep_fn(s, val)  # type: ignore[misc]
                layer[s] = [(val, ns, one_mass)]
                if _stats is not None:
                    expanded += 1
                    if ns in nxt_frontier:
                        merged += 1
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
        elif kind == "REQUIRE":
            if step.nid in constants:
                if constants[step.nid]:
                    keep_mode, keep_fn = _compile_keep_no_append(n_in, keep)
                    for s in frontier:
                        ns = s if keep_mode == "identity" else (() if keep_mode == "empty" else keep_fn(s))  # type: ignore[misc]
                        layer[s] = [(None, ns, one_mass)]
                        if _stats is not None:
                            expanded += 1
                            if ns in nxt_frontier:
                                merged += 1
                        nxt_frontier.add(ns)
                else:
                    for s in frontier:
                        layer[s] = []
            else:
                idx = step.in_index[step.nid]
                keep_mode, keep_fn = _compile_keep_no_append(n_in, keep)
                for s in frontier:
                    if s[idx]:
                        ns = s if keep_mode == "identity" else (() if keep_mode == "empty" else keep_fn(s))  # type: ignore[misc]
                        layer[s] = [(None, ns, one_mass)]
                        if _stats is not None:
                            expanded += 1
                            if ns in nxt_frontier:
                                merged += 1
                        nxt_frontier.add(ns)
                    else:
                        layer[s] = []
        elif kind == "WEIGHT":
            keep_mode, keep_fn = _compile_keep_no_append(n_in, keep)
            if step.nid in constants:
                if use_int and scaled is not None and step.nid in scaled.const_weights:
                    cm: Any = scaled.const_weights[step.nid]
                else:
                    cm = prob_sr.coerce(constants[step.nid])
                if cm:
                    for s in frontier:
                        ns = s if keep_mode == "identity" else (() if keep_mode == "empty" else keep_fn(s))  # type: ignore[misc]
                        layer[s] = [(None, ns, cm)]
                        if _stats is not None:
                            expanded += 1
                            if ns in nxt_frontier:
                                merged += 1
                        nxt_frontier.add(ns)
                else:
                    for s in frontier:
                        layer[s] = []
            else:
                idx = step.in_index[step.nid]
                coerce_fn = nonneg_int.coerce if use_int else prob_sr.coerce
                for s in frontier:
                    m = coerce_fn(s[idx])
                    if m:
                        ns = s if keep_mode == "identity" else (() if keep_mode == "empty" else keep_fn(s))  # type: ignore[misc]
                        layer[s] = [(None, ns, m)]
                        if _stats is not None:
                            expanded += 1
                            if ns in nxt_frontier:
                                merged += 1
                        nxt_frontier.add(ns)
                    else:
                        layer[s] = []
        else:
            for s in frontier:
                edges = list(_edges(step, s, constants, fold_cache))
                layer[s] = edges
                for _, ns, _ in edges:
                    if _stats is not None:
                        expanded += 1
                        if ns in nxt_frontier:
                            merged += 1
                    nxt_frontier.add(ns)

        if _stats is not None:
            _stats.record_step(expanded, merged, len(nxt_frontier))
        transitions.append(layer)
        frontier = nxt_frontier
        if not frontier:
            return [], [{}], use_int

    back: list[dict[State, Any]] = [{} for _ in range(len(transitions) + 1)]
    back[-1] = {s: one_mass for s in frontier}
    if use_int:
        for t in reversed(range(len(transitions))):
            suffix = back[t + 1]
            cur_back = back[t]
            for state, edges in transitions[t].items():
                mass = 0
                for _, ns, w in edges:
                    sm = suffix.get(ns)
                    if sm is not None:
                        mass += w * sm
                if mass:
                    cur_back[state] = mass
    else:
        zero_f = Fraction(0)
        for t in reversed(range(len(transitions))):
            suffix = back[t + 1]
            cur_back = back[t]
            for state, edges in transitions[t].items():
                mass = zero_f
                for _, ns, w in edges:
                    sm = suffix.get(ns)
                    if sm is not None:
                        mass += w * sm
                if mass:
                    cur_back[state] = mass
    return transitions, back, use_int


def run_marginals(
    prog: TracedProgram,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    return_stats: bool = False,
) -> dict[int, dict[Any, Fraction]] | tuple[dict[int, dict[Any, Fraction]], ExecutionStats]:
    """Combine prefix and suffix masses once per edge for every choice."""
    plan = compile_program(prog, keep_output=False, keep_assignments=True)
    t0 = time.perf_counter() if return_stats else 0.0
    tracker = _StatsTracker() if return_stats else None
    limit = check_plan_budget(
        plan,
        query="marginals",
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )
    transitions, back, use_int = _partition(plan, query="marginals", max_frontier_states=limit, _stats=tracker)
    if not back[0]:
        if return_stats:
            assert tracker is not None
            return {}, tracker.freeze(
                query="marginals",
                program_name=plan.program_name,
                backend="forward_backward",
                planning_time_s=plan.planning_time_s,
                execution_time_s=time.perf_counter() - t0,
                num_steps=len(plan.steps),
                plan=plan,
            )
        return {}
    total = back[0][()]
    prefix: dict[State, Any] = {(): 1 if use_int else Fraction(1)}
    result: dict[int, dict[Any, Fraction]] = {}
    for t, step in enumerate(plan.steps):
        nxt: dict[State, Any] = {}
        is_assign = _is_assignment(step)
        masses: dict[Any, Any] = {}
        layer = transitions[t]
        back_next = back[t + 1]
        for state, prior in prefix.items():
            for val, ns, weight in layer[state]:
                bn = back_next.get(ns)
                if bn is None:
                    continue
                mass = prior * weight
                prev_n = nxt.get(ns)
                nxt[ns] = mass if prev_n is None else prev_n + mass
                if is_assign:
                    contrib = mass * bn
                    prev_m = masses.get(val)
                    masses[val] = contrib if prev_m is None else prev_m + contrib
        if masses:
            if use_int:
                result[step.nid] = {v: Fraction(w, total) for v, w in masses.items()}
            else:
                result[step.nid] = {v: w / total for v, w in masses.items()}
        prefix = nxt
    if return_stats:
        assert tracker is not None
        return result, tracker.freeze(
            query="marginals",
            program_name=plan.program_name,
            backend="forward_backward",
            planning_time_s=plan.planning_time_s,
            execution_time_s=time.perf_counter() - t0,
            num_steps=len(plan.steps),
            plan=plan,
        )
    return result


def run_sample(
    prog: TracedProgram,
    n: int = 1,
    *,
    seed: int | None = None,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    return_stats: bool = False,
) -> list[Any] | tuple[list[Any], ExecutionStats]:
    """Draw independent samples with exact integer tickets for rational masses."""
    plan = compile_program(
        prog,
        keep_output=False,
        extra_protected_roots=(prog.output_nid,) if prog.output_nid is not None else (),
    )
    if plan.has_decisions:
        raise TypeError("Cannot call `sample()` on a program with `decide()` nodes; use `best()`.")
    t0 = time.perf_counter() if return_stats else 0.0
    tracker = _StatsTracker() if return_stats else None
    limit = check_plan_budget(
        plan,
        query="sample",
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )
    transitions, z_back, use_int = _partition(plan, query="sample", max_frontier_states=limit, _stats=tracker)
    if not z_back[0]:
        raise ValueError("Cannot sample from a program with zero valid paths.")
    num_steps = len(plan.steps)
    step_choice_nid = [s.nid if _is_assignment(s) else None for s in plan.steps]
    # Re-evaluate only the output DAG. Dead table calls and constraint-only
    # expressions are not part of the sampled value.
    output_nodes = dependency_order(plan.nodes, [] if prog.output_nid is None else [prog.output_nid])
    rng = random.Random(seed)
    randrange = rng.randrange
    bisect_right = bisect.bisect_right
    # Lazily cached cumulative integer ticket tables per (step, state) for multi-draw reuse.
    # Each entry is either (single_cval, single_next_state, None, 0) or (cvals, nstates, cum_tickets, total).
    draw_cache: list[dict[State, tuple[Any, Any, list[int] | None, int]]] = [{} for _ in range(num_steps)]
    samples: list[Any] = []
    for _ in range(n):
        state: tuple[Any, ...] = ()
        assignment: dict[int, Any] = {}
        for t in range(num_steps):
            cache_t = draw_cache[t]
            entry = cache_t.get(state)
            if entry is None:
                edges = transitions[t][state]
                zb_next = z_back[t + 1]
                if len(edges) == 1:
                    cval0, ns0, _ = edges[0]
                    entry = (cval0, ns0, None, 0)
                else:
                    cvals: list[Any] = []
                    nstates: list[State] = []
                    raw_wts: list[Any] = []
                    for cv, ns, ew in edges:
                        zb_val = zb_next.get(ns)
                        if zb_val is not None:
                            cvals.append(cv)
                            nstates.append(ns)
                            raw_wts.append(ew * zb_val)
                    if len(cvals) == 1:
                        entry = (cvals[0], nstates[0], None, 0)
                    else:
                        if use_int:
                            tickets = raw_wts
                        else:
                            scale = math.lcm(*(w.denominator for w in raw_wts))
                            tickets = [w.numerator * (scale // w.denominator) for w in raw_wts]
                        cum: list[int] = []
                        running = 0
                        for tk in tickets:
                            running += tk
                            cum.append(running)
                        entry = (cvals, nstates, cum, running)
                cache_t[state] = entry

            if entry[2] is None:
                cval, nxt_state = entry[0], entry[1]
            else:
                idx = bisect_right(entry[2], randrange(entry[3]))
                cval = entry[0][idx]
                nxt_state = entry[1][idx]
            cid = step_choice_nid[t]
            if cid is not None:
                assignment[cid] = cval
            state = nxt_state
        samples.append(eval_concrete(output_nodes, prog.output_nid, prog.output_structure, assignment))
    if return_stats:
        assert tracker is not None
        return samples, tracker.freeze(
            query="sample",
            program_name=plan.program_name,
            backend="forward_backward",
            planning_time_s=plan.planning_time_s,
            execution_time_s=time.perf_counter() - t0,
            num_steps=len(plan.steps),
            plan=plan,
        )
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
    return_stats: bool = False,
) -> BestResult | tuple[BestResult, ExecutionStats]:
    """Exact backward Bellman DP mixing `choose` (expectation) and `decide` (max/min)."""
    plan = compile_program(prog, keep_output=True, use_abelian_pass=False, use_geometric_planner=False)
    t0 = time.perf_counter() if return_stats else 0.0
    tracker = _StatsTracker() if return_stats else None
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
    if tracker is not None:
        tracker.observe_frontier(1)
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
        expanded = 0
        merged = 0
        for edges in layer.values():
            for _, ns, _ in edges:
                if tracker is not None:
                    expanded += 1
                    if ns in nxt_reachable:
                        merged += 1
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
        if tracker is not None:
            tracker.record_step(expanded, merged, len(nxt_reachable))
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
    result = BestResult(Fraction(values[()], scale), decisions, output)
    if return_stats:
        assert tracker is not None
        return result, tracker.freeze(
            query="best",
            program_name=plan.program_name,
            backend="expectimax_blocks" if blocks else "expectimax_dp",
            planning_time_s=plan.planning_time_s,
            execution_time_s=time.perf_counter() - t0,
            num_steps=len(schedule),
            plan=plan,
        )
    return result


