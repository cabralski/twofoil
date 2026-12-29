"""Frontier-DP / tensor-network execution engine for twofoil."""

from __future__ import annotations

import bisect
import concurrent.futures
import contextvars
import math
import operator
import pickle
import random
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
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
    estimate_frontier_bytes_per_state,
)
from twofoil.geometry import (
    PrecisionBudget,
    assess_cut_compression,
    budget_precision,
)
from twofoil.ir import Node, TracedProgram
from twofoil.native import (
    is_native_enabled,
    native_available,
    run_native_frontier,
    run_native_sliced_scalar_batch,
)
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
    num_slices: int = 1
    estimated_memory_mb: float = 0.0
    execution_engine: str = "python"

    def summary(self) -> str:
        eng_tag = f" | {self.execution_engine}" if self.execution_engine != "python" else ""
        lines = [
            f"Twofoil Stats: {self.query}({self.program_name}) [{self.backend}{eng_tag}]",
            f"  planning time: {self.planning_time_s * 1000:.2f} ms (planner={self.selected_planner})",
            f"  execution time: {self.execution_time_s * 1000:.2f} ms ({self.num_steps} steps)",
            f"  peak actual frontier states: {self.peak_frontier_states:,}",
            f"  total expanded states: {self.total_expanded_states:,}",
            f"  total merged states: {self.total_merged_states:,}",
        ]
        if self.num_slices > 1:
            lines.append(f"  slices evaluated: {self.num_slices:,}")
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
    execution_engine: str = "python"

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
        num_slices: int = 1,
        estimated_memory_mb: float | None = None,
        execution_engine: str | None = None,
    ) -> ExecutionStats:
        eng = execution_engine if execution_engine is not None else self.execution_engine
        est_mem = estimated_memory_mb
        if est_mem is None:
            est_mem = 0.0
            if plan is not None and self.peak_frontier_states:
                if eng.startswith("rust_"):
                    bits = 64 if eng == "rust_modp" else (128 if eng == "rust_u128" else 256)
                    bps = estimate_frontier_bytes_per_state(plan.peak_live_vars, native=True, value_bits=bits)
                    est_mem = self.peak_frontier_states * bps / (1024 * 1024)
                else:
                    est_mem = plan.estimate_memory_mb(self.peak_frontier_states)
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
            num_slices=num_slices,
            estimated_memory_mb=est_mem,
            execution_engine=eng,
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


def _require_native(plan: CompiledPlan) -> None:
    """Reject silent fallback only when the caller explicitly requested Rust."""
    if plan.selected_backend != "native":
        return
    if not is_native_enabled():
        reason = "disabled" if native_available() else "not installed"
        raise RuntimeError(f"Requested backend='native' but _twofoil_native is {reason}.")
    raise RuntimeError(
        f"Program {plan.program_name!r} is not eligible for backend='native'. "
        "Use backend='auto' for automatic fallback."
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
    used_bypass = bool(use_bypass_wires and plan.bypass_wires and plan.selected_backend != "native")
    phase_ops_pre: tuple[Any, ...] | None = None
    has_active_bypass = False
    if used_bypass and _phase_ops is None:
        phase_ops_pre = _compile_phase_ops(plan, const_vals)
        has_active_bypass = any(isinstance(op, _BypassPhase) for op in phase_ops_pre)

    # Optional Rust native fastpath for exact integer / scaled-integer / ModP sweeps
    if (
        is_native_enabled()
        and terminal_weight_fn is None
        and _phase_ops is None
        and not has_active_bypass
        and type(semiring) in (ExactIntSemiring, _NonNegIntSemiring, ModPSemiring)
    ):
        is_mod_sr = type(semiring) is ModPSemiring
        ub: int | None = None
        if not is_mod_sr:
            ub = _scaled_mass_bound(plan, _scaled_int) if _scaled_int is not None else count_bound(plan)
        native_res = run_native_frontier(
            plan,
            mode="modp" if is_mod_sr else "auto",
            upper_bound=ub,
            mod_p=semiring.mod if is_mod_sr else None,
            require_nonneg=isinstance(semiring, _NonNegIntSemiring),
            max_frontier_states=limit,
            scaled_int=_scaled_int,
            fold_cache=fold_cache,
            eval_fold_fn=eval_ntt_fold,
            format_frontier_error_fn=_format_frontier_error,
            step_live_labels_fn=_step_live_labels,
            query=query,
        )
        if native_res is not None:
            out_frontier, (pk, exp_n, mrg_n, eng_name, _np) = native_res
            if tracker is not None:
                tracker.observe_frontier(pk)
                tracker.total_expanded_states += exp_n
                tracker.total_merged_states += mrg_n
                tracker.execution_engine = eng_name
            if return_stats:
                assert tracker is not None
                exec_stats = tracker.freeze(
                    query=query or "forward",
                    program_name=plan.program_name,
                    backend="native_frontier" if plan.selected_backend == "native" else "frontier_dp",
                    planning_time_s=plan.planning_time_s,
                    execution_time_s=time.perf_counter() - t0,
                    num_steps=len(plan.steps),
                    plan=plan,
                    execution_engine=eng_name,
                )
                return out_frontier, exec_stats
            return out_frontier

    _require_native(plan)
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
    exec_engine = "python"

    # Optional Rust native fastpath (single-pass u128, 4x62-bit SIMD Parallel CRT, or BigInt)
    if is_native_enabled():
        has_active_bypass = False
        if plan.bypass_wires and plan.selected_backend != "native":
            const_vals_b = {n.nid: n.data for n in plan.nodes if n.op == "CONST"}
            has_active_bypass = any(
                isinstance(op, _BypassPhase) for op in _compile_phase_ops(plan, const_vals_b)
            )
        if not has_active_bypass:
            if use_modular_crt:
                n_mode = "crt"
            elif use_crt is False and upper_bound is not None and upper_bound.bit_length() > 128:
                n_mode = "bigint"
            else:
                n_mode = "auto"
            native_res = run_native_frontier(
                plan,
                mode=n_mode,
                upper_bound=upper_bound,
                require_nonneg=False,
                max_frontier_states=limit,
                eval_fold_fn=eval_ntt_fold,
                format_frontier_error_fn=_format_frontier_error,
                step_live_labels_fn=_step_live_labels,
                query="count",
            )
            if native_res is not None:
                out_map, (pk, exp_n, mrg_n, eng_name, n_primes) = native_res
                ans = out_map.get((), 0)
                backend = f"crt_dp({n_primes} primes)" if n_primes else "exact_int_dp"
                if plan.selected_backend == "native":
                    backend = "native_frontier"
                if return_stats:
                    assert tracker is not None
                    tracker.observe_frontier(pk)
                    tracker.total_expanded_states += exp_n
                    tracker.total_merged_states += mrg_n
                    return ans, tracker.freeze(
                        query="count",
                        program_name=plan.program_name,
                        backend=backend,
                        planning_time_s=plan.planning_time_s,
                        execution_time_s=time.perf_counter() - t0,
                        num_steps=len(plan.steps),
                        plan=plan,
                        execution_engine=eng_name,
                    )
                return ans

    _require_native(plan)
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
        if tracker is not None:
            exec_engine = tracker.execution_engine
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
            execution_engine=exec_engine,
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
    """Only merge at branch boundaries. Dispatches to Rust native core when enabled."""
    if plan is not None and is_native_enabled():
        ub = count_bound(plan)
        # The unfused Rust sweep can transiently exceed a cap that the
        # repeated-block schedule satisfies at every branch boundary.
        try:
            native_res = run_native_frontier(
                plan,
                mode="modp" if mod is not None else "auto",
                upper_bound=ub,
                mod_p=mod,
                require_nonneg=False,
                max_frontier_states=max_frontier_states,
                eval_fold_fn=eval_ntt_fold,
                format_frontier_error_fn=_format_frontier_error,
                step_live_labels_fn=_step_live_labels,
                query="count",
            )
        except FrontierTooWideError:
            native_res = None
        if native_res is not None:
            out_map, (pk, exp_n, mrg_n, eng_name, _np) = native_res
            if _stats is not None:
                _stats.observe_frontier(pk)
                _stats.total_expanded_states += exp_n
                _stats.total_merged_states += mrg_n
                _stats.execution_engine = eng_name
            return out_map.get((), 0)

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
    return_stats: bool = False,
) -> tuple[Fraction, dict[int, Any]] | tuple[tuple[Fraction, dict[int, Any]], ExecutionStats]:
    """Keep one predecessor per reachable state, then recover an optimal witness."""
    query = "maximize" if maximize else "minimize"
    plan = compile_program(prog, keep_output=True, keep_assignments=True)
    t0 = time.perf_counter() if return_stats else 0.0
    tracker = _StatsTracker() if return_stats else None
    limit = check_plan_budget(
        plan,
        query=query,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )
    constants = {n.nid: n.data for n in plan.nodes if n.op == "CONST"}
    frontier: dict[State, Any] = {(): None}
    if tracker is not None:
        tracker.observe_frontier(1)
    history = []
    for step_idx, step in enumerate(plan.steps):
        layer: dict[State, tuple[State, Any]] = {}
        expanded = 0
        merged = 0
        for state in frontier:
            for value, ns, _ in _edges(step, state, constants):
                if ns in layer:
                    if tracker is not None:
                        merged += 1
                else:
                    layer[ns] = (state, value)
                if tracker is not None:
                    expanded += 1
                if limit is not None and len(layer) > limit:
                    raise _format_frontier_error(
                        plan,
                        query=query,
                        actual_frontier_states=len(layer),
                        max_frontier_states=limit,
                        step_index=step_idx,
                        step_live_vars=_step_live_labels(plan, step),
                    )
        if tracker is not None and step.kind != "CONST":
            tracker.record_step(expanded, merged, len(layer))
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
    if return_stats:
        assert tracker is not None
        return (optimum, assignment), tracker.freeze(
            query=query,
            program_name=plan.program_name,
            backend="extreme_dp",
            planning_time_s=plan.planning_time_s,
            execution_time_s=time.perf_counter() - t0,
            num_steps=len(plan.steps),
            plan=plan,
        )
    return optimum, assignment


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


# ---------------------------------------------------------------------------
# Exact ATG half_perimeter-guided index slicing (ATG §1-2)
# ---------------------------------------------------------------------------


_QUICK_FOLD_OPS: dict[str, Callable[..., Any]] = {
    "ADD": operator.add,
    "SUB": operator.sub,
    "MUL": operator.mul,
    "XOR": operator.xor,
    "BAND": operator.and_,
    "BOR": operator.or_,
    "LSHIFT": operator.lshift,
    "RSHIFT": operator.rshift,
    "NEG": operator.neg,
    "LNOT": operator.not_,
    "EQ": operator.eq,
    "NE": operator.ne,
    "LT": operator.lt,
    "LE": operator.le,
    "GT": operator.gt,
    "GE": operator.ge,
    "TUPLE": lambda *xs: xs,
}


def _quick_is_unsat(prog: TracedProgram) -> bool:
    """Fast O(|V|) constant-folding check detecting immediately impossible slices."""
    if not prog.requires:
        return False
    known: dict[int, Any] = {}
    for node in prog.nodes:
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
        elif op in ("FLOORDIV", "MOD"):
            a, b = node.args
            if a in known and b in known:
                bv = known[b]
                if bv != 0:
                    try:
                        known[node.nid] = (
                            known[a] // bv if op == "FLOORDIV" else known[a] % bv
                        )
                    except TypeError:
                        pass
        elif op in _QUICK_FOLD_OPS and all(a in known for a in node.args):
            try:
                known[node.nid] = _QUICK_FOLD_OPS[op](*(known[a] for a in node.args))
            except (TypeError, ValueError, ZeroDivisionError):
                pass
    for r in prog.requires:
        if r in known and not known[r]:
            return True
    return False


def condition_program(prog: TracedProgram, nid: int, value: Any) -> TracedProgram:
    """Fix a CHOOSE node `nid` to constant `value`, returning a residual `TracedProgram`."""
    orig = prog.nodes[nid]
    if orig.op != "CHOOSE":
        raise ValueError(f"Node {nid} is {orig.op}, expected CHOOSE")
    new_nodes = list(prog.nodes)
    new_nodes[nid] = Node(nid, "CONST", (), value, orig.name)
    # Clear graph_constraints since conditioning alters the free edge structure.
    return replace(prog, nodes=tuple(new_nodes), graph_constraints=())


def _choice_slice_branches(
    node: Node,
    *,
    allow_poly: bool = False,
) -> tuple[list[tuple[Any, Any]], Any] | None:
    """Group distinct nonzero-weight values of a CHOOSE node preserving multiplicity."""
    if node.op != "CHOOSE":
        return None
    dom, wts = node.data
    has_poly = wts is not None and any(isinstance(w, Poly) for w in wts)
    if has_poly and not allow_poly:
        return None
    grouped: dict[tuple[type, Any], list[Any]] = {}
    prior_total: Any = Poly({}) if has_poly else 0
    for idx, val in enumerate(dom):
        raw_w = 1 if wts is None else wts[idx]
        if has_poly:
            w_val: Any = raw_w if isinstance(raw_w, Poly) else Poly.constant(
                Fraction(str(raw_w)) if isinstance(raw_w, float) else raw_w
            )
            prior_total = prior_total + w_val
            if w_val.is_zero:
                continue
        else:
            w_val = Fraction(str(raw_w)) if isinstance(raw_w, float) else raw_w
            prior_total += w_val
            if w_val == 0:
                continue
        key = (type(val), val)
        entry = grouped.get(key)
        if entry is None:
            grouped[key] = [val, w_val]
        else:
            entry[1] = entry[1] + w_val
    return [(item[0], item[1]) for item in grouped.values()], prior_total


def select_slice_variable(
    prog: TracedProgram,
    plan: CompiledPlan,
    *,
    explicit_nids: Sequence[int] = (),
    allow_poly: bool = False,
) -> int | None:
    """Select the highest-leverage CHOOSE variable to slice on.

    Combines `plan.peak_bottleneck_nids()` and ATG `half_perimeter * log2(d)`
    slicing candidates so chosen variables actively relieve the peak frontier
    while maximizing geometric perimeter drop per branch.
    """
    for nid in explicit_nids:
        if 0 <= nid < len(prog.nodes) and prog.nodes[nid].op == "CHOOSE":
            branches = _choice_slice_branches(prog.nodes[nid], allow_poly=allow_poly)
            if branches is not None and len(branches[0]) >= 2:
                return nid

    peak_set = set(plan.peak_bottleneck_nids())

    # Primary selector: ATG half_perimeter * log2(d) candidate that is ALSO live at peak frontier
    best_peak_cand: tuple[float, int] | None = None
    best_any_cand: tuple[float, int] | None = None
    for cand in plan.slicing_candidates:
        if 0 <= cand.nid < len(prog.nodes) and prog.nodes[cand.nid].op == "CHOOSE":
            branches = _choice_slice_branches(prog.nodes[cand.nid], allow_poly=allow_poly)
            if branches is not None and len(branches[0]) >= 2:
                # Favor high perimeter drop with a gentle penalty for huge branching factors
                branch_bits = math.log2(len(branches[0]))
                score = cand.perimeter_drop / max(1.0, 0.5 + 0.5 * branch_bits)
                if cand.nid in peak_set:
                    if best_peak_cand is None or score > best_peak_cand[0]:
                        best_peak_cand = (score, cand.nid)
                if best_any_cand is None or score > best_any_cand[0]:
                    best_any_cand = (score, cand.nid)
    if best_peak_cand is not None:
        return best_peak_cand[1]
    if best_any_cand is not None:
        return best_any_cand[1]

    # Fallback: first sliceable CHOOSE variable live at the peak frontier (preferring smaller domain)
    peak_choices: list[tuple[int, int]] = []
    for nid in plan.peak_bottleneck_nids():
        if 0 <= nid < len(prog.nodes) and prog.nodes[nid].op == "CHOOSE":
            branches = _choice_slice_branches(prog.nodes[nid], allow_poly=allow_poly)
            if branches is not None and len(branches[0]) >= 2:
                peak_choices.append((len(branches[0]), nid))
    if peak_choices:
        peak_choices.sort()
        return peak_choices[0][1]

    # Final fallback: any sliceable CHOOSE node
    for node in prog.nodes:
        if node.op == "CHOOSE":
            branches = _choice_slice_branches(node, allow_poly=allow_poly)
            if branches is not None and len(branches[0]) >= 2:
                return node.nid
    return None


def _needs_slicing(
    plan: CompiledPlan,
    *,
    max_frontier_states: int | None,
    memory_budget_mb: float | None,
    max_cut_bits: float | None,
    semiring_kind: str = "int",
) -> bool:
    limit = resolve_frontier_limit(
        plan,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
    )
    if memory_budget_mb is not None:
        sem_cap = plan.estimate_states_for_memory(float(memory_budget_mb), semiring_kind=semiring_kind)
        limit = sem_cap if limit is None else min(limit, sem_cap)
    if max_cut_bits is not None and plan.peak_cut_bits > max_cut_bits + 1e-9:
        return True
    if limit is not None:
        limit_bits = math.log2(limit)
        if plan.unconstrained_cut_bits > limit_bits + 1e-9 or plan.peak_cut_bits > limit_bits + 1e-9:
            return True
    return False


@dataclass
class _SliceStats:
    """Aggregated runtime statistics across all evaluated slices."""

    planning_time_s: float = 0.0
    peak_frontier_states: int = 0
    total_expanded_states: int = 0
    total_merged_states: int = 0
    num_steps: int = 0
    num_slices: int = 0
    estimated_memory_mb: float = 0.0
    selected_planner: str = "auto"
    execution_engine: str = ""

    def record_engine(self, engine: str) -> None:
        if engine:
            self.execution_engine = engine if self.execution_engine in ("", engine) else "mixed"

    def merge_exec(self, stats: ExecutionStats) -> None:
        self.record_engine(stats.execution_engine)
        self.planning_time_s += stats.planning_time_s
        if stats.peak_frontier_states > self.peak_frontier_states:
            self.peak_frontier_states = stats.peak_frontier_states
        self.total_expanded_states += stats.total_expanded_states
        self.total_merged_states += stats.total_merged_states
        self.num_steps += stats.num_steps
        self.num_slices += max(1, stats.num_slices)
        if stats.estimated_memory_mb > self.estimated_memory_mb:
            self.estimated_memory_mb = stats.estimated_memory_mb
        if stats.selected_planner and stats.selected_planner != "none":
            self.selected_planner = stats.selected_planner

    def merge_slice(self, other: "_SliceStats") -> None:
        self.record_engine(other.execution_engine)
        self.planning_time_s += other.planning_time_s
        if other.peak_frontier_states > self.peak_frontier_states:
            self.peak_frontier_states = other.peak_frontier_states
        self.total_expanded_states += other.total_expanded_states
        self.total_merged_states += other.total_merged_states
        self.num_steps += other.num_steps
        self.num_slices += other.num_slices
        if other.estimated_memory_mb > self.estimated_memory_mb:
            self.estimated_memory_mb = other.estimated_memory_mb
        if other.selected_planner and other.selected_planner != "none":
            self.selected_planner = other.selected_planner

    def freeze(self, *, query: str, program_name: str, execution_time_s: float) -> ExecutionStats:
        return ExecutionStats(
            query=query,
            program_name=program_name,
            backend="sliced_dp",
            planning_time_s=self.planning_time_s,
            execution_time_s=execution_time_s,
            peak_frontier_states=self.peak_frontier_states,
            total_expanded_states=self.total_expanded_states,
            total_merged_states=self.total_merged_states,
            num_steps=self.num_steps,
            selected_planner=self.selected_planner,
            num_slices=max(1, self.num_slices),
            estimated_memory_mb=self.estimated_memory_mb,
            execution_engine=self.execution_engine or "python",
        )


def _is_picklable(obj: Any) -> bool:
    try:
        pickle.dumps(obj)
        return True
    except Exception:
        return False


def _slice_count_worker(payload: tuple[Any, ...]) -> tuple[int | Fraction, _SliceStats]:
    (
        sub_prog,
        mod,
        use_crt,
        max_frontier_states,
        memory_budget_mb,
        max_cut_bits,
        rem_explicit,
        max_depth,
        depth,
        planner,
        trials,
        radius,
        seed,
        planning_budget_ms,
        track_stats,
        require_native,
    ) = payload
    acc = _SliceStats() if track_stats else None
    val = run_sliced_count(
        sub_prog,
        mod=mod,
        use_crt=use_crt,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        slice_nids=rem_explicit,
        max_depth=max_depth,
        planner=planner,
        trials=trials,
        radius=radius,
        seed=seed,
        planning_budget_ms=planning_budget_ms,
        workers=1,
        require_native=require_native,
        _depth=depth,
        _stats_acc=acc,
    )
    return val, acc if acc is not None else _SliceStats()


def _slice_prob_worker(payload: tuple[Any, ...]) -> tuple[Fraction, _SliceStats]:
    (
        sub_prog,
        max_frontier_states,
        memory_budget_mb,
        max_cut_bits,
        rem_explicit,
        max_depth,
        depth,
        planner,
        trials,
        radius,
        seed,
        planning_budget_ms,
        track_stats,
        require_native,
    ) = payload
    acc = _SliceStats() if track_stats else None
    val = run_sliced_prob(
        sub_prog,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        slice_nids=rem_explicit,
        max_depth=max_depth,
        planner=planner,
        trials=trials,
        radius=radius,
        seed=seed,
        planning_budget_ms=planning_budget_ms,
        workers=1,
        require_native=require_native,
        _depth=depth,
        _stats_acc=acc,
    )
    return val, acc if acc is not None else _SliceStats()


def _slice_dist_worker(payload: tuple[Any, ...]) -> tuple[dict[Any, Fraction], _SliceStats]:
    (
        sub_prog,
        max_frontier_states,
        memory_budget_mb,
        max_cut_bits,
        rem_explicit,
        max_depth,
        depth,
        planner,
        trials,
        radius,
        seed,
        planning_budget_ms,
        track_stats,
        require_native,
    ) = payload
    acc = _SliceStats() if track_stats else None
    val = _run_sliced_unnormalized_dist(
        sub_prog,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        slice_nids=rem_explicit,
        max_depth=max_depth,
        planner=planner,
        trials=trials,
        radius=radius,
        seed=seed,
        planning_budget_ms=planning_budget_ms,
        workers=1,
        require_native=require_native,
        _depth=depth,
        _stats_acc=acc,
    )
    return val, acc if acc is not None else _SliceStats()


def _slice_gf_worker(payload: tuple[Any, ...]) -> tuple[Poly, _SliceStats]:
    (
        sub_prog,
        exact_rational,
        max_frontier_states,
        memory_budget_mb,
        max_cut_bits,
        rem_explicit,
        max_depth,
        depth,
        planner,
        trials,
        radius,
        seed,
        planning_budget_ms,
        track_stats,
    ) = payload
    acc = _SliceStats() if track_stats else None
    val = run_sliced_gf(
        sub_prog,
        exact_rational=exact_rational,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        slice_nids=rem_explicit,
        max_depth=max_depth,
        planner=planner,
        trials=trials,
        radius=radius,
        seed=seed,
        planning_budget_ms=planning_budget_ms,
        workers=1,
        _depth=depth,
        _stats_acc=acc,
    )
    return val, acc if acc is not None else _SliceStats()


def _map_slice_tasks(
    worker_fn: Callable[[tuple[Any, ...]], tuple[Any, _SliceStats]],
    payloads: list[tuple[Any, ...]],
    workers: int,
    sample_prog: TracedProgram,
) -> list[tuple[Any, _SliceStats]]:
    if workers <= 1 or len(payloads) <= 1:
        return [worker_fn(p) for p in payloads]
    max_w = min(workers, len(payloads))
    # A fork cannot inherit Rayon's worker threads. Rust releases the GIL
    # during execution, so native slice workers can safely share a process.
    if not native_available() and _is_picklable(sample_prog):
        try:
            with concurrent.futures.ProcessPoolExecutor(max_workers=max_w) as pool:
                return list(pool.map(worker_fn, payloads))
        except Exception:
            pass
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as pool:
        jobs = [pool.submit(contextvars.copy_context().run, worker_fn, p) for p in payloads]
        return [job.result() for job in jobs]


def run_sliced_count(
    prog: TracedProgram,
    *,
    mod: int | None = None,
    use_crt: bool | Literal["auto"] = "auto",
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    slice_nids: Sequence[int] = (),
    max_depth: int = 8,
    planner: str = "auto",
    trials: int = 64,
    radius: int = 3,
    seed: int = 0,
    planning_budget_ms: float | None = None,
    workers: int = 1,
    require_native: bool = False,
    return_stats: bool = False,
    _depth: int = 0,
    _stats_acc: _SliceStats | None = None,
) -> int | Fraction | tuple[int | Fraction, ExecutionStats]:
    """Exact count with recursive ATG-perimeter-guided index slicing and residual recompilation."""
    if _depth == 0 and (type(workers) is not int or workers < 1):
        raise ValueError("workers must be a positive integer")
    t0 = time.perf_counter() if (return_stats and _depth == 0) else 0.0
    stats_acc = _stats_acc if _stats_acc is not None else (_SliceStats() if return_stats else None)

    if _depth > 0 and _quick_is_unsat(prog):
        if stats_acc is not None:
            stats_acc.num_slices += 1
        return (0, stats_acc.freeze(query="count", program_name=prog.name, execution_time_s=0.0)) if return_stats else 0

    plan = compile_program(
        prog,
        keep_output=False,
        planner=planner,
        backend="native" if require_native else "auto",
        trials=trials,
        radius=radius,
        seed=seed,
        planning_budget_ms=planning_budget_ms,
    )
    force_slice = bool(slice_nids)
    must_slice = force_slice or (
        _depth < max_depth
        and _needs_slicing(
            plan,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            semiring_kind="int",
        )
    )

    def _run_leaf() -> int | Fraction:
        if mod is not None:
            if stats_acc is not None:
                res, st = run_forward(
                    plan,
                    ModPSemiring(mod),
                    max_frontier_states=max_frontier_states,
                    memory_budget_mb=memory_budget_mb,
                    max_cut_bits=max_cut_bits,
                    query="count",
                    return_stats=True,
                )
                stats_acc.merge_exec(st)
                return res.get((), 0)
            return run_forward(
                plan,
                ModPSemiring(mod),
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                query="count",
            ).get((), 0)
        if stats_acc is not None:
            ans, st = run_crt_count(
                plan,
                use_crt=use_crt,
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                return_stats=True,
            )
            stats_acc.merge_exec(st)
            return ans
        return run_crt_count(
            plan,
            use_crt=use_crt,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
        )

    if not must_slice:
        try:
            leaf_val = _run_leaf()
            if return_stats and _depth == 0:
                assert stats_acc is not None
                return leaf_val, stats_acc.freeze(
                    query="count", program_name=prog.name, execution_time_s=time.perf_counter() - t0
                )
            return leaf_val
        except FrontierTooWideError:
            if _depth >= max_depth:
                raise

    if stats_acc is not None:
        stats_acc.planning_time_s += plan.planning_time_s

    target_nid = select_slice_variable(prog, plan, explicit_nids=slice_nids)
    if target_nid is None:
        leaf_val = _run_leaf()
        if return_stats and _depth == 0:
            assert stats_acc is not None
            return leaf_val, stats_acc.freeze(
                query="count", program_name=prog.name, execution_time_s=time.perf_counter() - t0
            )
        return leaf_val

    rem_explicit = tuple(n for n in slice_nids if n != target_nid)
    branch_info = _choice_slice_branches(prog.nodes[target_nid])
    assert branch_info is not None
    branches, _ = branch_info

    active_branches: list[tuple[Any, TracedProgram]] = []
    for val, w_val in branches:
        sub_prog = condition_program(prog, target_nid, val)
        if _quick_is_unsat(sub_prog):
            if stats_acc is not None:
                stats_acc.num_slices += 1
            continue
        active_branches.append((w_val, sub_prog))

    total: int | Fraction = 0
    if active_branches:
        # Native Rayon parallel slicing fastpath when all leaf slices fit budget and are int-weighted
        dispatched_native_slices = False
        if (
            workers > 1
            and _depth == 0
            and len(active_branches) > 1
            and not rem_explicit
            and is_native_enabled()
            and (mod is not None or use_crt == "auto")
            and all(
                (type(w) is int and w >= 0) or (isinstance(w, Fraction) and w.denominator == 1 and w >= 0)
                for w, _ in active_branches
            )
        ):
            sub_plans: list[CompiledPlan] = []
            can_native_batch = True
            max_ub: int | None = 0
            for _, sp in active_branches:
                cp = compile_program(
                    sp,
                    keep_output=False,
                    planner=planner,
                    backend="frontier",
                    trials=trials,
                    radius=radius,
                    seed=seed,
                    planning_budget_ms=planning_budget_ms,
                )
                if _needs_slicing(
                    cp,
                    max_frontier_states=max_frontier_states,
                    memory_budget_mb=memory_budget_mb,
                    max_cut_bits=max_cut_bits,
                    semiring_kind="int",
                ):
                    can_native_batch = False
                    break
                cb = count_bound(cp)
                if cb is None:
                    max_ub = None
                elif max_ub is not None:
                    max_ub = max(max_ub, cb)
                sub_plans.append(cp)
            if can_native_batch:
                limit_leaf = min(
                    (cap for cp in sub_plans if (cap := resolve_frontier_limit(
                        cp, max_frontier_states=max_frontier_states, memory_budget_mb=memory_budget_mb
                    )) is not None),
                    default=None,
                )
                w_ints = [int(w.numerator if isinstance(w, Fraction) else w) for w, _ in active_branches]
                batch_res = run_native_sliced_scalar_batch(
                    sub_plans,
                    w_ints,
                    workers=workers,
                    upper_bound=max_ub,
                    mod_p=mod,
                    require_nonneg=False,
                    max_frontier_states=limit_leaf,
                    eval_fold_fn=eval_ntt_fold,
                )
                if batch_res is not None:
                    total, (pk, exp_n, mrg_n, eng, _np) = batch_res
                    dispatched_native_slices = True
                    if stats_acc is not None:
                        stats_acc.record_engine(eng)
                        stats_acc.selected_planner = sub_plans[0].selected_planner
                        bps = estimate_frontier_bytes_per_state(
                            max(cp.peak_live_vars for cp in sub_plans), native=True, value_bits=256
                        )
                        stats_acc.estimated_memory_mb = pk * bps / (1024 * 1024)
                        stats_acc.num_slices += len(sub_plans)
                        stats_acc.peak_frontier_states = max(stats_acc.peak_frontier_states, pk)
                        stats_acc.total_expanded_states += exp_n
                        stats_acc.total_merged_states += mrg_n
                        for cp in sub_plans:
                            stats_acc.planning_time_s += cp.planning_time_s
                            stats_acc.num_steps += len(cp.steps)

        if dispatched_native_slices:
            pass
        elif workers > 1 and _depth == 0 and len(active_branches) > 1:
            payloads = [
                (
                    sub_prog,
                    mod,
                    use_crt,
                    max_frontier_states,
                    memory_budget_mb,
                    max_cut_bits,
                    rem_explicit,
                    max_depth,
                    _depth + 1,
                    planner,
                    trials,
                    radius,
                    seed,
                    planning_budget_ms,
                    stats_acc is not None,
                    require_native,
                )
                for _, sub_prog in active_branches
            ]
            results = _map_slice_tasks(_slice_count_worker, payloads, workers, active_branches[0][1])
            for (w_val, _), (sub_val, sub_st) in zip(active_branches, results):
                if stats_acc is not None:
                    stats_acc.merge_slice(sub_st)
                if mod is not None:
                    if isinstance(w_val, Fraction):
                        if w_val.denominator != 1:
                            raise TypeError("count(mod=...) requires integer weights")
                        w_int = w_val.numerator
                    else:
                        w_int = w_val
                    total = (total + w_int * sub_val) % mod
                else:
                    total += w_val * sub_val
        else:
            for w_val, sub_prog in active_branches:
                sub_val = run_sliced_count(
                    sub_prog,
                    mod=mod,
                    use_crt=use_crt,
                    max_frontier_states=max_frontier_states,
                    memory_budget_mb=memory_budget_mb,
                    max_cut_bits=max_cut_bits,
                    slice_nids=rem_explicit,
                    max_depth=max_depth,
                    planner=planner,
                    trials=trials,
                    radius=radius,
                    seed=seed,
                    planning_budget_ms=planning_budget_ms,
                    workers=1,
                    require_native=require_native,
                    _depth=_depth + 1,
                    _stats_acc=stats_acc,
                )
                if mod is not None:
                    if isinstance(w_val, Fraction):
                        if w_val.denominator != 1:
                            raise TypeError("count(mod=...) requires integer weights")
                        w_int = w_val.numerator
                    else:
                        w_int = w_val
                    total = (total + w_int * sub_val) % mod
                else:
                    total += w_val * sub_val

    if isinstance(total, Fraction) and total.denominator == 1:
        total = total.numerator
    if return_stats and _depth == 0:
        assert stats_acc is not None
        return total, stats_acc.freeze(
            query="count", program_name=prog.name, execution_time_s=time.perf_counter() - t0
        )
    return total


def run_sliced_prob(
    prog: TracedProgram,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    slice_nids: Sequence[int] = (),
    max_depth: int = 8,
    planner: str = "auto",
    trials: int = 64,
    radius: int = 3,
    seed: int = 0,
    planning_budget_ms: float | None = None,
    workers: int = 1,
    require_native: bool = False,
    return_stats: bool = False,
    _depth: int = 0,
    _stats_acc: _SliceStats | None = None,
) -> Fraction | tuple[Fraction, ExecutionStats]:
    """Exact prob() with recursive ATG-perimeter-guided index slicing and residual recompilation."""
    if _depth == 0 and (type(workers) is not int or workers < 1):
        raise ValueError("workers must be a positive integer")
    t0 = time.perf_counter() if (return_stats and _depth == 0) else 0.0
    stats_acc = _stats_acc if _stats_acc is not None else (_SliceStats() if return_stats else None)

    if _depth > 0 and _quick_is_unsat(prog):
        if stats_acc is not None:
            stats_acc.num_slices += 1
        return (Fraction(0), stats_acc.freeze(query="prob", program_name=prog.name, execution_time_s=0.0)) if return_stats else Fraction(0)

    plan = compile_program(
        prog,
        keep_output=False,
        planner=planner,
        backend="native" if require_native else "auto",
        trials=trials,
        radius=radius,
        seed=seed,
        planning_budget_ms=planning_budget_ms,
    )
    force_slice = bool(slice_nids)
    must_slice = force_slice or (
        _depth < max_depth
        and _needs_slicing(
            plan,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            semiring_kind="fraction",
        )
    )

    def _run_leaf() -> Fraction:
        scaled = _prepare_scaled_int_masses(plan)
        if scaled is not None:
            if stats_acc is not None:
                res_map, st = run_forward(
                    plan,
                    _NonNegIntSemiring(),
                    max_frontier_states=max_frontier_states,
                    memory_budget_mb=memory_budget_mb,
                    max_cut_bits=max_cut_bits,
                    query="prob",
                    _scaled_int=scaled,
                    return_stats=True,
                )
                stats_acc.merge_exec(st)
                raw_int = res_map.get((), 0)
            else:
                raw_int = run_forward(
                    plan,
                    _NonNegIntSemiring(),
                    max_frontier_states=max_frontier_states,
                    memory_budget_mb=memory_budget_mb,
                    max_cut_bits=max_cut_bits,
                    query="prob",
                    _scaled_int=scaled,
                ).get((), 0)
            denom_int = math.prod(plan.eliminated_uniform_domain_sizes) * scaled.extra_denom_scale
            for step in plan.steps:
                if step.kind == "CHOOSE":
                    dom, _ = step.node.data
                    sw = scaled.choice_weights.get(step.nid)
                    denom_int *= len(dom) if sw is None else sum(sw)
                elif step.kind == "NTT_FOLD":
                    denom_int *= step.node.data.prior_product
                elif step.kind == "OP" and step.node.op == "PRIOR":
                    denom_int *= sum(scaled.prior_tables[step.nid])
            p = Fraction(raw_int, denom_int) if denom_int != 0 else Fraction(0)
            return p / plan.preprocess_prior_ratio if plan.preprocess_prior_ratio != 1 else p
        semiring = ProbabilitySemiring()
        if stats_acc is not None:
            res_map, st = run_forward(
                plan,
                semiring,
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                query="prob",
                return_stats=True,
            )
            stats_acc.merge_exec(st)
            raw = res_map.get((), Fraction(0))
        else:
            raw = run_forward(
                plan,
                semiring,
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                query="prob",
            ).get((), Fraction(0))
        denom = Fraction(math.prod(plan.eliminated_uniform_domain_sizes))
        for step in plan.steps:
            if step.kind == "CHOOSE":
                dom, wts = step.node.data
                if wts is None:
                    denom *= len(dom)
                    continue
            elif step.kind == "NTT_FOLD":
                denom *= step.node.data.prior_product
                continue
            elif step.kind == "OP" and step.node.op == "PRIOR":
                wts = step.node.data
            else:
                continue
            denom *= sum((semiring.coerce(w) for w in wts), Fraction(0))
        p = raw / denom if denom != 0 else Fraction(0)
        return p / plan.preprocess_prior_ratio if plan.preprocess_prior_ratio != 1 else p

    if not must_slice:
        try:
            leaf_p = _run_leaf()
            if return_stats and _depth == 0:
                assert stats_acc is not None
                return leaf_p, stats_acc.freeze(
                    query="prob", program_name=prog.name, execution_time_s=time.perf_counter() - t0
                )
            return leaf_p
        except FrontierTooWideError:
            if _depth >= max_depth:
                raise

    if stats_acc is not None:
        stats_acc.planning_time_s += plan.planning_time_s

    target_nid = select_slice_variable(prog, plan, explicit_nids=slice_nids)
    if target_nid is None:
        leaf_p = _run_leaf()
        if return_stats and _depth == 0:
            assert stats_acc is not None
            return leaf_p, stats_acc.freeze(
                query="prob", program_name=prog.name, execution_time_s=time.perf_counter() - t0
            )
        return leaf_p

    rem_explicit = tuple(n for n in slice_nids if n != target_nid)
    branch_info = _choice_slice_branches(prog.nodes[target_nid])
    assert branch_info is not None
    branches, prior_total = branch_info
    if prior_total == 0:
        if return_stats and _depth == 0:
            assert stats_acc is not None
            return Fraction(0), stats_acc.freeze(
                query="prob", program_name=prog.name, execution_time_s=time.perf_counter() - t0
            )
        return Fraction(0)

    active_branches: list[tuple[Any, TracedProgram]] = []
    for val, w_val in branches:
        sub_prog = condition_program(prog, target_nid, val)
        if _quick_is_unsat(sub_prog):
            if stats_acc is not None:
                stats_acc.num_slices += 1
            continue
        active_branches.append((w_val, sub_prog))

    acc = Fraction(0)
    if active_branches:
        if workers > 1 and _depth == 0 and len(active_branches) > 1:
            payloads = [
                (
                    sub_prog,
                    max_frontier_states,
                    memory_budget_mb,
                    max_cut_bits,
                    rem_explicit,
                    max_depth,
                    _depth + 1,
                    planner,
                    trials,
                    radius,
                    seed,
                    planning_budget_ms,
                    stats_acc is not None,
                    require_native,
                )
                for _, sub_prog in active_branches
            ]
            results = _map_slice_tasks(_slice_prob_worker, payloads, workers, active_branches[0][1])
            for (w_val, _), (sub_p, sub_st) in zip(active_branches, results):
                if stats_acc is not None:
                    stats_acc.merge_slice(sub_st)
                acc += (Fraction(w_val) / Fraction(prior_total)) * sub_p
        else:
            for w_val, sub_prog in active_branches:
                sub_p = run_sliced_prob(
                    sub_prog,
                    max_frontier_states=max_frontier_states,
                    memory_budget_mb=memory_budget_mb,
                    max_cut_bits=max_cut_bits,
                    slice_nids=rem_explicit,
                    max_depth=max_depth,
                    planner=planner,
                    trials=trials,
                    radius=radius,
                    seed=seed,
                    planning_budget_ms=planning_budget_ms,
                    workers=1,
                    require_native=require_native,
                    _depth=_depth + 1,
                    _stats_acc=stats_acc,
                )
                acc += (Fraction(w_val) / Fraction(prior_total)) * sub_p

    if return_stats and _depth == 0:
        assert stats_acc is not None
        return acc, stats_acc.freeze(
            query="prob", program_name=prog.name, execution_time_s=time.perf_counter() - t0
        )
    return acc


def _run_sliced_unnormalized_dist(
    prog: TracedProgram,
    *,
    max_frontier_states: int | None,
    memory_budget_mb: float | None,
    max_cut_bits: float | None,
    slice_nids: Sequence[int],
    max_depth: int,
    planner: str = "auto",
    trials: int = 64,
    radius: int = 3,
    seed: int = 0,
    planning_budget_ms: float | None = None,
    workers: int = 1,
    require_native: bool = False,
    _depth: int = 0,
    _stats_acc: _SliceStats | None = None,
) -> dict[Any, Fraction]:
    if _depth > 0 and _quick_is_unsat(prog):
        if _stats_acc is not None:
            _stats_acc.num_slices += 1
        return {}

    plan = compile_program(
        prog,
        keep_output=True,
        planner=planner,
        backend="native" if require_native else "auto",
        trials=trials,
        radius=radius,
        seed=seed,
        planning_budget_ms=planning_budget_ms,
    )
    force_slice = bool(slice_nids)
    must_slice = force_slice or (
        _depth < max_depth
        and (require_native or plan.ntt_fastpath is None)
        and _needs_slicing(
            plan,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            semiring_kind="fraction",
        )
    )

    def _run_leaf() -> dict[Any, Fraction]:
        if not require_native and plan.ntt_fastpath is not None:
            tracker = _StatsTracker() if _stats_acc is not None else None
            raw_counts = run_ntt_fastpath_dist(plan, _stats=tracker)
            if _stats_acc is not None and tracker is not None:
                _stats_acc.merge_exec(
                    tracker.freeze(
                        query="dist",
                        program_name=plan.program_name,
                        backend="ntt_fastpath",
                        planning_time_s=plan.planning_time_s,
                        execution_time_s=0.0,
                        num_steps=len(plan.ntt_fastpath[2]),
                        plan=plan,
                    )
                )
            return {k: Fraction(v) for k, v in raw_counts.items() if v != 0}
        const_vals = {n.nid: n.data for n in plan.nodes if n.op == "CONST"}
        scaled = _prepare_scaled_int_masses(plan) if is_native_enabled() else None
        result = run_forward(
            plan,
            _NonNegIntSemiring() if scaled is not None else ProbabilitySemiring(),
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            query="dist",
            _scaled_int=scaled,
            return_stats=_stats_acc is not None,
        )
        if _stats_acc is not None:
            raw, st = result
            _stats_acc.merge_exec(st)
        else:
            raw = result
        # Each residual program may have a different rational scale. Undo it
        # before combining masses from different slices, then normalize once.
        scale = scaled.prior_scale * scaled.extra_denom_scale if scaled is not None else 1
        out: dict[Any, Fraction] = {}
        out_is_const = plan.output_nid in const_vals
        const_out = const_vals[plan.output_nid] if out_is_const else None
        for k, w in raw.items():
            if w == 0:
                continue
            val = const_out if out_is_const else k[0]
            out[val] = out.get(val, Fraction(0)) + Fraction(w, scale)
        return out

    if not must_slice:
        try:
            return _run_leaf()
        except FrontierTooWideError:
            if _depth >= max_depth:
                raise

    if _stats_acc is not None:
        _stats_acc.planning_time_s += plan.planning_time_s

    target_nid = select_slice_variable(prog, plan, explicit_nids=slice_nids)
    if target_nid is None:
        return _run_leaf()

    rem_explicit = tuple(n for n in slice_nids if n != target_nid)
    branch_info = _choice_slice_branches(prog.nodes[target_nid])
    assert branch_info is not None
    branches, _ = branch_info

    active_branches: list[tuple[Any, TracedProgram]] = []
    for val, w_val in branches:
        sub_prog = condition_program(prog, target_nid, val)
        if _quick_is_unsat(sub_prog):
            if _stats_acc is not None:
                _stats_acc.num_slices += 1
            continue
        active_branches.append((w_val, sub_prog))

    combined: dict[Any, Fraction] = {}
    if active_branches:
        if workers > 1 and _depth == 0 and len(active_branches) > 1:
            payloads = [
                (
                    sub_prog,
                    max_frontier_states,
                    memory_budget_mb,
                    max_cut_bits,
                    rem_explicit,
                    max_depth,
                    _depth + 1,
                    planner,
                    trials,
                    radius,
                    seed,
                    planning_budget_ms,
                    _stats_acc is not None,
                    require_native,
                )
                for _, sub_prog in active_branches
            ]
            results = _map_slice_tasks(_slice_dist_worker, payloads, workers, active_branches[0][1])
            for (w_val, _), (sub_masses, sub_st) in zip(active_branches, results):
                if _stats_acc is not None:
                    _stats_acc.merge_slice(sub_st)
                wf = Fraction(w_val)
                for out_val, m in sub_masses.items():
                    combined[out_val] = combined.get(out_val, Fraction(0)) + wf * m
        else:
            for w_val, sub_prog in active_branches:
                sub_masses = _run_sliced_unnormalized_dist(
                    sub_prog,
                    max_frontier_states=max_frontier_states,
                    memory_budget_mb=memory_budget_mb,
                    max_cut_bits=max_cut_bits,
                    slice_nids=rem_explicit,
                    max_depth=max_depth,
                    planner=planner,
                    trials=trials,
                    radius=radius,
                    seed=seed,
                    planning_budget_ms=planning_budget_ms,
                    workers=1,
                    require_native=require_native,
                    _depth=_depth + 1,
                    _stats_acc=_stats_acc,
                )
                wf = Fraction(w_val)
                for out_val, m in sub_masses.items():
                    combined[out_val] = combined.get(out_val, Fraction(0)) + wf * m
    return combined


def run_sliced_dist(
    prog: TracedProgram,
    *,
    exact: bool = False,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    slice_nids: Sequence[int] = (),
    max_depth: int = 8,
    planner: str = "auto",
    trials: int = 64,
    radius: int = 3,
    seed: int = 0,
    planning_budget_ms: float | None = None,
    workers: int = 1,
    require_native: bool = False,
    return_stats: bool = False,
) -> dict[Any, Fraction | float] | tuple[dict[Any, Fraction | float], ExecutionStats]:
    """Exact dist() with recursive ATG-perimeter-guided index slicing and residual recompilation."""
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    t0 = time.perf_counter() if return_stats else 0.0
    stats_acc = _SliceStats() if return_stats else None
    masses = _run_sliced_unnormalized_dist(
        prog,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        slice_nids=slice_nids,
        max_depth=max_depth,
        planner=planner,
        trials=trials,
        radius=radius,
        seed=seed,
        planning_budget_ms=planning_budget_ms,
        workers=workers,
        require_native=require_native,
        _depth=0,
        _stats_acc=stats_acc,
    )
    total = sum(masses.values(), Fraction(0))
    if total == 0:
        out: dict[Any, Fraction | float] = {}
    elif exact:
        out = {k: v / total for k, v in masses.items() if v != 0}
    else:
        out = {k: float(v / total) for k, v in masses.items() if v != 0}
    if return_stats:
        assert stats_acc is not None
        return out, stats_acc.freeze(
            query="dist", program_name=prog.name, execution_time_s=time.perf_counter() - t0
        )
    return out


def run_sliced_gf(
    prog: TracedProgram,
    *,
    exact_rational: bool = False,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    slice_nids: Sequence[int] = (),
    max_depth: int = 8,
    planner: str = "auto",
    trials: int = 64,
    radius: int = 3,
    seed: int = 0,
    planning_budget_ms: float | None = None,
    workers: int = 1,
    return_stats: bool = False,
    _depth: int = 0,
    _stats_acc: _SliceStats | None = None,
) -> Poly | tuple[Poly, ExecutionStats]:
    """Exact gf() with recursive ATG-perimeter-guided index slicing and residual recompilation."""
    if _depth == 0 and (type(workers) is not int or workers < 1):
        raise ValueError("workers must be a positive integer")
    t0 = time.perf_counter() if (return_stats and _depth == 0) else 0.0
    stats_acc = _stats_acc if _stats_acc is not None else (_SliceStats() if return_stats else None)

    if _depth > 0 and _quick_is_unsat(prog):
        if stats_acc is not None:
            stats_acc.num_slices += 1
        return (Poly({}), stats_acc.freeze(query="gf", program_name=prog.name, execution_time_s=0.0)) if return_stats else Poly({})

    plan = compile_program(
        prog,
        keep_output=False,
        planner=planner,
        trials=trials,
        radius=radius,
        seed=seed,
        planning_budget_ms=planning_budget_ms,
    )
    force_slice = bool(slice_nids)
    must_slice = force_slice or (
        _depth < max_depth
        and _needs_slicing(
            plan,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            semiring_kind="poly",
        )
    )

    from twofoil.semirings import PolySemiring

    semiring = PolySemiring(exact_rational=exact_rational)

    def _run_leaf() -> Poly:
        if stats_acc is not None:
            res, st = run_forward(
                plan,
                semiring,
                max_frontier_states=max_frontier_states,
                memory_budget_mb=memory_budget_mb,
                max_cut_bits=max_cut_bits,
                query="gf",
                return_stats=True,
            )
            stats_acc.merge_exec(st)
            return res.get((), Poly({}))
        return run_forward(
            plan,
            semiring,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            query="gf",
        ).get((), Poly({}))

    if not must_slice:
        try:
            leaf_poly = _run_leaf()
            if return_stats and _depth == 0:
                assert stats_acc is not None
                return leaf_poly, stats_acc.freeze(
                    query="gf", program_name=prog.name, execution_time_s=time.perf_counter() - t0
                )
            return leaf_poly
        except FrontierTooWideError:
            if _depth >= max_depth:
                raise

    if stats_acc is not None:
        stats_acc.planning_time_s += plan.planning_time_s

    target_nid = select_slice_variable(prog, plan, explicit_nids=slice_nids, allow_poly=True)
    if target_nid is None:
        leaf_poly = _run_leaf()
        if return_stats and _depth == 0:
            assert stats_acc is not None
            return leaf_poly, stats_acc.freeze(
                query="gf", program_name=prog.name, execution_time_s=time.perf_counter() - t0
            )
        return leaf_poly

    rem_explicit = tuple(n for n in slice_nids if n != target_nid)
    branch_info = _choice_slice_branches(prog.nodes[target_nid], allow_poly=True)
    assert branch_info is not None
    branches, _ = branch_info

    active_branches: list[tuple[Any, TracedProgram]] = []
    for val, w_val in branches:
        sub_prog = condition_program(prog, target_nid, val)
        if _quick_is_unsat(sub_prog):
            if stats_acc is not None:
                stats_acc.num_slices += 1
            continue
        active_branches.append((w_val, sub_prog))

    total = Poly({})
    if active_branches:
        if workers > 1 and _depth == 0 and len(active_branches) > 1:
            payloads = [
                (
                    sub_prog,
                    exact_rational,
                    max_frontier_states,
                    memory_budget_mb,
                    max_cut_bits,
                    rem_explicit,
                    max_depth,
                    _depth + 1,
                    planner,
                    trials,
                    radius,
                    seed,
                    planning_budget_ms,
                    stats_acc is not None,
                )
                for _, sub_prog in active_branches
            ]
            results = _map_slice_tasks(_slice_gf_worker, payloads, workers, active_branches[0][1])
            for (w_val, _), (sub_poly, sub_st) in zip(active_branches, results):
                if stats_acc is not None:
                    stats_acc.merge_slice(sub_st)
                total = total + semiring.coerce(w_val) * sub_poly
        else:
            for w_val, sub_prog in active_branches:
                sub_poly = run_sliced_gf(
                    sub_prog,
                    exact_rational=exact_rational,
                    max_frontier_states=max_frontier_states,
                    memory_budget_mb=memory_budget_mb,
                    max_cut_bits=max_cut_bits,
                    slice_nids=rem_explicit,
                    max_depth=max_depth,
                    planner=planner,
                    trials=trials,
                    radius=radius,
                    seed=seed,
                    planning_budget_ms=planning_budget_ms,
                    workers=1,
                    _depth=_depth + 1,
                    _stats_acc=stats_acc,
                )
                total = total + semiring.coerce(w_val) * sub_poly

    if return_stats and _depth == 0:
        assert stats_acc is not None
        return total, stats_acc.freeze(
            query="gf", program_name=prog.name, execution_time_s=time.perf_counter() - t0
        )
    return total


# ---------------------------------------------------------------------------
# Opt-in approximate / quantized / SVD-truncated solver gated by ATG Theorem 2.1
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CutCompressionEvent:
    """Record of one frontier cut gated by ATG Theorem 2.1 (`rank_lower_bound`)."""

    step_index: int
    frontier_states: int
    matrix_shape: tuple[int, int]
    cut_rank: int
    theorem_2_1_min_rank: float
    retained_rank: int
    relative_frobenius_error: float
    action: str  # "skipped_incompressible", "svd_truncated", "pruned_budget"


@dataclass(frozen=True)
class ApproxResult:
    """Result and ATG Theorem 2.1 diagnostics from opt-in approximate contraction."""

    value: float | dict[Any, float]
    eps: float
    frac_bits: int
    mod_bits: int
    peak_frontier_states: int
    svd_attempted: int
    svd_applied: int
    svd_skipped_by_theorem_2_1: int
    max_relative_frobenius_error: float
    modular_wrap_detected: bool
    precision_budget: PrecisionBudget | None
    events: tuple[CutCompressionEvent, ...]


def _jacobi_symmetric_eig(
    mat: list[list[float]],
    *,
    max_sweeps: int = 30,
    tol: float = 1e-12,
) -> tuple[list[float], list[list[float]]]:
    """Pure-Python cyclic Jacobi eigendecomposition for symmetric r x r matrices.

    Returns `(eigenvalues, eigenvectors_as_columns)` sorted in descending eigenvalue order.
    """
    n = len(mat)
    if n == 0:
        return [], []
    if n == 1:
        return [mat[0][0]], [[1.0]]

    a = [list(row) for row in mat]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(n - 1):
            row_p = a[p]
            for q in range(p + 1, n):
                val = abs(row_p[q])
                if val > max_off:
                    max_off = val
        if max_off <= tol:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) <= tol:
                    continue
                app = a[p][p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                if tau >= 0.0:
                    t = 1.0 / (tau + math.hypot(1.0, tau))
                else:
                    t = -1.0 / (-tau + math.hypot(1.0, tau))
                c = 1.0 / math.hypot(1.0, t)
                s = t * c
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0
                for r in range(n):
                    if r != p and r != q:
                        arp = a[r][p]
                        arq = a[r][q]
                        nrp = c * arp - s * arq
                        nrq = s * arp + c * arq
                        a[r][p] = nrp
                        a[p][r] = nrp
                        a[r][q] = nrq
                        a[q][r] = nrq
                for r in range(n):
                    vrp = v[r][p]
                    vrq = v[r][q]
                    v[r][p] = c * vrp - s * vrq
                    v[r][q] = s * vrp + c * vrq

    eigs = [a[i][i] for i in range(n)]
    order = sorted(range(n), key=lambda i: eigs[i], reverse=True)
    sorted_eigs = [eigs[i] for i in order]
    # Return eigenvectors as columns: cols[k] is the k-th eigenvector of length n.
    eig_cols = [[v[r][i] for r in range(n)] for i in order]
    return sorted_eigs, eig_cols


def _svd_truncate_matrix(
    mat: list[list[float]],
    eps: float,
    *,
    max_rank: int | None = None,
) -> tuple[list[list[float]], int, int, float]:
    """Compute Eckart-Young optimal low-rank approximation of `mat` within Frobenius error `eps`.

    Returns `(approx_mat, numerical_rank, retained_rank, rel_frob_err)`.
    """
    m = len(mat)
    n = len(mat[0]) if m else 0
    if m == 0 or n == 0:
        return mat, 0, 0, 0.0

    frob_sq = sum(x * x for row in mat for x in row)
    if frob_sq <= 0.0:
        return mat, 0, 0, 0.0

    transpose = m > n
    if transpose:
        # Work on M^T M (n x n)
        r = n
        gram = [[0.0] * r for _ in range(r)]
        for row in mat:
            for i in range(r):
                ri = row[i]
                if ri != 0.0:
                    gi = gram[i]
                    for j in range(i, r):
                        gi[j] += ri * row[j]
        for i in range(r):
            for j in range(i + 1, r):
                gram[j][i] = gram[i][j]
    else:
        # Work on M M^T (m x m)
        r = m
        gram = [[0.0] * r for _ in range(r)]
        for i in range(r):
            ri = mat[i]
            for j in range(i, r):
                rj = mat[j]
                s = sum(a * b for a, b in zip(ri, rj))
                gram[i][j] = s
                gram[j][i] = s

    eigs, cols = _jacobi_symmetric_eig(gram)
    eigs = [max(0.0, e) for e in eigs]
    tol_eig = frob_sq * 1e-24
    num_rank = sum(1 for e in eigs if e > tol_eig)
    if num_rank == 0:
        return mat, 0, 0, 0.0

    # Pick smallest k >= 1 such that tail Frobenius energy <= eps^2 * frob_sq
    eps_sq_budget = eps * eps * frob_sq
    tail_sq = 0.0
    k = num_rank
    while k > 1:
        cand_tail = tail_sq + eigs[k - 1]
        if cand_tail <= eps_sq_budget + 1e-18:
            tail_sq = cand_tail
            k -= 1
        else:
            break
    if max_rank is not None and k > max_rank:
        for idx in range(max_rank, k):
            tail_sq += eigs[idx]
        k = max_rank

    rel_err = math.sqrt(max(0.0, tail_sq) / frob_sq)
    if k >= num_rank:
        return mat, num_rank, num_rank, 0.0

    if not transpose:
        # M_hat = U_k (U_k^T M)
        u_cols = cols[:k]
        proj = [
            [sum(u[i] * mat[i][j] for i in range(m)) for j in range(n)]
            for u in u_cols
        ]
        approx = [
            [sum(u_cols[t][i] * proj[t][j] for t in range(k)) for j in range(n)]
            for i in range(m)
        ]
    else:
        # M_hat = (M V_k) V_k^T
        v_cols = cols[:k]
        proj = [
            [sum(mat[i][j] * v[j] for j in range(n)) for v in v_cols]
            for i in range(m)
        ]
        approx = [
            [sum(proj[i][t] * v_cols[t][j] for t in range(k)) for j in range(n)]
            for i in range(m)
        ]
    return approx, num_rank, k, rel_err


def _quantize_val(x: float, frac_bits: int) -> float:
    if frac_bits <= 0:
        return x
    scale = float(1 << frac_bits)
    return round(x * scale) / scale


def run_approx_forward(
    plan: CompiledPlan,
    *,
    eps: float = 0.05,
    frac_bits: int = 0,
    mod_bits: int | None = None,
    max_rank: int | None = None,
    svd_threshold: int = 16,
    min_compression_ratio: float = 0.85,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    min_retention: float = 0.85,
    query: str = "approx",
) -> tuple[dict[State, float], ApproxResult]:
    """Opt-in approximate / quantized frontier contraction gated by ATG Theorem 2.1.

    At every wide frontier cut (`len(frontier) >= svd_threshold` with >= 2 live vars):
    1. Reshapes the frontier across a balanced variable bipartition into an m x n matrix.
    2. Calls `assess_cut_compression(min(m, n), eps, frac_bits=..., mod_bits=..., max_rank=...)`
       (which invokes ATG Theorem 2.1 `rank_lower_bound`) BEFORE running SVD.
    3. Skips SVD entirely when Theorem 2.1 proves incompressibility; otherwise runs
       Eckart-Young optimal pure-Python SVD truncation to tolerance `eps`.
    4. Optionally quantizes entries to `2^(-frac_bits) * Z` and monitors `2^(mod_bits)`
       modular wraparound limits.
    """
    if plan.has_decisions:
        raise TypeError("Approximate contraction does not support decide().")
    if not (0.0 <= eps < 1.0):
        raise ValueError(f"eps must satisfy 0 <= eps < 1, got {eps}")
    if type(frac_bits) is not int or frac_bits < 0:
        raise ValueError("frac_bits must be a nonnegative integer")
    if svd_threshold < 2:
        raise ValueError("svd_threshold must be >= 2")

    p_budget: PrecisionBudget | None = None
    if mod_bits is None:
        est_rank = max(2.0, 2.0 ** min(plan.peak_cut_bits * 0.5, 30.0))
        eff_ret = min(min_retention, max(0.05, 1.0 - eps * eps - 1e-4))
        if eps == 0.0 and frac_bits == 0:
            eff_mod_bits = 64
        else:
            p_budget = budget_precision(est_rank, eps, frac_bits=frac_bits, min_retention=eff_ret)
            eff_mod_bits = max(16, p_budget.mod_bits)
    else:
        if type(mod_bits) is not int or mod_bits < 1:
            raise ValueError("mod_bits must be a positive integer or None")
        eff_mod_bits = mod_bits

    mod_limit = float(1 << min(eff_mod_bits, 1020))
    sem = FloatSemiring()
    constants: dict[int, Any] = {n.nid: n.data for n in plan.nodes if n.op == "CONST"}
    ntt_fold_cache: dict[int, list[tuple[int, int]]] = {}
    frontier: dict[State, float] = {(): 1.0}

    peak_states = 1
    svd_attempted = 0
    svd_applied = 0
    svd_skipped = 0
    max_rel_err = 0.0
    wrap_detected = False
    events: list[CutCompressionEvent] = []

    for step_idx, step in enumerate(plan.steps):
        if step.kind == "CONST":
            continue
        nxt: dict[State, float] = {}
        kind = step.kind
        keep = step.keep_indices
        in_idx = step.in_index

        if kind == "CHOOSE":
            dom, wts = step.node.data
            if wts is None:
                choices = [(v, 1.0) for v in dom]
            else:
                choices = [(v, sem.coerce(w)) for v, w in zip(dom, wts) if sem.coerce(w) != 0.0]
            for st, mass in frontier.items():
                for val, w in choices:
                    ext = st + (val,)
                    nk = tuple(ext[i] for i in keep)
                    nxt[nk] = nxt.get(nk, 0.0) + mass * w
        elif kind == "NTT_FOLD":
            fold_items = ntt_fold_cache.get(step.nid)
            if fold_items is None:
                fold_items = eval_ntt_fold(step.node.data)
                ntt_fold_cache[step.nid] = fold_items
            for st, mass in frontier.items():
                for val, w in fold_items:
                    ext = st + (val,)
                    nk = tuple(ext[i] for i in keep)
                    nxt[nk] = nxt.get(nk, 0.0) + mass * float(w)
        elif kind == "OP":
            node = step.node
            args = node.args
            for st, mass in frontier.items():
                arg_vals = [constants[a] if a in constants else st[in_idx[a]] for a in args]
                val = _eval_op(node, arg_vals)
                ext = st + (val,)
                nk = tuple(ext[i] for i in keep)
                nxt[nk] = nxt.get(nk, 0.0) + mass
        elif kind == "REQUIRE":
            if step.nid in constants:
                if not constants[step.nid]:
                    nxt = {}
                else:
                    for st, mass in frontier.items():
                        nk = tuple(st[i] for i in keep)
                        nxt[nk] = nxt.get(nk, 0.0) + mass
            else:
                pos = in_idx[step.nid]
                for st, mass in frontier.items():
                    if st[pos]:
                        nk = tuple(st[i] for i in keep)
                        nxt[nk] = nxt.get(nk, 0.0) + mass
        elif kind == "WEIGHT":
            if step.nid in constants:
                w = sem.coerce(constants[step.nid])
                if w != 0.0:
                    for st, mass in frontier.items():
                        nk = tuple(st[i] for i in keep)
                        nxt[nk] = nxt.get(nk, 0.0) + mass * w
            else:
                pos = in_idx[step.nid]
                for st, mass in frontier.items():
                    w = sem.coerce(st[pos])
                    if w != 0.0:
                        nk = tuple(st[i] for i in keep)
                        nxt[nk] = nxt.get(nk, 0.0) + mass * w

        # Apply optional fixed-point quantization and modular wraparound monitoring
        if frac_bits > 0:
            quantized: dict[State, float] = {}
            for k, v in nxt.items():
                qv = _quantize_val(v, frac_bits)
                if qv != 0.0:
                    if abs(qv) >= mod_limit:
                        wrap_detected = True
                    quantized[k] = qv
            nxt = quantized
        else:
            nxt = {k: v for k, v in nxt.items() if v != 0.0}
            for v in nxt.values():
                if abs(v) >= mod_limit:
                    wrap_detected = True
                    break

        if len(nxt) > peak_states:
            peak_states = len(nxt)

        # ATG Theorem 2.1 pre-SVD compressibility gate at wide cuts
        n_live = len(step.live_out)
        if len(nxt) >= svd_threshold and n_live >= 2:
            split = n_live // 2
            left_keys = list(dict.fromkeys(k[:split] for k in nxt))
            right_keys = list(dict.fromkeys(k[split:] for k in nxt))
            m_dim, n_dim = len(left_keys), len(right_keys)
            if m_dim >= 2 and n_dim >= 2 and min(m_dim, n_dim) <= 64:
                cut_rk = min(m_dim, n_dim)
                assessment = assess_cut_compression(
                    cut_rk,
                    eps,
                    frac_bits=frac_bits,
                    mod_bits=eff_mod_bits,
                    max_rank=max_rank,
                    min_compression_ratio=min_compression_ratio,
                )
                if not assessment.compressible:
                    svd_skipped += 1
                    events.append(
                        CutCompressionEvent(
                            step_index=step_idx,
                            frontier_states=len(nxt),
                            matrix_shape=(m_dim, n_dim),
                            cut_rank=cut_rk,
                            theorem_2_1_min_rank=assessment.min_rank,
                            retained_rank=cut_rk,
                            relative_frobenius_error=0.0,
                            action="skipped_incompressible",
                        )
                    )
                else:
                    svd_attempted += 1
                    l_idx = {lk: i for i, lk in enumerate(left_keys)}
                    r_idx = {rk: j for j, rk in enumerate(right_keys)}
                    mat = [[0.0] * n_dim for _ in range(m_dim)]
                    for k, val in nxt.items():
                        mat[l_idx[k[:split]]][r_idx[k[split:]]] = val
                    approx_mat, num_rk, ret_rk, rel_err = _svd_truncate_matrix(
                        mat, eps, max_rank=max_rank
                    )
                    if ret_rk < num_rk:
                        svd_applied += 1
                        if rel_err > max_rel_err:
                            max_rel_err = rel_err
                        frob = math.sqrt(sum(v * v for v in nxt.values()))
                        drop_tol = frob * 1e-12
                        rebuilt: dict[State, float] = {}
                        for i, lk in enumerate(left_keys):
                            row_i = approx_mat[i]
                            for j, rk in enumerate(right_keys):
                                val = row_i[j]
                                if frac_bits > 0:
                                    val = _quantize_val(val, frac_bits)
                                if abs(val) > drop_tol:
                                    rebuilt[lk + rk] = val
                        nxt = rebuilt
                    events.append(
                        CutCompressionEvent(
                            step_index=step_idx,
                            frontier_states=len(nxt),
                            matrix_shape=(m_dim, n_dim),
                            cut_rank=num_rk,
                            theorem_2_1_min_rank=assessment.min_rank,
                            retained_rank=ret_rk,
                            relative_frobenius_error=rel_err,
                            action="svd_truncated",
                        )
                    )

        # Optional hard state cap fallback (energy-preserving top-k magnitude pruning)
        if max_frontier_states is not None and len(nxt) > max_frontier_states:
            frob_sq = sum(v * v for v in nxt.values())
            ranked = sorted(nxt.items(), key=lambda kv: abs(kv[1]), reverse=True)
            kept = ranked[:max_frontier_states]
            dropped_sq = sum(v * v for _, v in ranked[max_frontier_states:])
            rel_err = math.sqrt(dropped_sq / frob_sq) if frob_sq > 0.0 else 0.0
            if rel_err > max_rel_err:
                max_rel_err = rel_err
            nxt = dict(kept)
            events.append(
                CutCompressionEvent(
                    step_index=step_idx,
                    frontier_states=len(nxt),
                    matrix_shape=(len(ranked), 1),
                    cut_rank=len(ranked),
                    theorem_2_1_min_rank=float(max_frontier_states),
                    retained_rank=len(nxt),
                    relative_frobenius_error=rel_err,
                    action="pruned_budget",
                )
            )

        frontier = nxt
        if not frontier:
            break

    report = ApproxResult(
        value=0.0,
        eps=float(eps),
        frac_bits=frac_bits,
        mod_bits=eff_mod_bits,
        peak_frontier_states=peak_states,
        svd_attempted=svd_attempted,
        svd_applied=svd_applied,
        svd_skipped_by_theorem_2_1=svd_skipped,
        max_relative_frobenius_error=max_rel_err,
        modular_wrap_detected=wrap_detected,
        precision_budget=p_budget,
        events=tuple(events),
    )
    return frontier, report
