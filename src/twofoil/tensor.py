"""Dense multidimensional tensor-network contraction backend (`backend="dense"`).

For dense low-arity factor networks (e.g., Ising/Potts grids, MRFs, Bayesian networks,
weighted CSPs), materializes factors as flat contiguous multidimensional arrays and
contracts them along an optimized pairwise contraction tree using:
  - Rust `faer` multi-threaded AVX2+FMA `f64` GEMM (for floating-point queries)
  - Rust exact `u128` / Rayon-parallel 62-bit multi-prime CRT GEMM + Garner
    reconstruction (for 100% exact `count()`, `prob(exact=True)`, `dist(exact=True)`)
  - Optional PyTorch GPU/CPU `einsum` (`device="torch"` if `torch` is installed)
  - Zero-dependency pure-Python dense contraction fallback when Rust is unavailable.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from typing import Any

from twofoil.engine import (
    DEFAULT_MAX_FRONTIER_STATES,
    ExecutionStats,
    FrontierTooWideError,
    _eval_op,
    _StatsTracker,
)
from twofoil.ir import TracedProgram, trace
from twofoil.native import get_native_module
from twofoil.semirings import ExactIntSemiring, FractionSemiring, ModPSemiring, ProbabilitySemiring, Semiring
from twofoil.treecompiler import TreeFactorSpec, TreePlan, compile_tree_program
from twofoil.treeengine import _eval_nodes_env, _eval_spec_on_env, _resolve_tree_limit


@dataclass(frozen=True)
class DenseTensorPlan:
    """Compiled dense multidimensional tensor-network contraction plan."""

    program_name: str
    tree_plan: TreePlan
    # Choice node IDs mapped to dense axis indices 0..num_vars-1
    var_nids: tuple[int, ...]
    nid_to_axis: dict[int, int]
    # Static upper bound on per-axis domain size (before unary tightening)
    est_dims: tuple[int, ...]
    # Unmaterialized specs: each entry is (axis_tuple, spec_kind, payload)
    # spec_kind: "unary" (payload=choice_nid) or "multi" (payload=TreeFactorSpec)
    tensor_specs: tuple[tuple[tuple[int, ...], str, Any], ...]
    # Pairwise contraction tree: list of (idx_a, idx_b, keep_axes_tuple)
    contractions: tuple[tuple[int, int, tuple[int, ...]], ...]
    output_axes: tuple[int, ...]
    peak_entries: int
    peak_bits: float
    total_work_bits: float
    estimated_flops: int
    planning_time_s: float

    def estimate_memory_mb(self, *, bytes_per_entry: int = 8) -> float:
        return (self.peak_entries * bytes_per_entry * 2) / (1024.0 * 1024.0)

    def summary(self) -> str:
        return "\n".join([
            f"Twofoil DenseTensorPlan: {self.program_name}",
            f"  variables: {len(self.var_nids)}, initial tensors: {len(self.tensor_specs)}, "
            f"contractions: {len(self.contractions)}",
            f"  peak dense tensor: {self.peak_entries:,} entries ({self.peak_bits:.2f} bits, "
            f"~{self.estimate_memory_mb():.2f} MiB f64)",
            f"  estimated work: {self.estimated_flops:,} ops ({self.total_work_bits:.2f} bits)",
            f"  planning time: {self.planning_time_s * 1000:.2f} ms",
        ])

    def __str__(self) -> str:
        return self.summary()


def _plan_greedy_contractions(
    initial_axes: Sequence[tuple[int, ...]],
    dims: Sequence[int],
    output_axes: tuple[int, ...],
) -> tuple[list[tuple[int, int, tuple[int, ...]]], int, int]:
    """Build a greedy min-intermediate-size pairwise contraction tree.

    Returns `(contractions, peak_entries, total_flops)`.
    """
    n = len(initial_axes)
    if n == 0:
        return [], 1, 0
    if n == 1:
        sz = math.prod(dims[a] for a in initial_axes[0]) if initial_axes[0] else 1
        return [], sz, sz

    # Active tensor pool: list of (pool_idx, frozenset_of_axes)
    active: list[tuple[int, set[int]]] = [(i, set(ax)) for i, ax in enumerate(initial_axes)]
    out_set = set(output_axes)

    # Track how many active tensors reference each axis
    axis_refcount: dict[int, int] = {}
    for _, ax_set in active:
        for a in ax_set:
            axis_refcount[a] = axis_refcount.get(a, 0) + 1

    peak_entries = max((math.prod(dims[a] for a in ax) if ax else 1) for ax in initial_axes)
    total_flops = 0
    contractions: list[tuple[int, int, tuple[int, ...]]] = []
    next_pool_idx = n

    while len(active) > 1:
        m = len(active)
        best_score: tuple[int, int, int, int, int] | None = None
        best_pair = (0, 1)
        best_keep: set[int] = set()
        best_union_sz = 1

        # Evaluate candidate pairs (prefer pairs sharing at least one axis)
        shared_pairs: list[tuple[int, int]] = []
        for i in range(m):
            ai = active[i][1]
            for j in range(i + 1, m):
                if ai & active[j][1]:
                    shared_pairs.append((i, j))

        cand_pairs = shared_pairs if shared_pairs else [(0, 1)]
        for i, j in cand_pairs:
            _, ax_i = active[i]
            _, ax_j = active[j]
            union = ax_i | ax_j
            shared = ax_i & ax_j
            # An axis stays live if it is in output_axes or still referenced by another active tensor
            keep = set()
            for a in union:
                in_both = 2 if a in shared else 1
                if a in out_set or axis_refcount[a] > in_both:
                    keep.add(a)
            keep_sz = math.prod(dims[a] for a in keep) if keep else 1
            union_sz = math.prod(dims[a] for a in union) if union else 1
            score = (keep_sz, union_sz, len(keep), -len(shared), i * m + j)
            if best_score is None or score < best_score:
                best_score = score
                best_pair = (i, j)
                best_keep = keep
                best_union_sz = union_sz

        bi, bj = best_pair
        idx_a, ax_a = active[bi]
        idx_b, ax_b = active[bj]

        # Update axis reference counts
        for a in ax_a:
            axis_refcount[a] -= 1
        for a in ax_b:
            axis_refcount[a] -= 1
        for a in best_keep:
            axis_refcount[a] = axis_refcount.get(a, 0) + 1

        keep_sorted = tuple(sorted(best_keep))
        keep_sz = math.prod(dims[a] for a in keep_sorted) if keep_sorted else 1
        peak_entries = max(peak_entries, keep_sz)
        total_flops += best_union_sz
        contractions.append((idx_a, idx_b, keep_sorted))

        # Remove bj then bi (bj > bi) and append merged tensor
        active.pop(bj)
        active.pop(bi)
        active.append((next_pool_idx, set(keep_sorted)))
        next_pool_idx += 1

    return contractions, peak_entries, total_flops


def compile_dense_plan(
    prog: Callable[[], Any] | TracedProgram | TreePlan,
    *,
    keep_output: bool = False,
) -> DenseTensorPlan | None:
    """Compile a program or `TreePlan` into a `DenseTensorPlan` without evaluating tables."""
    t0 = time.perf_counter()
    if isinstance(prog, TreePlan):
        tp = prog
        if keep_output and not tp.keep_output:
            raise ValueError("Compile the tree plan with keep_output=True for a distribution.")
    else:
        traced = trace(prog)
        tp = compile_tree_program(traced, keep_output=keep_output)
        if tp is None:
            return None

    if tp.has_poly:
        return None  # Dense tensor backend targets numeric / exact integer & float queries

    var_nids = tp.choice_nids
    nid_to_axis = {nid: i for i, nid in enumerate(var_nids)}
    est_dims = tuple(max(1, len(tp.nodes[nid].data[0])) for nid in var_nids)

    tensor_specs: list[tuple[tuple[int, ...], str, Any]] = []
    # Every choice contributes a unary prior (+ unary factor) tensor
    for nid in var_nids:
        ax = nid_to_axis[nid]
        tensor_specs.append(((ax,), "unary", nid))

    # Every multi-variable factor spec from all bags contributes one dense tensor
    seen_specs: set[int] = set()
    for bag in tp.bags:
        for spec in bag.factor_specs:
            if id(spec) in seen_specs:
                continue
            seen_specs.add(id(spec))
            axes = tuple(nid_to_axis[v] for v in spec.scope)
            tensor_specs.append((axes, "multi", spec))

    output_axes = tuple(nid_to_axis[v] for v in tp.output_scope) if keep_output else ()
    initial_axes = [axes for axes, _, _ in tensor_specs]
    contractions, peak_entries, est_flops = _plan_greedy_contractions(
        initial_axes, est_dims, output_axes
    )
    peak_bits = math.log2(max(1, peak_entries))
    work_bits = math.log2(max(1, est_flops))

    return DenseTensorPlan(
        program_name=tp.program_name,
        tree_plan=tp,
        var_nids=var_nids,
        nid_to_axis=nid_to_axis,
        est_dims=est_dims,
        tensor_specs=tuple(tensor_specs),
        contractions=tuple(contractions),
        output_axes=output_axes,
        peak_entries=peak_entries,
        peak_bits=peak_bits,
        total_work_bits=work_bits,
        estimated_flops=est_flops,
        planning_time_s=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# Pure-Python Dense Tensor Contraction Fallback (zero dependencies)
# ---------------------------------------------------------------------------


def _compute_strides(axes: Sequence[int], dims: Sequence[int]) -> list[int]:
    n = len(axes)
    strides = [1] * n
    for i in range(n - 2, -1, -1):
        strides[i] = strides[i + 1] * dims[axes[i + 1]]
    return strides


def _reduce_axes_py(
    axes: tuple[int, ...],
    data: list[Any],
    keep_set: set[int],
    dims: Sequence[int],
    semiring: Semiring[Any],
) -> tuple[tuple[int, ...], list[Any]]:
    if all(a in keep_set for a in axes):
        return axes, data
    kept = tuple(a for a in axes if a in keep_set)
    out_len = math.prod(dims[a] for a in kept) if kept else 1
    out = [semiring.zero] * out_len
    if not axes:
        out[0] = data[0]
        return kept, out
    kept_strides = _compute_strides(kept, dims)
    pos_map = {a: i for i, a in enumerate(kept)}
    axis_dst_stride = [kept_strides[pos_map[a]] if a in pos_map else 0 for a in axes]
    src_dims = [dims[a] for a in axes]
    rank = len(axes)
    coord = [0] * rank
    dst_idx = 0
    add = semiring.add
    for val in data:
        out[dst_idx] = add(out[dst_idx], val)
        for d in range(rank - 1, -1, -1):
            coord[d] += 1
            dst_idx += axis_dst_stride[d]
            if coord[d] < src_dims[d]:
                break
            coord[d] = 0
            dst_idx -= src_dims[d] * axis_dst_stride[d]
    return kept, out


def _contract_network_py(
    initial: list[tuple[tuple[int, ...], list[Any]]],
    dims: Sequence[int],
    contractions: Sequence[tuple[int, int, tuple[int, ...]]],
    output_axes: tuple[int, ...],
    semiring: Semiring[Any],
    max_entries: int | None = None,
) -> tuple[tuple[int, ...], list[Any], int]:
    """Exact pure-Python dense tensor-network contraction over any Semiring."""
    if not initial:
        return (), [semiring.one], 1
    pool: list[tuple[tuple[int, ...], list[Any]] | None] = list(initial)
    peak = max(len(d) for _, d in initial)
    add = semiring.add
    mul = semiring.mul
    zero = semiring.zero

    for ia, ib, keep_axes in contractions:
        ta = pool[ia]
        tb = pool[ib]
        assert ta is not None and tb is not None
        pool[ia] = None
        pool[ib] = None
        ax_a, data_a = ta
        ax_b, data_b = tb

        keep_set = set(keep_axes)
        ax_a, data_a = _reduce_axes_py(ax_a, data_a, keep_set | set(ax_b), dims, semiring)
        ax_b, data_b = _reduce_axes_py(ax_b, data_b, keep_set | set(ax_a), dims, semiring)

        union_axes = list(ax_a) + [a for a in ax_b if a not in ax_a]
        out_axes = tuple(a for a in keep_axes if a in union_axes)
        out_len = math.prod(dims[a] for a in out_axes) if out_axes else 1
        if max_entries is not None and out_len > max_entries:
            raise FrontierTooWideError(
                f"Dense tensor contraction exceeded max_frontier_states={max_entries:,} (reached {out_len:,} entries).",
                program_name="dense",
                actual_frontier_states=out_len,
                max_frontier_states=max_entries,
            )
        peak = max(peak, out_len)
        out_data = [zero] * out_len

        u_rank = len(union_axes)
        u_dims = [dims[a] for a in union_axes]
        pos_u = {a: i for i, a in enumerate(union_axes)}

        sa_raw = _compute_strides(ax_a, dims)
        sb_raw = _compute_strides(ax_b, dims)
        sc_raw = _compute_strides(out_axes, dims)

        sa = [0] * u_rank
        for p, a in enumerate(ax_a):
            sa[pos_u[a]] = sa_raw[p]
        sb = [0] * u_rank
        for p, a in enumerate(ax_b):
            sb[pos_u[a]] = sb_raw[p]
        sc = [0] * u_rank
        for p, a in enumerate(out_axes):
            sc[pos_u[a]] = sc_raw[p]

        total_iters = math.prod(u_dims) if u_dims else 1
        coord = [0] * u_rank
        idx_a = idx_b = idx_c = 0
        for _ in range(total_iters):
            va = data_a[idx_a]
            vb = data_b[idx_b]
            if not semiring.is_zero(va) and not semiring.is_zero(vb):
                out_data[idx_c] = add(out_data[idx_c], mul(va, vb))
            for d in range(u_rank - 1, -1, -1):
                coord[d] += 1
                idx_a += sa[d]
                idx_b += sb[d]
                idx_c += sc[d]
                if coord[d] < u_dims[d]:
                    break
                coord[d] = 0
                idx_a -= u_dims[d] * sa[d]
                idx_b -= u_dims[d] * sb[d]
                idx_c -= u_dims[d] * sc[d]

        pool.append((out_axes, out_data))

    last = next(x for x in reversed(pool) if x is not None)
    red_axes, red_data = _reduce_axes_py(last[0], last[1], set(output_axes), dims, semiring)
    # Permute to output_axes order if needed
    final_axes = tuple(a for a in output_axes if a in red_axes)
    if red_axes != final_axes and len(red_data) > 1:
        r_strides = _compute_strides(red_axes, dims)
        pos_r = {a: i for i, a in enumerate(red_axes)}
        m_strides = [r_strides[pos_r[a]] for a in final_axes]
        f_dims = [dims[a] for a in final_axes]
        perm_out = [zero] * len(red_data)
        coord = [0] * len(final_axes)
        s_idx = 0
        for d_idx in range(len(red_data)):
            perm_out[d_idx] = red_data[s_idx]
            for d in range(len(final_axes) - 1, -1, -1):
                coord[d] += 1
                s_idx += m_strides[d]
                if coord[d] < f_dims[d]:
                    break
                coord[d] = 0
                s_idx -= f_dims[d] * m_strides[d]
        red_data = perm_out
    return final_axes, red_data, peak


# ---------------------------------------------------------------------------
# Materialization & High-Level Execution (`count`, `prob`, `dist`)
# ---------------------------------------------------------------------------


def _materialize_dense_tensors(
    dplan: DenseTensorPlan,
    semiring: Semiring[Any],
    *,
    max_entries: int | None = None,
) -> tuple[Any, list[tuple[Any, ...]], list[int], list[tuple[tuple[int, ...], list[Any]]]] | None:
    """Materialize all unary and multi-variable factors as dense flat lists.

    Returns `(global_const, active_domains_by_axis, dims, initial_tensors)` or `None` if UNSAT.
    """
    tp = dplan.tree_plan
    ok0, global_const = _eval_spec_on_env(tp.const_factor, {}, semiring)
    if not ok0 or semiring.is_zero(global_const):
        return None

    add = semiring.add
    mul = semiring.mul
    coerce = semiring.coerce
    is_zero = semiring.is_zero
    one = semiring.one

    active_domains: list[tuple[Any, ...]] = []
    dims: list[int] = []
    unary_data: dict[int, list[Any]] = {}

    for ax, nid in enumerate(dplan.var_nids):
        dom, wts = tp.nodes[nid].data
        u_spec = tp.unary_factors.get(nid)
        acc: dict[Any, Any] = {}
        for idx, val in enumerate(dom):
            w_prior = one if wts is None else coerce(wts[idx])
            if is_zero(w_prior):
                continue
            if u_spec is not None:
                ok, w_extra = _eval_spec_on_env(u_spec, {nid: val}, semiring)
                if not ok or is_zero(w_extra):
                    continue
                w = mul(w_prior, w_extra)
                if is_zero(w):
                    continue
            else:
                w = w_prior
            prev = acc.get(val)
            acc[val] = w if prev is None else add(prev, w)
        surviving = [(val, w) for val, w in acc.items() if not is_zero(w)]
        if not surviving:
            return None
        active_domains.append(tuple(val for val, _ in surviving))
        dims.append(len(surviving))
        unary_data[ax] = [w for _, w in surviving]

    initial: list[tuple[tuple[int, ...], list[Any]]] = []
    for axes, kind, payload in dplan.tensor_specs:
        n_entries = math.prod(dims[ax] for ax in axes)
        if max_entries is not None and n_entries > max_entries:
            raise FrontierTooWideError(
                f"Dense factor for {dplan.program_name} exceeded max_frontier_states={max_entries:,} "
                f"(factor size {n_entries:,}).",
                program_name=dplan.program_name,
                actual_frontier_states=n_entries,
                max_frontier_states=max_entries,
            )
        if kind == "unary":
            ax = axes[0]
            initial.append((axes, unary_data[ax]))
        else:
            spec: TreeFactorSpec = payload
            doms = [active_domains[ax] for ax in axes]
            scope = spec.scope
            data: list[Any] = []
            for vals in product(*doms):
                env = dict(zip(scope, vals))
                ok, w = _eval_spec_on_env(spec, env, semiring)
                data.append(w if ok else semiring.zero)
            initial.append((axes, data))

    return global_const, active_domains, dims, initial


def _scale_tensors_to_u64(
    global_const: Any,
    initial: list[tuple[tuple[int, ...], list[Any]]],
) -> tuple[int, int, list[tuple[tuple[int, ...], list[int]]], int] | None:
    """Scale nonnegative rational/int dense tensors to exact nonnegative `u64` ints.

    Returns `(scaled_global_num, total_denom_scale, int_tensors, upper_bound)` or `None`
    if any weight is negative or exceeds safe `u64` scaling.
    """
    max_u64 = (1 << 62) - 1
    g_frac = Fraction(global_const) if not isinstance(global_const, Fraction) else global_const
    if g_frac < 0:
        return None
    total_denom_scale = g_frac.denominator
    g_num = g_frac.numerator
    upper_bound = max(1, g_num)

    scaled_tensors: list[tuple[tuple[int, ...], list[int]]] = []
    for axes, data in initial:
        if all(type(x) is int and 0 <= x <= max_u64 for x in data):
            int_data = list(data)
            t_sum = sum(int_data)
            upper_bound *= max(1, t_sum)
            scaled_tensors.append((axes, int_data))
        else:
            fracs: list[Fraction] = []
            for x in data:
                f = x if isinstance(x, Fraction) else Fraction(x)
                if f < 0:
                    return None
                fracs.append(f)
            denom = math.lcm(*(f.denominator for f in fracs)) if fracs else 1
            int_data = [f.numerator * (denom // f.denominator) for f in fracs]
            if any(v > max_u64 for v in int_data):
                return None
            total_denom_scale *= denom
            upper_bound *= max(1, sum(int_data))
            scaled_tensors.append((axes, int_data))

    return g_num, total_denom_scale, scaled_tensors, upper_bound


def _normalize_dense_f64(
    initial: list[tuple[tuple[int, ...], list[Any]]],
    dims: Sequence[int],
) -> tuple[list[tuple[tuple[int, ...], list[float]]], Fraction] | None:
    """Rescale nonnegative rational factors before converting any value to float.

    After dividing by each maximum, partial sums are bounded by the number of
    assignments. A positive path is at least the product of the smallest positive
    normalized entries. Use exact contraction when either bound is unsafe.
    """
    if math.prod(dims).bit_length() > 1023:
        return None
    scale = lower = Fraction(1)
    normalized = []
    for axes, data in initial:
        maximum = max(data)
        if maximum:
            lower *= min(v for v in data if v) / maximum
            if lower < Fraction(1, 1 << 1022):
                return None
            scale *= maximum
            normalized.append((axes, [float(v / maximum) for v in data]))
        else:
            normalized.append((axes, [0.0] * len(data)))
    return normalized, scale


def _contract_with_torch_f64(
    initial: list[tuple[tuple[int, ...], list[float]]],
    dims: Sequence[int],
    contractions: Sequence[tuple[int, int, tuple[int, ...]]],
    output_axes: tuple[int, ...],
) -> tuple[tuple[int, ...], list[float], int] | None:
    """Optional PyTorch CPU/GPU contraction hook when `device='torch'` and torch is installed."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return None

    if not initial:
        return (), [1.0], 1
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pool: list[tuple[tuple[int, ...], Any] | None] = []
    peak = 1
    for axes, data in initial:
        shape = tuple(dims[a] for a in axes) if axes else ()
        t = torch.tensor(data, dtype=torch.float64, device=dev).reshape(shape)
        peak = max(peak, t.numel())
        pool.append((axes, t))

    for ia, ib, keep_axes in contractions:
        ta_item = pool[ia]
        tb_item = pool[ib]
        assert ta_item is not None and tb_item is not None
        pool[ia] = None
        pool[ib] = None
        ax_a, ta = ta_item
        ax_b, tb = tb_item
        all_axes = list(dict.fromkeys([*ax_a, *ax_b, *keep_axes]))
        if len(all_axes) > 52:
            return None
        letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
        sym = {a: letters[i] for i, a in enumerate(all_axes)}
        sub_a = "".join(sym[a] for a in ax_a)
        sub_b = "".join(sym[a] for a in ax_b)
        out_ax = tuple(a for a in keep_axes if a in sym)
        sub_c = "".join(sym[a] for a in out_ax)
        tc = torch.einsum(f"{sub_a},{sub_b}->{sub_c}", ta, tb)
        peak = max(peak, tc.numel())
        pool.append((out_ax, tc))

    last = next(x for x in reversed(pool) if x is not None)
    ax_l, tl = last
    out_ax = tuple(a for a in output_axes if a in ax_l)
    if ax_l != out_ax:
        all_axes = list(dict.fromkeys([*ax_l, *out_ax]))
        letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
        sym = {a: letters[i] for i, a in enumerate(all_axes)}
        sub_l = "".join(sym[a] for a in ax_l)
        sub_o = "".join(sym[a] for a in out_ax)
        tl = torch.einsum(f"{sub_l}->{sub_o}", tl)
    return out_ax, tl.reshape(-1).cpu().tolist(), peak


def _compute_tree_prior(tp: TreePlan) -> Fraction:
    denom = Fraction(1)
    prob_sr = ProbabilitySemiring()
    for nid in tp.choice_nids:
        dom, wts = tp.nodes[nid].data
        if wts is None:
            denom *= len(dom)
        else:
            denom *= sum((prob_sr.coerce(w) for w in wts), Fraction(0))
    return denom * tp.preprocess_prior_ratio


def run_dense_count(
    dplan: DenseTensorPlan,
    *,
    mod: int | None = None,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    return_stats: bool = False,
) -> int | Fraction | tuple[int | Fraction, ExecutionStats]:
    """Exact `count()` via dense multidimensional tensor contraction (Rust CRT/u128 or Python fallback)."""
    if mod is not None and (type(mod) is not int or mod <= 0):
        raise ValueError("count() mod must be a positive integer")
    t0 = time.perf_counter() if return_stats else 0.0
    tp = dplan.tree_plan
    limit = _resolve_tree_limit(
        tp,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        semiring_kind="fraction" if tp.has_rational else "int",
        query="count",
    )

    if tp.preprocess_unsat:
        ans_u: int | Fraction = 0
        if return_stats:
            return ans_u, ExecutionStats(
                query="count",
                program_name=dplan.program_name,
                backend="dense_tensor",
                planning_time_s=dplan.planning_time_s,
                execution_time_s=time.perf_counter() - t0,
                peak_frontier_states=0,
                total_expanded_states=0,
                total_merged_states=0,
                num_steps=len(dplan.contractions),
                estimated_peak_cut_bits=dplan.peak_bits,
                estimated_total_work_bits=dplan.total_work_bits,
                selected_planner=f"dense({tp.method})",
                execution_engine="preprocess_unsat",
            )
        return ans_u

    semiring: Semiring[Any] = (
        ModPSemiring(mod)
        if mod is not None
        else (FractionSemiring() if tp.has_rational else ExactIntSemiring())
    )
    mat = _materialize_dense_tensors(dplan, semiring, max_entries=limit)
    if mat is None:
        ans_z: int | Fraction = 0
        if return_stats:
            return ans_z, ExecutionStats(
                query="count",
                program_name=dplan.program_name,
                backend="dense_tensor",
                planning_time_s=dplan.planning_time_s,
                execution_time_s=time.perf_counter() - t0,
                peak_frontier_states=0,
                total_expanded_states=0,
                total_merged_states=0,
                num_steps=len(dplan.contractions),
                estimated_peak_cut_bits=dplan.peak_bits,
                estimated_total_work_bits=dplan.total_work_bits,
                selected_planner=f"dense({tp.method})",
                execution_engine="python",
            )
        return ans_z

    global_const, _, dims, initial = mat
    # Re-plan contractions on tightened dims (strictly better when unary pruning shrank dims!)
    contractions, _, _ = _plan_greedy_contractions([ax for ax, _ in initial], dims, ())

    native_mod = get_native_module()
    engine_used = "python"
    peak_entries = 1
    ans: int | Fraction

    scaled = _scale_tensors_to_u64(global_const, initial) if (native_mod is not None and not (mod is not None and tp.has_rational)) else None
    if native_mod is not None and scaled is not None:
        g_num, denom_scale, int_tensors, upper_bound = scaled
        if mod is None or denom_scale == 1:
            try:
                rust_tensors = [(list(ax), vals) for ax, vals in int_tensors]
                rust_contr = [(ia, ib, list(kp)) for ia, ib, kp in contractions]
                _, out_vals, peak_entries, engine_used = native_mod.contract_dense_exact(
                    rust_tensors,
                    dims,
                    rust_contr,
                    [],
                    upper_bound,
                    mod_p=mod if (mod is not None and mod < (1 << 62)) else None,
                    max_entries=limit,
                )
                raw_int = out_vals[0] * g_num
                if mod is not None:
                    ans = raw_int % mod
                elif denom_scale == 1:
                    ans = raw_int
                else:
                    fr = Fraction(raw_int, denom_scale)
                    ans = fr.numerator if fr.denominator == 1 else fr
            except RuntimeError as exc:
                if str(exc).startswith("TENSOR_TOO_LARGE:"):
                    _, ent_s, lim_s = str(exc).split(":")
                    raise FrontierTooWideError(
                        f"Dense tensor contraction for count({dplan.program_name}) exceeded "
                        f"max_frontier_states={int(lim_s):,} (reached {int(ent_s):,} entries).",
                        program_name=dplan.program_name,
                        query="count",
                        actual_frontier_states=int(ent_s),
                        max_frontier_states=int(lim_s),
                    ) from None
                raise
        else:
            scaled = None

    if native_mod is None or scaled is None:
        _, out_data, peak_entries = _contract_network_py(
            initial, dims, contractions, (), semiring, max_entries=limit
        )
        raw = semiring.mul(out_data[0], global_const)
        if isinstance(raw, Fraction) and raw.denominator == 1:
            ans = raw.numerator
        else:
            ans = raw

    if return_stats:
        return ans, ExecutionStats(
            query="count",
            program_name=dplan.program_name,
            backend="dense_tensor",
            planning_time_s=dplan.planning_time_s,
            execution_time_s=time.perf_counter() - t0,
            peak_frontier_states=peak_entries,
            total_expanded_states=peak_entries,
            total_merged_states=0,
            num_steps=len(contractions),
            estimated_peak_cut_bits=dplan.peak_bits,
            estimated_total_work_bits=dplan.total_work_bits,
            selected_planner=f"dense({tp.method})",
            estimated_memory_mb=(peak_entries * 16) / (1024.0 * 1024.0),
            execution_engine=engine_used,
        )
    return ans


def run_dense_prob(
    dplan: DenseTensorPlan,
    *,
    exact: bool = False,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    device: str = "auto",
    return_stats: bool = False,
) -> Fraction | float | tuple[Fraction | float, ExecutionStats]:
    """`prob()` via dense tensor contraction (`faer` f64 GEMM when `exact=False`, exact CRT when `exact=True`)."""
    t0 = time.perf_counter() if return_stats else 0.0
    tp = dplan.tree_plan
    limit = _resolve_tree_limit(
        tp,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        semiring_kind="fraction" if exact else "int",
        query="prob",
    )

    if tp.preprocess_unsat:
        zero_p: Fraction | float = Fraction(0) if exact else 0.0
        if return_stats:
            return zero_p, ExecutionStats(
                query="prob",
                program_name=dplan.program_name,
                backend="dense_tensor",
                planning_time_s=dplan.planning_time_s,
                execution_time_s=time.perf_counter() - t0,
                peak_frontier_states=0,
                total_expanded_states=0,
                total_merged_states=0,
                num_steps=len(dplan.contractions),
                selected_planner=f"dense({tp.method})",
                execution_engine="preprocess_unsat",
            )
        return zero_p

    semiring = ProbabilitySemiring()
    mat = _materialize_dense_tensors(dplan, semiring, max_entries=limit)
    if mat is None:
        zero_p = Fraction(0) if exact else 0.0
        if return_stats:
            return zero_p, ExecutionStats(
                query="prob",
                program_name=dplan.program_name,
                backend="dense_tensor",
                planning_time_s=dplan.planning_time_s,
                execution_time_s=time.perf_counter() - t0,
                peak_frontier_states=0,
                total_expanded_states=0,
                total_merged_states=0,
                num_steps=len(dplan.contractions),
                selected_planner=f"dense({tp.method})",
                execution_engine="python",
            )
        return zero_p

    global_const, _, dims, initial = mat
    contractions, peak, _ = _plan_greedy_contractions([ax for ax, _ in initial], dims, ())
    prior_denom = _compute_tree_prior(tp)

    native_mod = get_native_module()
    engine_used = "python"
    peak_entries = 1
    out_val: Fraction | float

    normalized = (
        _normalize_dense_f64(initial, dims)
        if not exact and (native_mod is not None or device == "torch")
        else None
    )
    if normalized is not None and device == "torch" and (limit is None or peak <= limit):
        f64_tensors, scale = normalized
        torch_res = _contract_with_torch_f64(f64_tensors, dims, contractions, ())
        if torch_res is not None:
            _, t_vals, peak_entries = torch_res
            out_val = float(Fraction(t_vals[0]) * scale * global_const / prior_denom) if prior_denom else 0.0
            engine_used = "torch_einsum"
            if return_stats:
                return out_val, ExecutionStats(
                    query="prob",
                    program_name=dplan.program_name,
                    backend="dense_tensor",
                    planning_time_s=dplan.planning_time_s,
                    execution_time_s=time.perf_counter() - t0,
                    peak_frontier_states=peak_entries,
                    total_expanded_states=peak_entries,
                    total_merged_states=0,
                    num_steps=len(contractions),
                    selected_planner=f"dense({tp.method})",
                    execution_engine=engine_used,
                )
            return out_val

    if normalized is not None and native_mod is not None:
        f64_initial, scale = normalized
        rust_contr = [(ia, ib, list(kp)) for ia, ib, kp in contractions]
        try:
            _, f_out, peak_entries = native_mod.contract_dense_f64(
                f64_initial, dims, rust_contr, [], max_entries=limit
            )
            out_val = float(Fraction(f_out[0]) * scale * global_const / prior_denom) if prior_denom else 0.0
            engine_used = "rust_dense_faer"
        except RuntimeError as exc:
            if str(exc).startswith("TENSOR_TOO_LARGE:"):
                _, ent_s, lim_s = str(exc).split(":")
                raise FrontierTooWideError(
                    f"Dense tensor contraction for prob({dplan.program_name}) exceeded "
                    f"max_frontier_states={int(lim_s):,} (reached {int(ent_s):,} entries).",
                    program_name=dplan.program_name,
                    query="prob",
                    actual_frontier_states=int(ent_s),
                    max_frontier_states=int(lim_s),
                ) from None
            raise
    else:
        scaled = _scale_tensors_to_u64(global_const, initial) if native_mod is not None else None
        if native_mod is not None and scaled is not None:
            g_num, denom_scale, int_tensors, upper_bound = scaled
            rust_tensors = [(list(ax), vals) for ax, vals in int_tensors]
            rust_contr = [(ia, ib, list(kp)) for ia, ib, kp in contractions]
            try:
                _, out_vals, peak_entries, engine_used = native_mod.contract_dense_exact(
                    rust_tensors, dims, rust_contr, [], upper_bound, mod_p=None, max_entries=limit
                )
            except RuntimeError as exc:
                if str(exc).startswith("TENSOR_TOO_LARGE:"):
                    _, ent_s, lim_s = str(exc).split(":")
                    raise FrontierTooWideError(
                        f"Dense tensor contraction for prob({dplan.program_name}) exceeded "
                        f"max_frontier_states={int(lim_s):,} (reached {int(ent_s):,} entries).",
                        program_name=dplan.program_name,
                        query="prob",
                        actual_frontier_states=int(ent_s),
                        max_frontier_states=int(lim_s),
                    ) from None
                raise
            raw_frac = Fraction(out_vals[0] * g_num, denom_scale)
            p_exact = raw_frac / prior_denom if prior_denom != 0 else Fraction(0)
            out_val = p_exact if exact else float(p_exact)
        else:
            _, out_data, peak_entries = _contract_network_py(
                initial, dims, contractions, (), semiring, max_entries=limit
            )
            raw_frac = out_data[0] * global_const
            p_exact = raw_frac / prior_denom if prior_denom != 0 else Fraction(0)
            out_val = p_exact if exact else float(p_exact)

    if return_stats:
        return out_val, ExecutionStats(
            query="prob",
            program_name=dplan.program_name,
            backend="dense_tensor",
            planning_time_s=dplan.planning_time_s,
            execution_time_s=time.perf_counter() - t0,
            peak_frontier_states=peak_entries,
            total_expanded_states=peak_entries,
            total_merged_states=0,
            num_steps=len(contractions),
            estimated_peak_cut_bits=dplan.peak_bits,
            estimated_total_work_bits=dplan.total_work_bits,
            selected_planner=f"dense({tp.method})",
            estimated_memory_mb=(peak_entries * 16) / (1024.0 * 1024.0),
            execution_engine=engine_used,
        )
    return out_val


def run_dense_dist(
    dplan: DenseTensorPlan,
    *,
    exact: bool = False,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
    return_stats: bool = False,
) -> dict[Any, Fraction | float] | tuple[dict[Any, Fraction | float], ExecutionStats]:
    """`dist()` via dense tensor contraction over `output_axes`."""
    t0 = time.perf_counter() if return_stats else 0.0
    tp = dplan.tree_plan
    if tp.output_nid is None:
        raise ValueError("dist() requires the program to return a value.")
    if not tp.keep_output or len(dplan.output_axes) != len(tp.output_scope):
        raise ValueError("Compile the dense plan with keep_output=True for a distribution.")
    limit = _resolve_tree_limit(
        tp,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        semiring_kind="fraction" if exact else "int",
        query="dist",
    )

    if tp.preprocess_unsat:
        if return_stats:
            return {}, ExecutionStats(
                query="dist",
                program_name=dplan.program_name,
                backend="dense_tensor",
                planning_time_s=dplan.planning_time_s,
                execution_time_s=time.perf_counter() - t0,
                peak_frontier_states=0,
                total_expanded_states=0,
                total_merged_states=0,
                num_steps=len(dplan.contractions),
                selected_planner=f"dense({tp.method})",
                execution_engine="preprocess_unsat",
            )
        return {}

    semiring = ProbabilitySemiring()
    mat = _materialize_dense_tensors(dplan, semiring, max_entries=limit)
    if mat is None:
        if return_stats:
            return {}, ExecutionStats(
                query="dist",
                program_name=dplan.program_name,
                backend="dense_tensor",
                planning_time_s=dplan.planning_time_s,
                execution_time_s=time.perf_counter() - t0,
                peak_frontier_states=0,
                total_expanded_states=0,
                total_merged_states=0,
                num_steps=len(dplan.contractions),
                selected_planner=f"dense({tp.method})",
                execution_engine="python",
            )
        return {}

    global_const, active_domains, dims, initial = mat
    out_axes = dplan.output_axes
    contractions, _, _ = _plan_greedy_contractions([ax for ax, _ in initial], dims, out_axes)

    native_mod = get_native_module()
    engine_used = "python"
    peak_entries = 1
    final_axes: tuple[int, ...]
    final_weights: list[Any]

    normalized = _normalize_dense_f64(initial, dims) if not exact and native_mod is not None else None
    if normalized is not None and native_mod is not None:
        f64_initial, _ = normalized
        rust_contr = [(ia, ib, list(kp)) for ia, ib, kp in contractions]
        try:
            fa, f_out, peak_entries = native_mod.contract_dense_f64(
                f64_initial, dims, rust_contr, list(out_axes), max_entries=limit
            )
            final_axes = tuple(fa)
            final_weights = f_out
            engine_used = "rust_dense_faer"
        except RuntimeError as exc:
            if str(exc).startswith("TENSOR_TOO_LARGE:"):
                _, ent_s, lim_s = str(exc).split(":")
                raise FrontierTooWideError(
                    f"Dense tensor contraction for dist({dplan.program_name}) exceeded "
                    f"max_frontier_states={int(lim_s):,} (reached {int(ent_s):,} entries).",
                    program_name=dplan.program_name,
                    query="dist",
                    actual_frontier_states=int(ent_s),
                    max_frontier_states=int(lim_s),
                ) from None
            raise
    else:
        scaled = _scale_tensors_to_u64(global_const, initial) if native_mod is not None else None
        if native_mod is not None and scaled is not None:
            g_num, _, int_tensors, upper_bound = scaled
            rust_tensors = [(list(ax), vals) for ax, vals in int_tensors]
            rust_contr = [(ia, ib, list(kp)) for ia, ib, kp in contractions]
            try:
                fa, out_vals, peak_entries, engine_used = native_mod.contract_dense_exact(
                    rust_tensors, dims, rust_contr, list(out_axes), upper_bound, mod_p=None, max_entries=limit
                )
                final_axes = tuple(fa)
                final_weights = [v * g_num for v in out_vals]
            except RuntimeError as exc:
                if str(exc).startswith("TENSOR_TOO_LARGE:"):
                    _, ent_s, lim_s = str(exc).split(":")
                    raise FrontierTooWideError(
                        f"Dense tensor contraction for dist({dplan.program_name}) exceeded "
                        f"max_frontier_states={int(lim_s):,} (reached {int(ent_s):,} entries).",
                        program_name=dplan.program_name,
                        query="dist",
                        actual_frontier_states=int(ent_s),
                        max_frontier_states=int(lim_s),
                    ) from None
                raise
        else:
            final_axes, final_weights, peak_entries = _contract_network_py(
                initial, dims, contractions, out_axes, semiring, max_entries=limit
            )

    # Project output tensor onto output expression
    out_nids = tuple(dplan.var_nids[ax] for ax in final_axes)
    out_doms = [active_domains[ax] for ax in final_axes]
    masses: dict[Any, Any] = {}
    if not final_axes:
        env: dict[int, Any] = {}
        _eval_nodes_env(tp.output_nodes, env)
        if final_weights and final_weights[0] != 0:
            masses[env[tp.output_nid]] = final_weights[0]
    else:
        for vals, w in zip(product(*out_doms), final_weights):
            if w == 0:
                continue
            env = dict(zip(out_nids, vals))
            _eval_nodes_env(tp.output_nodes, env)
            ov = env[tp.output_nid]
            masses[ov] = masses.get(ov, 0) + w

    # Normalize exact masses before rounding, even when the caller wants floats.
    total = sum(masses.values())
    out_dist: dict[Any, Fraction | float] = {}
    if total:
        out_dist = {
            key: Fraction(value, total) if exact else float(value / total)
            for key, value in masses.items() if value
        }

    if return_stats:
        return out_dist, ExecutionStats(
            query="dist",
            program_name=dplan.program_name,
            backend="dense_tensor",
            planning_time_s=dplan.planning_time_s,
            execution_time_s=time.perf_counter() - t0,
            peak_frontier_states=peak_entries,
            total_expanded_states=peak_entries,
            total_merged_states=0,
            num_steps=len(contractions),
            estimated_peak_cut_bits=dplan.peak_bits,
            estimated_total_work_bits=dplan.total_work_bits,
            selected_planner=f"dense({tp.method})",
            estimated_memory_mb=(peak_entries * 16) / (1024.0 * 1024.0),
            execution_engine=engine_used,
        )
    return out_dist
