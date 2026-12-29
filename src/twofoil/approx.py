"""Opt-in approximate tensor-network (MPS/CT-bMPS) & Rao-Blackwellized hybrid inference.

All default Twofoil queries remain strictly exact. This module provides opt-in
approximate and hybrid inference backends for high-treewidth models:

1. **MPS / CT-bMPS SVD-truncated tensor-train contraction** (`MPSState`,
   `MPSResult`, `mps_count`, `mps_prob`, `mps_dist`):
   Maintains a live Matrix Product State (bond-dimension-bounded tensor train)
   with memory `O(w * d * chi^2)` instead of `O(d^w)`, gated at every SVD cut
   by ATG Theorem 2.1 (`assess_cut_compression` / `rank_lower_bound`).

2. **Rao-Blackwellized Hybrid Inference** (`select_exact_cutset`,
   `HybridInferenceResult`, `rb_importance_sample`, `rb_smc`,
   `rb_collapsed_gibbs`):
   Automatically partitions variables into a small loop cutset `C` and a
   bounded-treewidth exact sub-problem `R` (`treewidth(R) <= max_exact_treewidth`),
   analytically eliminating `R` with Twofoil's exact junction-tree / factor
   engine for every particle or MCMC step.
"""

from __future__ import annotations

import bisect
import math
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from typing import Any

from twofoil.compiler import compile_program, dependency_order
from twofoil.decomposition import TreeDecomposition, min_fill_decomposition
from twofoil.engine import (
    DEFAULT_MAX_FRONTIER_STATES,
    CutCompressionEvent,
    _eval_op,
    _jacobi_symmetric_eig,
    _reconstruct_output,
    eval_concrete,
    run_approx_forward,
    run_forward,
)
from twofoil.factors import Factor, multiply_factors
from twofoil.geometry import assess_cut_compression, greedy_frontier_order
from twofoil.ir import Node, TracedProgram, trace
from twofoil.preprocess import preprocess_program
from twofoil.semirings import FloatSemiring, FractionSemiring, Poly
from twofoil.treecompiler import TreeFactorSpec, _cone_info

Program = Callable[[], Any] | TracedProgram


# ---------------------------------------------------------------------------
# Pure-Python Thin SVD & Matrix Helpers for MPS
# ---------------------------------------------------------------------------


def _mat_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    m = len(a)
    if m == 0:
        return []
    k_dim = len(a[0])
    n = len(b[0]) if b else 0
    out = [[0.0] * n for _ in range(m)]
    for i in range(m):
        ai = a[i]
        oi = out[i]
        for k in range(k_dim):
            aik = ai[k]
            if aik != 0.0:
                bk = b[k]
                for j in range(n):
                    oi[j] += aik * bk[j]
    return out


def _svd_split_matrix(
    mat: list[list[float]],
    *,
    eps: float,
    max_bond: int | None,
    frac_bits: int = 0,
    mod_bits: int = 64,
    min_compression_ratio: float = 0.85,
) -> tuple[list[list[float]], list[list[float]], int, int, float, bool]:
    """Factorize an `m x n` matrix `M ~= L @ R` with balanced singular-value scaling.

    Returns ``(L, R, full_rank, retained_rank, rel_frob_err, skipped_by_thm_2_1)``.
    `L` has shape `(m, r)` and `R` has shape `(r, n)` where `r <= min(m, n, max_bond)`.
    """
    m = len(mat)
    n = len(mat[0]) if m else 0
    if m == 0 or n == 0:
        return [[0.0] for _ in range(m)], [[0.0] * n], 0, 1, 0.0, False

    frob_sq = sum(x * x for row in mat for x in row)
    if frob_sq <= 0.0:
        return [[0.0] for _ in range(m)], [[0.0] * n], 0, 1, 0.0, False

    cut_rk = min(m, n)
    # ATG Theorem 2.1 compressibility gate:
    # When no hard `max_bond` forces truncation and Theorem 2.1 certifies that
    # tolerance `eps` cannot compress this cut, skip SVD and split cleanly!
    assessment = assess_cut_compression(
        cut_rk,
        eps,
        frac_bits=frac_bits,
        mod_bits=mod_bits,
        max_rank=max_bond,
        min_compression_ratio=min_compression_ratio,
    )
    if not assessment.compressible and (max_bond is None or cut_rk <= max_bond):
        # Exact identity split without running eigensolver
        if m <= n:
            L = [[1.0 if i == j else 0.0 for j in range(m)] for i in range(m)]
            R = [list(row) for row in mat]
        else:
            L = [list(row) for row in mat]
            R = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        return L, R, cut_rk, cut_rk, 0.0, True

    # Build smaller Gram matrix for exact symmetric Jacobi eigendecomposition
    transpose = m > n
    if transpose:
        r_dim = n
        gram = [[0.0] * r_dim for _ in range(r_dim)]
        for row in mat:
            for i in range(r_dim):
                ri = row[i]
                if ri != 0.0:
                    gi = gram[i]
                    for j in range(i, r_dim):
                        gi[j] += ri * row[j]
        for i in range(r_dim):
            for j in range(i + 1, r_dim):
                gram[j][i] = gram[i][j]
    else:
        r_dim = m
        gram = [[0.0] * r_dim for _ in range(r_dim)]
        for i in range(r_dim):
            ri = mat[i]
            for j in range(i, r_dim):
                rj = mat[j]
                s = sum(a * b for a, b in zip(ri, rj))
                gram[i][j] = s
                gram[j][i] = s

    eigs, cols = _jacobi_symmetric_eig(gram)
    eigs = [max(0.0, e) for e in eigs]
    tol_eig = frob_sq * 1e-24
    num_rank = sum(1 for e in eigs if e > tol_eig)
    if num_rank == 0:
        return [[0.0] for _ in range(m)], [[0.0] * n], 0, 1, 0.0, False

    eps_sq_budget = eps * eps * frob_sq
    tail_sq = 0.0
    k = num_rank
    while k > 1:
        cand = tail_sq + eigs[k - 1]
        if cand <= eps_sq_budget + 1e-18:
            tail_sq = cand
            k -= 1
        else:
            break
    if max_bond is not None and k > max_bond:
        for idx in range(max_bond, k):
            tail_sq += eigs[idx]
        k = max_bond
    k = max(1, k)
    rel_err = math.sqrt(max(0.0, tail_sq) / frob_sq)

    # Balanced split: L = U_k @ diag(sqrt(s)), R = diag(sqrt(s)) @ V_k^T
    if not transpose:
        # cols[t] is u_t (length m), M = sum_t u_t (u_t^T M)
        L = [[0.0] * k for _ in range(m)]
        R = [[0.0] * n for _ in range(k)]
        for t in range(k):
            u = cols[t]
            sig = math.sqrt(eigs[t])
            if sig <= 0.0:
                continue
            sqrt_s = math.sqrt(sig)
            inv_sqrt_s = 1.0 / sqrt_s
            for i in range(m):
                L[i][t] = u[i] * sqrt_s
            rt = R[t]
            for j in range(n):
                val = 0.0
                for i in range(m):
                    val += u[i] * mat[i][j]
                rt[j] = val * inv_sqrt_s
    else:
        # cols[t] is v_t (length n), M = sum_t (M v_t) v_t^T
        L = [[0.0] * k for _ in range(m)]
        R = [[0.0] * n for _ in range(k)]
        for t in range(k):
            v = cols[t]
            sig = math.sqrt(eigs[t])
            if sig <= 0.0:
                continue
            sqrt_s = math.sqrt(sig)
            inv_sqrt_s = 1.0 / sqrt_s
            rt = R[t]
            for j in range(n):
                rt[j] = v[j] * sqrt_s
            for i in range(m):
                row_i = mat[i]
                val = 0.0
                for j in range(n):
                    val += row_i[j] * v[j]
                L[i][t] = val * inv_sqrt_s

    return L, R, num_rank, k, rel_err, False


# ---------------------------------------------------------------------------
# 1. Matrix Product State (MPS / CT-bMPS) Backend
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MPSResult:
    """Result and ATG Theorem 2.1 compression diagnostics from MPS contraction."""

    value: float | dict[Any, float]
    log_value: float | None
    max_bond: int | None
    peak_bond_dim: int
    peak_mps_entries: int
    eps: float
    svd_attempted: int
    svd_applied: int
    svd_skipped_by_theorem_2_1: int
    max_relative_frobenius_error: float
    events: tuple[CutCompressionEvent, ...]
    execution_time_s: float
    method: str = "mps"


class MPSState:
    """Live bond-dimension-bounded Matrix Product State over open frontier variables.

    Represents a tensor `Psi(x_0, ..., x_{L-1}) = exp(log_scale) * A^(0)[x_0] ... A^(L-1)[x_{L-1}]`
    with polynomial storage `O(sum_j |D_j| * chi_{j-1} * chi_j)`.
    """

    def __init__(
        self,
        *,
        eps: float = 0.05,
        max_bond: int | None = 16,
        frac_bits: int = 0,
        mod_bits: int = 64,
        min_compression_ratio: float = 0.85,
    ) -> None:
        self.eps = float(eps)
        self.max_bond = max_bond
        self.frac_bits = frac_bits
        self.mod_bits = mod_bits
        self.min_compression_ratio = min_compression_ratio

        self.sites: list[int] = []
        self.domains: list[tuple[Any, ...]] = []
        # cores[pos][d_idx] is a (chi_left x chi_right) matrix
        self.cores: list[list[list[list[float]]]] = []
        self.scalar: float = 1.0
        self.log_scale: float = 0.0
        self.is_zero: bool = False

        # Diagnostics
        self.peak_bond_dim: int = 1
        self.peak_mps_entries: int = 1
        self.svd_attempted: int = 0
        self.svd_applied: int = 0
        self.svd_skipped: int = 0
        self.max_rel_err: float = 0.0
        self.events: list[CutCompressionEvent] = []
        self._op_counter: int = 0

    def _update_stats(self) -> None:
        entries = 0
        max_b = 1
        for core in self.cores:
            for mat in core:
                r = len(mat)
                c = len(mat[0]) if r else 0
                if r > max_b:
                    max_b = r
                if c > max_b:
                    max_b = c
                entries += r * c
        if max_b > self.peak_bond_dim:
            self.peak_bond_dim = max_b
        if entries > self.peak_mps_entries:
            self.peak_mps_entries = entries

    def _renormalize_core(self, pos: int) -> None:
        core = self.cores[pos]
        sq = 0.0
        for mat in core:
            for row in mat:
                for x in row:
                    sq += x * x
        if sq <= 0.0:
            self.is_zero = True
            self.scalar = 0.0
            return
        norm = math.sqrt(sq)
        if norm > 1e6 or norm < 1e-6:
            inv = 1.0 / norm
            for mat in core:
                for row in mat:
                    for j in range(len(row)):
                        row[j] *= inv
            self.log_scale += math.log(norm)

    def scale(self, val: float) -> None:
        if self.is_zero or val == 0.0:
            self.is_zero = True
            self.scalar = 0.0
            return
        if self.cores:
            for mat in self.cores[0]:
                for row in mat:
                    for j in range(len(row)):
                        row[j] *= val
            self._renormalize_core(0)
        else:
            self.scalar *= val
            if abs(self.scalar) > 1e6 or (0.0 < abs(self.scalar) < 1e-6):
                mag = abs(self.scalar)
                self.log_scale += math.log(mag)
                self.scalar = 1.0 if self.scalar > 0 else -1.0

    def append_site(self, var: int, domain: Sequence[Any], weights: Sequence[float]) -> None:
        """Append a new rank-1 site on the right of the MPS chain."""
        if self.is_zero:
            return
        dom = tuple(domain)
        if not self.cores:
            core = [[[self.scalar * float(w)]] for w in weights]
            self.scalar = 1.0
        else:
            core = [[[float(w)]] for w in weights]
        self.sites.append(var)
        self.domains.append(dom)
        self.cores.append(core)
        self._renormalize_core(len(self.cores) - 1)
        self._update_stats()

    def apply_unary(self, var: int, val_weights: Mapping[Any, float]) -> None:
        """Multiply an existing site in-place by a 1-variable factor (zero bond growth)."""
        if self.is_zero:
            return
        pos = self.sites.index(var)
        dom = self.domains[pos]
        core = self.cores[pos]
        for d_idx, v in enumerate(dom):
            w = val_weights.get(v, 0.0)
            mat = core[d_idx]
            if w == 0.0:
                for row in mat:
                    for j in range(len(row)):
                        row[j] = 0.0
            elif w != 1.0:
                for row in mat:
                    for j in range(len(row)):
                        row[j] *= w
        self._renormalize_core(pos)

    def _split_into_two_cores(
        self,
        mat: list[list[float]],
        chi_l: int,
        d_left: int,
        d_right: int,
        chi_r: int,
    ) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
        """Split a `(chi_l * d_left) x (d_right * chi_r)` matrix into two MPS cores."""
        self._op_counter += 1
        L, R, full_rk, ret_rk, rel_err, skipped = _svd_split_matrix(
            mat,
            eps=self.eps,
            max_bond=self.max_bond,
            frac_bits=self.frac_bits,
            mod_bits=self.mod_bits,
            min_compression_ratio=self.min_compression_ratio,
        )
        m_dim = chi_l * d_left
        n_dim = d_right * chi_r
        if skipped:
            self.svd_skipped += 1
            if min(m_dim, n_dim) >= 2:
                self.events.append(
                    CutCompressionEvent(
                        step_index=self._op_counter,
                        frontier_states=ret_rk,
                        matrix_shape=(m_dim, n_dim),
                        cut_rank=full_rk,
                        theorem_2_1_min_rank=float(full_rk),
                        retained_rank=ret_rk,
                        relative_frobenius_error=0.0,
                        action="skipped_incompressible",
                    )
                )
        else:
            self.svd_attempted += 1
            if ret_rk < full_rk:
                self.svd_applied += 1
            if rel_err > self.max_rel_err:
                self.max_rel_err = rel_err
            self.events.append(
                CutCompressionEvent(
                    step_index=self._op_counter,
                    frontier_states=ret_rk,
                    matrix_shape=(m_dim, n_dim),
                    cut_rank=full_rk,
                    theorem_2_1_min_rank=float(ret_rk),
                    retained_rank=ret_rk,
                    relative_frobenius_error=rel_err,
                    action="svd_truncated",
                )
            )

        # Reshape L (chi_l * d_left, ret_rk) -> core_left[d_l][a][b]
        core_left: list[list[list[float]]] = [
            [[L[a * d_left + dl][b] for b in range(ret_rk)] for a in range(chi_l)]
            for dl in range(d_left)
        ]
        # Reshape R (ret_rk, d_right * chi_r) -> core_right[d_r][b][c]
        core_right: list[list[list[float]]] = [
            [[R[b][dr * chi_r + c] for c in range(chi_r)] for b in range(ret_rk)]
            for dr in range(d_right)
        ]
        return core_left, core_right

    def swap_adjacent(self, pos: int) -> None:
        """Swap site `pos` and site `pos + 1` via exact 2-site contraction + SVD split."""
        if self.is_zero:
            return
        c0 = self.cores[pos]
        c1 = self.cores[pos + 1]
        d0 = len(c0)
        d1 = len(c1)
        chi_l = len(c0[0])
        chi_r = len(c1[0][0])

        # Contract T[i0][i1] = c0[i0] @ c1[i1], then transpose physical axes (i1, i0)
        # into matrix of shape (chi_l * d1) x (d0 * chi_r)
        mat = [[0.0] * (d0 * chi_r) for _ in range(chi_l * d1)]
        for i0 in range(d0):
            m0 = c0[i0]
            for i1 in range(d1):
                prod = _mat_mul(m0, c1[i1])
                for a in range(chi_l):
                    row_out = mat[a * d1 + i1]
                    pa = prod[a]
                    base_col = i0 * chi_r
                    for c in range(chi_r):
                        row_out[base_col + c] = pa[c]

        new_left, new_right = self._split_into_two_cores(mat, chi_l, d1, d0, chi_r)
        self.sites[pos], self.sites[pos + 1] = self.sites[pos + 1], self.sites[pos]
        self.domains[pos], self.domains[pos + 1] = self.domains[pos + 1], self.domains[pos]
        self.cores[pos] = new_left
        self.cores[pos + 1] = new_right
        self._renormalize_core(pos)
        self._renormalize_core(pos + 1)
        self._update_stats()

    def _bring_contiguous(self, target_vars: Sequence[int]) -> int:
        """Move `target_vars` into a contiguous block using adjacent swaps; return start pos."""
        positions = sorted(self.sites.index(v) for v in target_vars)
        if len(positions) <= 1:
            return positions[0]
        # Pull all sites toward the median position to minimize total swap count
        mid_idx = len(positions) // 2
        anchor = positions[mid_idx]
        # Pull sites left of anchor rightward to anchor-1, anchor-2, ...
        dest = anchor - 1
        for k in range(mid_idx - 1, -1, -1):
            cur = positions[k]
            while cur < dest:
                self.swap_adjacent(cur)
                cur += 1
            dest -= 1
        start_pos = dest + 1
        # Pull sites right of anchor leftward to anchor+1, anchor+2, ...
        dest = anchor + 1
        for k in range(mid_idx + 1, len(positions)):
            cur = positions[k]
            while cur > dest:
                self.swap_adjacent(cur - 1)
                cur -= 1
            dest += 1
        return start_pos

    def apply_factor(self, factor: Factor[float]) -> None:
        """Apply a multi-variable sparse factor directly onto the MPS chain."""
        if self.is_zero:
            return
        if factor.is_zero:
            self.is_zero = True
            self.scalar = 0.0
            return
        if not factor.scope:
            self.scale(factor.entries.get((), 0.0))
            return
        if len(factor.scope) == 1:
            v = factor.scope[0]
            self.apply_unary(v, {k[0]: w for k, w in factor.entries.items()})
            return

        start = self._bring_contiguous(factor.scope)
        k = len(factor.scope)
        block_vars = self.sites[start : start + k]
        # Map block index -> factor.scope index
        scope_pos = [factor.scope.index(v) for v in block_vars]
        # Re-index factor entries into block site order
        doms = self.domains[start : start + k]
        val_to_idx = [{val: idx for idx, val in enumerate(d)} for d in doms]
        block_weights: dict[tuple[int, ...], float] = {}
        for fkey, fw in factor.entries.items():
            idxs: list[int] = []
            ok = True
            for b_i in range(k):
                v_idx = val_to_idx[b_i].get(fkey[scope_pos[b_i]])
                if v_idx is None:
                    ok = False
                    break
                idxs.append(v_idx)
            if ok:
                t_idx = tuple(idxs)
                block_weights[t_idx] = block_weights.get(t_idx, 0.0) + fw

        if not block_weights:
            self.is_zero = True
            self.scalar = 0.0
            return

        chi_l = len(self.cores[start][0])
        chi_r = len(self.cores[start + k - 1][0][0])
        d_sizes = [len(d) for d in doms]

        # Contract only nonzero factor entries for the k-site block
        # tensor_flat[(a, i_0, ..., i_{k-1}, c)] -> float
        # Represented recursively as left-to-right SVD splits!
        # First compute matrix of shape (chi_l * prod(d_sizes)) x chi_r
        block_mats: dict[tuple[int, ...], list[list[float]]] = {}
        for idxs, fw in block_weights.items():
            acc = self.cores[start][idxs[0]]
            for s in range(1, k):
                acc = _mat_mul(acc, self.cores[start + s][idxs[s]])
            if fw != 1.0:
                acc = [[x * fw for x in row] for row in acc]
            block_mats[idxs] = acc

        # Sweep left-to-right decomposing k sites via k-1 SVD splits
        # Maintain current tensor T[left_bond, i_s, i_{s+1}, ..., i_{k-1}, chi_r]
        cur_chi_l = chi_l
        # Flat dict: (i_s, ..., i_{k-1}) -> cur_chi_l x chi_r matrix
        cur_mats = block_mats
        new_cores: list[list[list[list[float]]]] = []

        for s in range(k - 1):
            d_cur = d_sizes[s]
            tail_dims = d_sizes[s + 1 :]
            tail_prod = math.prod(tail_dims)
            # Compute strides for tail tuple
            strides = [1] * len(tail_dims)
            for j in range(len(tail_dims) - 2, -1, -1):
                strides[j] = strides[j + 1] * tail_dims[j + 1]

            # Build matrix of shape (cur_chi_l * d_cur) x (tail_prod * chi_r)
            m_rows = cur_chi_l * d_cur
            n_cols = tail_prod * chi_r
            mat = [[0.0] * n_cols for _ in range(m_rows)]
            for idxs, sub_m in cur_mats.items():
                i_head = idxs[0]
                tail_off = 0
                for t_val, st in zip(idxs[1:], strides):
                    tail_off += t_val * st
                base_col = tail_off * chi_r
                for a in range(cur_chi_l):
                    row_out = mat[a * d_cur + i_head]
                    sa = sub_m[a]
                    for c in range(chi_r):
                        row_out[base_col + c] = sa[c]

            self._op_counter += 1
            L, R, full_rk, ret_rk, rel_err, skipped = _svd_split_matrix(
                mat,
                eps=self.eps,
                max_bond=self.max_bond,
                frac_bits=self.frac_bits,
                mod_bits=self.mod_bits,
                min_compression_ratio=self.min_compression_ratio,
            )
            if skipped:
                self.svd_skipped += 1
            else:
                self.svd_attempted += 1
                if ret_rk < full_rk:
                    self.svd_applied += 1
                if rel_err > self.max_rel_err:
                    self.max_rel_err = rel_err
                self.events.append(
                    CutCompressionEvent(
                        step_index=self._op_counter,
                        frontier_states=ret_rk,
                        matrix_shape=(m_rows, n_cols),
                        cut_rank=full_rk,
                        theorem_2_1_min_rank=float(ret_rk),
                        retained_rank=ret_rk,
                        relative_frobenius_error=rel_err,
                        action="svd_truncated",
                    )
                )

            core_s = [
                [[L[a * d_cur + di][b] for b in range(ret_rk)] for a in range(cur_chi_l)]
                for di in range(d_cur)
            ]
            new_cores.append(core_s)

            # Reconstruct cur_mats for remaining tail indices from R (ret_rk x tail_prod * chi_r)
            next_mats: dict[tuple[int, ...], list[list[float]]] = {}
            for tail_tuple in product(*(range(td) for td in tail_dims)):
                tail_off = 0
                for t_val, st in zip(tail_tuple, strides):
                    tail_off += t_val * st
                base_col = tail_off * chi_r
                sub = [[R[b][base_col + c] for c in range(chi_r)] for b in range(ret_rk)]
                if any(x != 0.0 for row in sub for x in row):
                    next_mats[tail_tuple] = sub
            cur_mats = next_mats
            cur_chi_l = ret_rk

        # Final core s = k - 1
        d_last = d_sizes[-1]
        zero_mat = [[0.0] * chi_r for _ in range(cur_chi_l)]
        last_core = [cur_mats.get((di,), [list(r) for r in zero_mat]) for di in range(d_last)]
        new_cores.append(last_core)

        for s in range(k):
            self.cores[start + s] = new_cores[s]
            self._renormalize_core(start + s)
        self._update_stats()

    def sum_out(self, var: int) -> None:
        """Analytically marginalize (sum out) variable `var` from the MPS with zero error."""
        if self.is_zero:
            return
        pos = self.sites.index(var)
        core = self.cores[pos]
        chi_l = len(core[0])
        chi_r = len(core[0][0])
        summed = [[0.0] * chi_r for _ in range(chi_l)]
        for mat in core:
            for a in range(chi_l):
                sa = summed[a]
                ma = mat[a]
                for b in range(chi_r):
                    sa[b] += ma[b]

        self.sites.pop(pos)
        self.domains.pop(pos)
        self.cores.pop(pos)

        if not self.cores:
            val = summed[0][0]
            if val == 0.0:
                self.is_zero = True
                self.scalar = 0.0
            else:
                self.scalar *= val
                mag = abs(self.scalar)
                if mag > 1e6 or mag < 1e-6:
                    self.log_scale += math.log(mag)
                    self.scalar = 1.0 if self.scalar > 0 else -1.0
        elif pos > 0:
            left_core = self.cores[pos - 1]
            self.cores[pos - 1] = [_mat_mul(m, summed) for m in left_core]
            self._renormalize_core(pos - 1)
        else:
            right_core = self.cores[0]
            self.cores[0] = [_mat_mul(summed, m) for m in right_core]
            self._renormalize_core(0)
        self._update_stats()

    def scalar_result(self) -> tuple[float, float | None]:
        """Return `(value, log_abs_value)` after all sites have been summed out."""
        if self.is_zero or self.scalar == 0.0:
            return 0.0, None
        if self.sites:
            raise RuntimeError("MPS still has open sites; sum out all variables first")
        log_abs = self.log_scale + math.log(abs(self.scalar))
        sign = 1.0 if self.scalar > 0 else -1.0
        if log_abs > 700.0:
            return sign * float("inf"), log_abs
        if log_abs < -740.0:
            return 0.0, log_abs
        return sign * math.exp(log_abs), log_abs

    def to_dense_dict(self) -> dict[tuple[Any, ...], float]:
        """Materialize remaining open sites (e.g., output variables) as a dense dict."""
        if self.is_zero:
            return {}
        if not self.sites:
            v, _ = self.scalar_result()
            return {(): v} if v != 0.0 else {}
        scale_f = math.exp(self.log_scale) if -700.0 < self.log_scale < 700.0 else 1.0
        out: dict[tuple[Any, ...], float] = {}
        k = len(self.sites)
        for combo in product(*(range(len(d)) for d in self.domains)):
            acc = self.cores[0][combo[0]]
            for s in range(1, k):
                acc = _mat_mul(acc, self.cores[s][combo[s]])
            val = acc[0][0] * scale_f
            if val != 0.0:
                key = tuple(self.domains[s][combo[s]] for s in range(k))
                out[key] = val
        return out


# ---------------------------------------------------------------------------
# Factor Extraction Helper Shared by MPS & Rao-Blackwellized Inference
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FactorModel:
    traced: TracedProgram
    choice_nids: tuple[int, ...]
    var_names: dict[int, str]
    name_to_nid: dict[str, int]
    domains: dict[int, tuple[Any, ...]]
    # Distinct domain values with merged prior weights
    unary_prior: dict[int, dict[Any, Fraction]]
    prior_total: Fraction
    const_factor: TreeFactorSpec
    unary_specs: dict[int, TreeFactorSpec]
    multi_specs: tuple[TreeFactorSpec, ...]
    output_scope: tuple[int, ...]
    output_nodes: tuple[Node, ...]
    max_factor_arity: int


def _extract_factor_model(prog: TracedProgram, *, keep_output: bool = False) -> _FactorModel:
    choice_nids_list: list[int] = []
    var_names: dict[int, str] = {}
    name_to_nid: dict[str, int] = {}
    domains: dict[int, tuple[Any, ...]] = {}
    unary_prior: dict[int, dict[Any, Fraction]] = {}
    prior_total = Fraction(1)

    for node in prog.nodes:
        if node.op == "DECIDE":
            raise TypeError("Approximate/hybrid inference does not support decide().")
        if node.op != "CHOOSE":
            continue
        name = node.name or f"choice_{len(choice_nids_list)}"
        if name in name_to_nid:
            raise ValueError(f"Duplicate variable name {name!r}.")
        dom, wts = node.data
        choice_nids_list.append(node.nid)
        var_names[node.nid] = name
        name_to_nid[name] = node.nid
        distinct: dict[Any, Fraction] = {}
        if wts is None:
            for v in dom:
                distinct[v] = distinct.get(v, Fraction(0)) + Fraction(1)
        else:
            for v, w in zip(dom, wts):
                if isinstance(w, Poly):
                    raise TypeError("Approximate/hybrid inference does not support polynomial weights.")
                fw = Fraction(str(w)) if isinstance(w, float) else Fraction(w)
                if fw != 0:
                    distinct[v] = distinct.get(v, Fraction(0)) + fw
        domains[node.nid] = tuple(distinct.keys())
        unary_prior[node.nid] = distinct
        prior_total *= sum(distinct.values(), Fraction(0))

    req_roots: dict[tuple[int, ...], list[int]] = {}
    wt_roots: dict[tuple[int, ...], list[int]] = {}
    for r in prog.requires:
        sc, _, _, has_poly = _cone_info(prog.nodes, r)
        if has_poly:
            raise TypeError("Approximate/hybrid inference does not support polynomial weights.")
        req_roots.setdefault(sc, []).append(r)
    for w in prog.weights:
        sc, _, _, has_poly = _cone_info(prog.nodes, w, is_weight=True)
        if has_poly:
            raise TypeError("Approximate/hybrid inference does not support polynomial weights.")
        wt_roots.setdefault(sc, []).append(w)

    def _make_spec(sc: tuple[int, ...]) -> TreeFactorSpec:
        rr = tuple(req_roots.get(sc, ()))
        wr = tuple(wt_roots.get(sc, ()))
        r_checks = tuple((r, tuple(dependency_order(prog.nodes, [r]))) for r in rr)
        w_nodes = tuple(dependency_order(prog.nodes, wr)) if wr else ()
        return TreeFactorSpec(scope=sc, req_checks=r_checks, wt_nodes=w_nodes, wt_roots=wr)

    all_scopes = set(req_roots) | set(wt_roots)
    const_factor = _make_spec(())
    unary_specs: dict[int, TreeFactorSpec] = {}
    multi_specs: list[TreeFactorSpec] = []
    max_arity = 0
    for sc in sorted(all_scopes):
        if len(sc) == 0:
            continue
        spec = _make_spec(sc)
        if len(sc) == 1:
            unary_specs[sc[0]] = spec
        else:
            multi_specs.append(spec)
            if len(sc) > max_arity:
                max_arity = len(sc)

    output_scope: tuple[int, ...] = ()
    output_nodes: tuple[Node, ...] = ()
    if keep_output and prog.output_nid is not None:
        output_scope, _, _, _ = _cone_info(prog.nodes, prog.output_nid)
        output_nodes = tuple(dependency_order(prog.nodes, [prog.output_nid]))

    return _FactorModel(
        traced=prog,
        choice_nids=tuple(choice_nids_list),
        var_names=var_names,
        name_to_nid=name_to_nid,
        domains=domains,
        unary_prior=unary_prior,
        prior_total=prior_total,
        const_factor=const_factor,
        unary_specs=unary_specs,
        multi_specs=tuple(multi_specs),
        output_scope=output_scope,
        output_nodes=output_nodes,
        max_factor_arity=max_arity,
    )


def _eval_spec_on_env(spec: TreeFactorSpec, env: dict[int, Any]) -> float:
    for r_nid, r_nodes in spec.req_checks:
        for nd in r_nodes:
            if nd.nid not in env:
                if nd.op == "CONST":
                    env[nd.nid] = nd.data
                else:
                    env[nd.nid] = _eval_op(nd, [env[a] for a in nd.args])
        if not env[r_nid]:
            return 0.0
    if not spec.wt_roots:
        return 1.0
    for nd in spec.wt_nodes:
        if nd.nid not in env:
            if nd.op == "CONST":
                env[nd.nid] = nd.data
            else:
                env[nd.nid] = _eval_op(nd, [env[a] for a in nd.args])
    w = 1.0
    for w_nid in spec.wt_roots:
        w *= float(env[w_nid])
        if w == 0.0:
            return 0.0
    return w


def _materialize_spec_float(
    spec: TreeFactorSpec,
    domains: Mapping[int, Sequence[Any]],
    fixed: Mapping[int, Any] | None = None,
) -> Factor[float]:
    """Evaluate a `TreeFactorSpec` into a sparse float `Factor`, optionally restricting `fixed` vars."""
    free_scope = tuple(v for v in spec.scope if fixed is None or v not in fixed)
    if not free_scope:
        env = dict(fixed) if fixed else {}
        w = _eval_spec_on_env(spec, env)
        return Factor((), {(): w}) if w != 0.0 else Factor.zero()

    dom_lists = [domains[v] for v in free_scope]
    entries: dict[tuple[Any, ...], float] = {}
    base_env = dict(fixed) if fixed else {}
    for vals in product(*dom_lists):
        env = dict(base_env)
        for v, val in zip(free_scope, vals):
            env[v] = val
        w = _eval_spec_on_env(spec, env)
        if w != 0.0:
            entries[vals] = w
    return Factor(free_scope, entries)


def _run_mps_core(
    prog: Program,
    *,
    keep_output: bool,
    eps: float = 0.05,
    max_bond: int | None = 16,
    frac_bits: int = 0,
    mod_bits: int = 64,
    min_compression_ratio: float = 0.85,
    max_factor_arity: int = 8,
    max_factor_states: int = 4096,
    strict_mps: bool = False,
    query: str = "mps",
) -> tuple[MPSResult, _FactorModel, MPSState | None]:
    t0 = time.perf_counter()
    traced = trace(prog)
    fm = _extract_factor_model(traced, keep_output=keep_output)

    # Check if factor arities / table sizes fit local MPS contraction
    can_mps = fm.max_factor_arity <= max_factor_arity
    if can_mps:
        for spec in fm.multi_specs:
            if math.prod(len(fm.domains[v]) for v in spec.scope) > max_factor_states:
                can_mps = False
                break
    if keep_output and can_mps:
        if len(fm.output_scope) > max_factor_arity:
            can_mps = False
        elif math.prod((len(fm.domains[v]) for v in fm.output_scope), start=1) > max_factor_states:
            can_mps = False

    if not can_mps:
        if strict_mps:
            raise ValueError(
                f"Model has factor arity {fm.max_factor_arity} exceeding max_factor_arity={max_factor_arity} "
                f"or table size > {max_factor_states}; pass strict_mps=False to allow SVD-frontier fallback."
            )
        compiled = compile_program(traced, keep_output=keep_output)
        frontier, rep = run_approx_forward(
            compiled,
            eps=eps,
            frac_bits=frac_bits,
            mod_bits=mod_bits,
            max_rank=max_bond,
            min_compression_ratio=min_compression_ratio,
            query=query,
        )
        dt = time.perf_counter() - t0
        if keep_output:
            const_vals = {n.nid: n.data for n in compiled.nodes if n.op == "CONST"}
            raw_out: dict[Any, float] = {}
            out_is_const = compiled.output_nid in const_vals
            const_out = const_vals[compiled.output_nid] if out_is_const else None
            for k, w in frontier.items():
                if w != 0.0:
                    v = const_out if out_is_const else k[0]
                    raw_out[v] = raw_out.get(v, 0.0) + w
            tot = sum(raw_out.values())
            val: float | dict[Any, float] = {k: v / tot for k, v in raw_out.items()} if tot != 0.0 else {}
            log_val = None
        else:
            val = float(frontier.get((), 0.0))
            log_val = math.log(abs(val)) if val != 0.0 else None
        return (
            MPSResult(
                value=val,
                log_value=log_val,
                max_bond=max_bond,
                peak_bond_dim=rep.peak_frontier_states,
                peak_mps_entries=rep.peak_frontier_states,
                eps=eps,
                svd_attempted=rep.svd_attempted,
                svd_applied=rep.svd_applied,
                svd_skipped_by_theorem_2_1=rep.svd_skipped_by_theorem_2_1,
                max_relative_frobenius_error=rep.max_relative_frobenius_error,
                events=rep.events,
                execution_time_s=dt,
                method="svd_frontier_fallback",
            ),
            fm,
            None,
        )

    # Order variables to minimize factor span / MPS entanglement
    n_vars = len(fm.choice_nids)
    if n_vars >= 2 and fm.multi_specs:
        weighted_edges = [(sp.scope, 1.0) for sp in fm.multi_specs]
        if keep_output and len(fm.output_scope) >= 2:
            weighted_edges.append((fm.output_scope, 1.0))
        node_weights = {nid: math.log2(max(2, len(fm.domains[nid]))) for nid in fm.choice_nids}
        var_order = list(greedy_frontier_order(fm.choice_nids, weighted_edges, node_weights=node_weights))
    else:
        var_order = list(fm.choice_nids)

    pos_of = {v: i for i, v in enumerate(var_order)}
    keep_open: set[int] = set(fm.output_scope) if keep_output else set()

    # Schedule each multi-factor when its last variable in `var_order` arrives
    factors_at: dict[int, list[TreeFactorSpec]] = {i: [] for i in range(n_vars)}
    last_use: dict[int, int] = {v: pos_of[v] for v in var_order}
    for sp in fm.multi_specs:
        trigger = max(pos_of[v] for v in sp.scope)
        factors_at[trigger].append(sp)
        for v in sp.scope:
            if trigger > last_use[v]:
                last_use[v] = trigger

    mps = MPSState(
        eps=eps,
        max_bond=max_bond,
        frac_bits=frac_bits,
        mod_bits=mod_bits,
        min_compression_ratio=min_compression_ratio,
    )

    # Apply 0-arity constant requires/weights first
    c_w = _eval_spec_on_env(fm.const_factor, {})
    mps.scale(c_w)

    # Evaluate unary specs upfront and merge with choice priors
    unary_tables: dict[int, list[float]] = {}
    for v in var_order:
        dom = fm.domains[v]
        pri = fm.unary_prior[v]
        uspec = fm.unary_specs.get(v)
        wts: list[float] = []
        for val in dom:
            w = float(pri[val])
            if w != 0.0 and uspec is not None:
                w *= _eval_spec_on_env(uspec, {v: val})
            wts.append(w)
        unary_tables[v] = wts

    for step_i, v in enumerate(var_order):
        if mps.is_zero:
            break
        mps.append_site(v, fm.domains[v], unary_tables[v])
        for sp in factors_at[step_i]:
            if mps.is_zero:
                break
            fac = _materialize_spec_float(sp, fm.domains)
            mps.apply_factor(fac)
        # Immediately sum out every live site whose last factor has been applied
        for live_v in list(mps.sites):
            if live_v not in keep_open and last_use[live_v] <= step_i:
                mps.sum_out(live_v)

    dt = time.perf_counter() - t0
    if keep_output:
        if mps.is_zero:
            out_dist: dict[Any, float] = {}
        else:
            dense = mps.to_dense_dict()
            out_raw: dict[Any, float] = {}
            site_order = tuple(mps.sites)
            for state_key, mass in dense.items():
                env = {v: val for v, val in zip(site_order, state_key)}
                for nd in fm.output_nodes:
                    if nd.nid not in env:
                        if nd.op == "CONST":
                            env[nd.nid] = nd.data
                        else:
                            env[nd.nid] = _eval_op(nd, [env[a] for a in nd.args])
                assert traced.output_nid is not None
                oval = env[traced.output_nid]
                out_raw[oval] = out_raw.get(oval, 0.0) + mass
            tot = sum(out_raw.values())
            out_dist = {k: v / tot for k, v in out_raw.items()} if tot != 0.0 else {}
        res_val: float | dict[Any, float] = out_dist
        log_val = None
    else:
        res_val, log_val = mps.scalar_result()

    res = MPSResult(
        value=res_val,
        log_value=log_val,
        max_bond=max_bond,
        peak_bond_dim=mps.peak_bond_dim,
        peak_mps_entries=mps.peak_mps_entries,
        eps=eps,
        svd_attempted=mps.svd_attempted,
        svd_applied=mps.svd_applied,
        svd_skipped_by_theorem_2_1=mps.svd_skipped,
        max_relative_frobenius_error=mps.max_rel_err,
        events=tuple(mps.events),
        execution_time_s=dt,
        method="mps",
    )
    return res, fm, mps


def mps_count(
    prog: Program,
    *,
    eps: float = 0.05,
    max_bond: int | None = 16,
    frac_bits: int = 0,
    mod_bits: int = 64,
    min_compression_ratio: float = 0.85,
    max_factor_arity: int = 8,
    strict_mps: bool = False,
) -> MPSResult:
    """Opt-in MPS / CT-bMPS approximate model count gated by ATG Theorem 2.1."""
    res, _, _ = _run_mps_core(
        prog,
        keep_output=False,
        eps=eps,
        max_bond=max_bond,
        frac_bits=frac_bits,
        mod_bits=mod_bits,
        min_compression_ratio=min_compression_ratio,
        max_factor_arity=max_factor_arity,
        strict_mps=strict_mps,
        query="mps_count",
    )
    return res


def mps_prob(
    prog: Program,
    *,
    eps: float = 0.05,
    max_bond: int | None = 16,
    frac_bits: int = 0,
    mod_bits: int = 64,
    min_compression_ratio: float = 0.85,
    max_factor_arity: int = 8,
    strict_mps: bool = False,
) -> MPSResult:
    """Opt-in MPS / CT-bMPS approximate constraint-satisfaction probability."""
    res, fm, _ = _run_mps_core(
        prog,
        keep_output=False,
        eps=eps,
        max_bond=max_bond,
        frac_bits=frac_bits,
        mod_bits=mod_bits,
        min_compression_ratio=min_compression_ratio,
        max_factor_arity=max_factor_arity,
        strict_mps=strict_mps,
        query="mps_prob",
    )
    prior_f = float(fm.prior_total)
    log_prior = math.log(prior_f) if prior_f > 0.0 else 0.0
    if res.log_value is not None and prior_f > 0.0:
        log_p = res.log_value - log_prior
        p_val = math.exp(log_p) if log_p > -740.0 else 0.0
        if isinstance(res.value, float) and res.value < 0:
            p_val = -p_val
    else:
        p_val = (float(res.value) / prior_f) if prior_f > 0.0 else 0.0
        log_p = math.log(abs(p_val)) if p_val != 0.0 else None
    return MPSResult(
        value=p_val,
        log_value=log_p,
        max_bond=res.max_bond,
        peak_bond_dim=res.peak_bond_dim,
        peak_mps_entries=res.peak_mps_entries,
        eps=res.eps,
        svd_attempted=res.svd_attempted,
        svd_applied=res.svd_applied,
        svd_skipped_by_theorem_2_1=res.svd_skipped_by_theorem_2_1,
        max_relative_frobenius_error=res.max_relative_frobenius_error,
        events=res.events,
        execution_time_s=res.execution_time_s,
        method=res.method,
    )


def mps_dist(
    prog: Program,
    *,
    eps: float = 0.05,
    max_bond: int | None = 16,
    frac_bits: int = 0,
    mod_bits: int = 64,
    min_compression_ratio: float = 0.85,
    max_factor_arity: int = 8,
    strict_mps: bool = False,
) -> MPSResult:
    """Opt-in MPS / CT-bMPS approximate output distribution."""
    traced = trace(prog)
    if traced.output_nid is None:
        raise ValueError("mps_dist() requires the program to return a value.")
    res, _, _ = _run_mps_core(
        traced,
        keep_output=True,
        eps=eps,
        max_bond=max_bond,
        frac_bits=frac_bits,
        mod_bits=mod_bits,
        min_compression_ratio=min_compression_ratio,
        max_factor_arity=max_factor_arity,
        strict_mps=strict_mps,
        query="mps_dist",
    )
    return res


# ---------------------------------------------------------------------------
# 2. Rao-Blackwellized Hybrid Inference (Exact Cutset + IS / SMC / Gibbs)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CutsetPartition:
    """Decomposition of variables into sampled loop cutset `C` and exact sub-problem `R`."""

    sampled_vars: tuple[str, ...]
    exact_vars: tuple[str, ...]
    sampled_nids: tuple[int, ...]
    exact_nids: tuple[int, ...]
    original_treewidth: int
    residual_treewidth: int
    residual_decomposition: TreeDecomposition | None


@dataclass(frozen=True)
class HybridInferenceResult:
    """Result & diagnostics from Rao-Blackwellized importance sampling, SMC, or collapsed Gibbs."""

    method: str
    count_estimate: float | None
    prob_estimate: float | None
    std_error: float | None
    ci_95: tuple[float, float] | None
    ess: float
    num_samples: int
    num_nonzero_particles: int
    marginals: dict[str, dict[Any, float]]
    dist: dict[Any, float] | None
    samples: tuple[Any, ...]
    cutset: CutsetPartition
    execution_time_s: float


def select_exact_cutset(
    prog: Program,
    *,
    max_exact_treewidth: int = 4,
    sample_vars: Sequence[str] | None = None,
    keep_output: bool = False,
) -> CutsetPartition:
    """Partition variables into a minimal sampled cutset `C` and exact low-treewidth `R`.

    Iteratively moves high-connectivity variables from `R` to `C` until
    `min_fill_decomposition(R)` has `treewidth <= max_exact_treewidth`.
    When the model already has `treewidth <= max_exact_treewidth`, `C` is empty
    and hybrid inference collapses analytically with zero variance!
    """
    if max_exact_treewidth < 0:
        raise ValueError("max_exact_treewidth must be >= 0")
    traced = trace(prog)
    fm = _extract_factor_model(traced, keep_output=keep_output)

    all_nids = list(fm.choice_nids)
    hyperedges: list[tuple[int, ...]] = [sp.scope for sp in fm.multi_specs]
    if keep_output and len(fm.output_scope) >= 2:
        hyperedges.append(fm.output_scope)

    orig_decomp = min_fill_decomposition(all_nids, hyperedges) if all_nids else None
    orig_tw = orig_decomp.width if orig_decomp is not None else 0

    if sample_vars is not None:
        sampled_set: set[int] = set()
        sampled_nids: list[int] = []
        for name in sample_vars:
            if name not in fm.name_to_nid:
                raise KeyError(f"Unknown variable {name!r} in sample_vars")
            nid = fm.name_to_nid[name]
            if nid not in sampled_set:
                sampled_set.add(nid)
                sampled_nids.append(nid)
        exact_nids = [v for v in all_nids if v not in sampled_set]
        res_edges = [
            tuple(v for v in e if v not in sampled_set)
            for e in hyperedges
        ]
        res_edges = [e for e in res_edges if len(e) >= 2]
        res_decomp = min_fill_decomposition(exact_nids, res_edges) if exact_nids else None
        res_tw = res_decomp.width if res_decomp is not None else 0
        return CutsetPartition(
            sampled_vars=tuple(fm.var_names[v] for v in sampled_nids),
            exact_vars=tuple(fm.var_names[v] for v in exact_nids),
            sampled_nids=tuple(sampled_nids),
            exact_nids=tuple(exact_nids),
            original_treewidth=orig_tw,
            residual_treewidth=res_tw,
            residual_decomposition=res_decomp,
        )

    sampled_set = set()
    sampled_nids = []
    exact_nids = list(all_nids)
    cur_edges = list(hyperedges)
    cur_decomp = orig_decomp

    while cur_decomp is not None and cur_decomp.width > max_exact_treewidth and exact_nids:
        # Target variables inside the widest bags of the current tree decomposition
        max_bag_sz = max(len(b) for b in cur_decomp.bags)
        bag_freq: dict[int, int] = {}
        for bag in cur_decomp.bags:
            weight = 3 if len(bag) == max_bag_sz else 1
            for v in bag:
                bag_freq[v] = bag_freq.get(v, 0) + weight

        deg: dict[int, set[int]] = {v: set() for v in exact_nids}
        for e in cur_edges:
            for u in e:
                deg[u].update(w for w in e if w != u)

        # Pick variable maximizing (bag_freq, primal degree, -domain_size)
        # Preferring smaller domains in C lowers Monte Carlo variance!
        best_v = max(
            exact_nids,
            key=lambda v: (bag_freq.get(v, 0), len(deg[v]), -len(fm.domains[v]), -v),
        )
        sampled_set.add(best_v)
        sampled_nids.append(best_v)
        exact_nids.remove(best_v)
        cur_edges = [
            tuple(v for v in e if v not in sampled_set)
            for e in cur_edges
        ]
        cur_edges = [e for e in cur_edges if len(e) >= 2]
        cur_decomp = min_fill_decomposition(exact_nids, cur_edges) if exact_nids else None

    res_tw = cur_decomp.width if cur_decomp is not None else 0
    return CutsetPartition(
        sampled_vars=tuple(fm.var_names[v] for v in sampled_nids),
        exact_vars=tuple(fm.var_names[v] for v in exact_nids),
        sampled_nids=tuple(sampled_nids),
        exact_nids=tuple(exact_nids),
        original_treewidth=orig_tw,
        residual_treewidth=res_tw,
        residual_decomposition=cur_decomp,
    )


class _ExactResidualOracle:
    """Fast exact junction-tree / factor oracle over exact variables `R` given cutset `C`."""

    def __init__(self, fm: _FactorModel, cutset: CutsetPartition, *, keep_output: bool = False) -> None:
        self.fm = fm
        self.cutset = cutset
        self.keep_output = keep_output
        self.sem = FloatSemiring()
        self.sampled_set = set(cutset.sampled_nids)
        self.exact_set = set(cutset.exact_nids)

        # Precompute 0-arity constant weight
        self.const_weight = _eval_spec_on_env(fm.const_factor, {})

        # Precompute unary weights for every variable
        self.unary_weights: dict[int, dict[Any, float]] = {}
        for v in fm.choice_nids:
            pri = fm.unary_prior[v]
            uspec = fm.unary_specs.get(v)
            tbl: dict[Any, float] = {}
            for val, pw in pri.items():
                w = float(pw)
                if w != 0.0 and uspec is not None:
                    w *= _eval_spec_on_env(uspec, {v: val})
                if w != 0.0:
                    tbl[val] = w
            self.unary_weights[v] = tbl

        # Partition multi-specs into C-only specs and R-touching specs
        self.c_only_specs: list[TreeFactorSpec] = []
        self.r_specs: list[TreeFactorSpec] = []
        for sp in fm.multi_specs:
            if any(v in self.exact_set for v in sp.scope):
                self.r_specs.append(sp)
            else:
                self.c_only_specs.append(sp)

        # Pre-assign R-specs and exact unary factors to bags in residual_decomposition
        self.decomp = cutset.residual_decomposition
        self.bag_specs: list[list[TreeFactorSpec]] = []
        self.bag_unaries: list[list[int]] = []
        self.var_home_bag: dict[int, int] = {}
        self.output_bag: int | None = None
        if self.decomp is not None:
            n_bags = len(self.decomp.bags)
            self.bag_specs = [[] for _ in range(n_bags)]
            self.bag_unaries = [[] for _ in range(n_bags)]
            bag_sets = [set(b) for b in self.decomp.bags]
            for v in cutset.exact_nids:
                for b_id, bs in enumerate(bag_sets):
                    if v in bs:
                        self.bag_unaries[b_id].append(v)
                        self.var_home_bag[v] = b_id
                        break
            for sp in self.r_specs:
                r_sc = {v for v in sp.scope if v in self.exact_set}
                placed = False
                for b_id, bs in enumerate(bag_sets):
                    if r_sc.issubset(bs):
                        self.bag_specs[b_id].append(sp)
                        placed = True
                        break
                if not placed:
                    raise RuntimeError(f"Residual factor scope {r_sc} not covered by tree decomposition")
            if keep_output and fm.traced.output_nid is not None:
                r_out = {v for v in fm.output_scope if v in self.exact_set}
                if r_out:
                    for b_id, bs in enumerate(bag_sets):
                        if r_out.issubset(bs):
                            self.output_bag = b_id
                            break

        # Precompute static R-only factors (no variables in C) once!
        self._static_r_factors: dict[int, Factor[float]] = {}
        for idx, sp in enumerate(self.r_specs):
            if not any(v in self.sampled_set for v in sp.scope):
                self._static_r_factors[id(sp)] = _materialize_spec_float(sp, fm.domains)

        self._r_unary_factors: dict[int, Factor[float]] = {
            v: Factor((v,), {(val,): w for val, w in self.unary_weights[v].items()})
            for v in cutset.exact_nids
        }

    def eval_c_only_weight(self, c_assign: Mapping[int, Any]) -> float:
        """Evaluate all constant and C-only factor weights (excluding C priors)."""
        w = self.const_weight
        if w == 0.0:
            return 0.0
        for sp in self.c_only_specs:
            w *= _eval_spec_on_env(sp, dict(c_assign))
            if w == 0.0:
                return 0.0
        return w

    def _build_bag_factors(self, c_assign: Mapping[int, Any]) -> list[Factor[float]] | None:
        assert self.decomp is not None
        sem = self.sem
        bag_facs: list[Factor[float]] = []
        for b_id in range(len(self.decomp.bags)):
            flist: list[Factor[float]] = []
            for v in self.bag_unaries[b_id]:
                uf = self._r_unary_factors[v]
                if uf.is_zero:
                    return None
                flist.append(uf)
            for sp in self.bag_specs[b_id]:
                cached = self._static_r_factors.get(id(sp))
                if cached is not None:
                    f = cached
                else:
                    f = _materialize_spec_float(sp, self.fm.domains, fixed=c_assign)
                if f.is_zero:
                    return None
                flist.append(f)
            if not flist:
                bag_facs.append(Factor.one(sem))
            else:
                prod_f = multiply_factors(flist, sem)
                if prod_f.is_zero:
                    return None
                bag_facs.append(prod_f)
        return bag_facs

    def evaluate_residual(
        self,
        c_assign: Mapping[int, Any],
        *,
        need_marginals: bool = False,
        need_output: bool = False,
    ) -> tuple[float, dict[int, dict[Any, float]], dict[Any, float] | None]:
        """Compute exact `(Z_R, exact_R_marginals, exact_output_dist)` conditioned on `c_assign`.

        Note: `Z_R` includes `const_weight`, `C`-only multi-factors, and all `R`
        priors/factors, so `Z(C=c) = prod_{v in C} unary_weight(v=c_v) * Z_R`!
        """
        c_fac_w = self.eval_c_only_weight(c_assign)
        if c_fac_w == 0.0:
            return 0.0, {}, ({} if need_output else None)

        if self.decomp is None or not self.cutset.exact_nids:
            out_d: dict[Any, float] | None = None
            if need_output and self.fm.traced.output_nid is not None:
                env = dict(c_assign)
                for nd in self.fm.output_nodes:
                    if nd.nid not in env:
                        env[nd.nid] = nd.data if nd.op == "CONST" else _eval_op(nd, [env[a] for a in nd.args])
                out_d = {env[self.fm.traced.output_nid]: 1.0}
            return c_fac_w, {}, out_d

        bag_facs = self._build_bag_factors(c_assign)
        if bag_facs is None:
            return 0.0, {}, ({} if need_output else None)

        sem = self.sem
        decomp = self.decomp
        n_bags = len(decomp.bags)
        up_msg: list[Factor[float] | None] = [None] * n_bags
        comp_totals: dict[int, float] = {}

        # Upward Shenoy-Shafer pass (post-order: children before parents)
        children_of = decomp.children
        parents = decomp.parent
        separators = decomp.separators
        post_order = decomp.postorder

        for b in post_order:
            factors_in = [bag_facs[b]]
            for ch in children_of[b]:
                m = up_msg[ch]
                assert m is not None
                factors_in.append(m)
            comb = multiply_factors(factors_in, sem)
            if comb.is_zero:
                return 0.0, {}, ({} if need_output else None)
            p = parents[b]
            if p is None:
                elim_vars = list(comb.scope)
                sc_f = comb.eliminate(elim_vars, sem)
                val = sc_f.scalar_value(sem)
                if val == 0.0:
                    return 0.0, {}, ({} if need_output else None)
                comp_totals[b] = val
            else:
                sep = set(separators[b])
                elim_vars = [v for v in comb.scope if v not in sep]
                msg = comb.eliminate(elim_vars, sem)
                if msg.is_zero:
                    return 0.0, {}, ({} if need_output else None)
                up_msg[b] = msg

        z_r = c_fac_w
        for val in comp_totals.values():
            z_r *= val
        if z_r == 0.0:
            return 0.0, {}, ({} if need_output else None)

        if not need_marginals and not need_output:
            return z_r, {}, None

        # Downward division-free prefix-suffix BP pass for exact marginals & output dist!
        down_msg: list[Factor[float]] = [Factor.one(sem)] * n_bags
        pre_order = list(reversed(post_order))
        for b in pre_order:
            chs = children_of[b]
            if not chs:
                continue
            base = bag_facs[b].multiply(down_msg[b], sem)
            k = len(chs)
            pref: list[Factor[float]] = [Factor.one(sem)] * k
            acc = Factor.one(sem)
            for i in range(k):
                pref[i] = acc
                m = up_msg[chs[i]]
                assert m is not None
                acc = acc.multiply(m, sem)
            suff = Factor.one(sem)
            for i in range(k - 1, -1, -1):
                ch = chs[i]
                sep = set(separators[ch])
                comb = multiply_factors([base, pref[i], suff], sem)
                elim_vars = [v for v in comb.scope if v not in sep]
                down_msg[ch] = comb.eliminate(elim_vars, sem)
                m = up_msg[ch]
                assert m is not None
                suff = suff.multiply(m, sem)

        # Compute exact bag beliefs where needed
        belief_cache: dict[int, Factor[float]] = {}

        def _bag_belief(b: int) -> Factor[float]:
            cached = belief_cache.get(b)
            if cached is not None:
                return cached
            fl = [bag_facs[b], down_msg[b]]
            for ch in children_of[b]:
                m = up_msg[ch]
                assert m is not None
                fl.append(m)
            bel = multiply_factors(fl, sem)
            belief_cache[b] = bel
            return bel

        r_marginals: dict[int, dict[Any, float]] = {}
        if need_marginals:
            for v in self.cutset.exact_nids:
                bel = _bag_belief(self.var_home_bag[v])
                elim = [u for u in bel.scope if u != v]
                marg_f = bel.eliminate(elim, sem)
                tot = sum(marg_f.entries.values())
                if tot != 0.0:
                    r_marginals[v] = {k[0]: w / tot for k, w in marg_f.entries.items()}
                else:
                    r_marginals[v] = {}

        out_dist: dict[Any, float] | None = None
        if need_output and self.fm.traced.output_nid is not None:
            if self.output_bag is None:
                env = dict(c_assign)
                for nd in self.fm.output_nodes:
                    if nd.nid not in env:
                        env[nd.nid] = nd.data if nd.op == "CONST" else _eval_op(nd, [env[a] for a in nd.args])
                out_dist = {env[self.fm.traced.output_nid]: 1.0}
            else:
                bel = _bag_belief(self.output_bag)
                r_out = set(v for v in self.fm.output_scope if v in self.exact_set)
                elim = [u for u in bel.scope if u not in r_out]
                ob = bel.eliminate(elim, sem)
                raw_o: dict[Any, float] = {}
                for vals, mass in ob.entries.items():
                    env = dict(c_assign)
                    for u, uv in zip(ob.scope, vals):
                        env[u] = uv
                    for nd in self.fm.output_nodes:
                        if nd.nid not in env:
                            env[nd.nid] = nd.data if nd.op == "CONST" else _eval_op(nd, [env[a] for a in nd.args])
                    oval = env[self.fm.traced.output_nid]
                    raw_o[oval] = raw_o.get(oval, 0.0) + mass
                tot_o = sum(raw_o.values())
                out_dist = {k: v / tot_o for k, v in raw_o.items()} if tot_o != 0.0 else {}

        return z_r, r_marginals, out_dist


def _compute_ess(weights: Sequence[float]) -> float:
    s1 = sum(weights)
    s2 = sum(w * w for w in weights)
    if s2 <= 0.0:
        return 0.0
    return (s1 * s1) / s2


def _sample_discrete(rng: random.Random, items: Sequence[tuple[Any, float]]) -> tuple[Any, float]:
    """Sample `(val, prob)` proportional to positive weights."""
    tot = sum(w for _, w in items)
    if tot <= 0.0:
        raise ValueError("Cannot sample from zero-total discrete distribution")
    r = rng.random() * tot
    acc = 0.0
    for val, w in items:
        acc += w
        if r <= acc:
            return val, w / tot
    val, w = items[-1]
    return val, w / tot


def rb_importance_sample(
    prog: Program,
    *,
    num_particles: int = 256,
    max_exact_treewidth: int = 4,
    sample_vars: Sequence[str] | None = None,
    seed: int | None = None,
    compute_marginals: bool = True,
    keep_output: bool = False,
) -> HybridInferenceResult:
    """Rao-Blackwellized Importance Sampling with exact elimination of low-treewidth `R`.

    Samples only the loop cutset `C` (filtered by unary constraints) and
    analytically integrates out all remaining variables `R` using exact
    junction-tree contraction. When `C` is empty, returns the exact answer
    with zero variance (`std_error == 0.0`).
    """
    if num_particles < 1:
        raise ValueError("num_particles must be >= 1")
    t0 = time.perf_counter()
    traced = trace(prog)
    want_out = keep_output and traced.output_nid is not None
    fm = _extract_factor_model(traced, keep_output=want_out)
    cutset = select_exact_cutset(
        traced,
        max_exact_treewidth=max_exact_treewidth,
        sample_vars=sample_vars,
        keep_output=want_out,
    )
    oracle = _ExactResidualOracle(fm, cutset, keep_output=want_out)
    prior_f = float(fm.prior_total)

    # Zero-variance exact case: entire model fits within max_exact_treewidth!
    if not cutset.sampled_nids:
        z_exact, r_margs, out_d = oracle.evaluate_residual(
            {}, need_marginals=compute_marginals, need_output=want_out
        )
        margs_named = {fm.var_names[v]: d for v, d in r_margs.items()}
        p_est = (z_exact / prior_f) if prior_f > 0.0 else 0.0
        return HybridInferenceResult(
            method="rb_is",
            count_estimate=z_exact,
            prob_estimate=p_est,
            std_error=0.0,
            ci_95=(p_est, p_est),
            ess=float(num_particles),
            num_samples=1,
            num_nonzero_particles=1 if z_exact > 0.0 else 0,
            marginals=margs_named,
            dist=out_d,
            samples=(),
            cutset=cutset,
            execution_time_s=time.perf_counter() - t0,
        )

    # Proposal over C: exact unary-constraint-filtered prior on each v in C
    c_proposals: dict[int, list[tuple[Any, float]]] = {}
    c_norm_prod = 1.0
    for v in cutset.sampled_nids:
        tbl = oracle.unary_weights[v]
        if not tbl:
            # Unary UNSAT on cutset variable
            return HybridInferenceResult(
                method="rb_is",
                count_estimate=0.0,
                prob_estimate=0.0,
                std_error=0.0,
                ci_95=(0.0, 0.0),
                ess=0.0,
                num_samples=num_particles,
                num_nonzero_particles=0,
                marginals={},
                dist={} if want_out else None,
                samples=(),
                cutset=cutset,
                execution_time_s=time.perf_counter() - t0,
            )
        items = list(tbl.items())
        c_proposals[v] = items
        c_norm_prod *= sum(w for _, w in items)

    rng = random.Random(seed)
    weights: list[float] = []
    marg_acc: dict[int, dict[Any, float]] = {v: {} for v in fm.choice_nids}
    out_acc: dict[Any, float] = {}
    total_w = 0.0
    nonzero = 0

    for _ in range(num_particles):
        c_assign: dict[int, Any] = {}
        for v in cutset.sampled_nids:
            val, _ = _sample_discrete(rng, c_proposals[v])
            c_assign[v] = val
        z_r, r_margs, out_d = oracle.evaluate_residual(
            c_assign,
            need_marginals=compute_marginals,
            need_output=want_out,
        )
        # Since q(c) = prod_v unary(v=c_v) / c_norm_prod, weight = (p(c)/q(c)) * z_r = c_norm_prod * z_r!
        w_i = c_norm_prod * z_r
        weights.append(w_i)
        if w_i != 0.0:
            nonzero += 1
            total_w += w_i
            if compute_marginals:
                for v in cutset.sampled_nids:
                    d = marg_acc[v]
                    val = c_assign[v]
                    d[val] = d.get(val, 0.0) + w_i
                for v, rm in r_margs.items():
                    d = marg_acc[v]
                    for val, pv in rm.items():
                        d[val] = d.get(val, 0.0) + w_i * pv
            if want_out and out_d:
                for ov, pv in out_d.items():
                    out_acc[ov] = out_acc.get(ov, 0.0) + w_i * pv

    z_hat = total_w / num_particles
    p_hat = (z_hat / prior_f) if prior_f > 0.0 else 0.0
    if num_particles > 1:
        var_z = sum((w - z_hat) ** 2 for w in weights) / (num_particles - 1)
        se_p = math.sqrt(var_z / num_particles) / prior_f if prior_f > 0.0 else 0.0
    else:
        se_p = 0.0
    ci = (max(0.0, p_hat - 1.96 * se_p), p_hat + 1.96 * se_p)

    margs_named: dict[str, dict[Any, float]] = {}
    if compute_marginals and total_w != 0.0:
        for v in fm.choice_nids:
            margs_named[fm.var_names[v]] = {val: mass / total_w for val, mass in marg_acc[v].items()}

    out_norm: dict[Any, float] | None = None
    if want_out:
        out_norm = {k: v / total_w for k, v in out_acc.items()} if total_w != 0.0 else {}

    return HybridInferenceResult(
        method="rb_is",
        count_estimate=z_hat,
        prob_estimate=p_hat,
        std_error=se_p,
        ci_95=ci,
        ess=_compute_ess(weights),
        num_samples=num_particles,
        num_nonzero_particles=nonzero,
        marginals=margs_named,
        dist=out_norm,
        samples=(),
        cutset=cutset,
        execution_time_s=time.perf_counter() - t0,
    )


def _systematic_resample(rng: random.Random, weights: Sequence[float]) -> list[int]:
    n = len(weights)
    tot = sum(weights)
    if tot <= 0.0:
        return list(range(n))
    cum: list[float] = []
    acc = 0.0
    for w in weights:
        acc += w / tot
        cum.append(acc)
    cum[-1] = 1.0
    u0 = rng.random() / n
    indices: list[int] = []
    j = 0
    for i in range(n):
        u = u0 + i / n
        while j < n - 1 and cum[j] < u:
            j += 1
        indices.append(j)
    return indices


def rb_smc(
    prog: Program,
    *,
    num_particles: int = 256,
    max_exact_treewidth: int = 4,
    sample_vars: Sequence[str] | None = None,
    resample_threshold: float = 0.5,
    seed: int | None = None,
    compute_marginals: bool = True,
    keep_output: bool = False,
) -> HybridInferenceResult:
    """Rao-Blackwellized Sequential Monte Carlo with locally-optimal cutset proposals.

    Sweeps cutset variables `C` sequentially with locally-optimal lookahead
    proposals over completed `C`-factors and systematic resampling, then
    analytically eliminates all low-treewidth variables `R` via exact
    junction-tree contraction.
    """
    if num_particles < 1:
        raise ValueError("num_particles must be >= 1")
    t0 = time.perf_counter()
    traced = trace(prog)
    want_out = keep_output and traced.output_nid is not None
    fm = _extract_factor_model(traced, keep_output=want_out)
    cutset = select_exact_cutset(
        traced,
        max_exact_treewidth=max_exact_treewidth,
        sample_vars=sample_vars,
        keep_output=want_out,
    )
    oracle = _ExactResidualOracle(fm, cutset, keep_output=want_out)
    prior_f = float(fm.prior_total)

    if not cutset.sampled_nids:
        return rb_importance_sample(
            traced,
            num_particles=num_particles,
            max_exact_treewidth=max_exact_treewidth,
            sample_vars=sample_vars,
            seed=seed,
            compute_marginals=compute_marginals,
            keep_output=want_out,
        )

    # Order cutset variables C so C-only factors fire as early as possible
    c_nids = list(cutset.sampled_nids)
    if len(c_nids) >= 2 and oracle.c_only_specs:
        c_edges = [(sp.scope, 1.0) for sp in oracle.c_only_specs]
        c_wts = {v: math.log2(max(2, len(fm.domains[v]))) for v in c_nids}
        c_order = list(greedy_frontier_order(c_nids, c_edges, node_weights=c_wts))
    else:
        c_order = c_nids

    pos_c = {v: i for i, v in enumerate(c_order)}
    step_c_specs: list[list[TreeFactorSpec]] = [[] for _ in range(len(c_order))]
    for sp in oracle.c_only_specs:
        trigger = max(pos_c[v] for v in sp.scope)
        step_c_specs[trigger].append(sp)

    rng = random.Random(seed)
    particles: list[dict[int, Any]] = [{} for _ in range(num_particles)]
    p_weights: list[float] = [1.0] * num_particles
    z_multiplier = oracle.const_weight
    if z_multiplier == 0.0:
        return HybridInferenceResult(
            method="rb_smc",
            count_estimate=0.0,
            prob_estimate=0.0,
            std_error=0.0,
            ci_95=(0.0, 0.0),
            ess=0.0,
            num_samples=num_particles,
            num_nonzero_particles=0,
            marginals={},
            dist={} if want_out else None,
            samples=(),
            cutset=cutset,
            execution_time_s=time.perf_counter() - t0,
        )

    for step_t, v in enumerate(c_order):
        u_tbl = oracle.unary_weights[v]
        if not u_tbl:
            z_multiplier = 0.0
            p_weights = [0.0] * num_particles
            break
        local_specs = step_c_specs[step_t]
        for i in range(num_particles):
            if p_weights[i] == 0.0:
                continue
            p_env = particles[i]
            cand_items: list[tuple[Any, float]] = []
            local_sum = 0.0
            for val, uw in u_tbl.items():
                w_cand = uw
                if local_specs:
                    test_env = dict(p_env)
                    test_env[v] = val
                    for sp in local_specs:
                        w_cand *= _eval_spec_on_env(sp, test_env)
                        if w_cand == 0.0:
                            break
                if w_cand > 0.0:
                    cand_items.append((val, w_cand))
                    local_sum += w_cand
            if local_sum <= 0.0:
                p_weights[i] = 0.0
            else:
                chosen_val, _ = _sample_discrete(rng, cand_items)
                p_env[v] = chosen_val
                p_weights[i] *= local_sum

        ess = _compute_ess(p_weights)
        if ess <= 0.0:
            break
        if ess < resample_threshold * num_particles and step_t + 1 < len(c_order):
            avg_w = sum(p_weights) / num_particles
            z_multiplier *= avg_w
            idxs = _systematic_resample(rng, p_weights)
            particles = [dict(particles[j]) for j in idxs]
            p_weights = [1.0] * num_particles

    # Final Rao-Blackwellized exact elimination of R for every surviving particle!
    # Note: const_weight and c_only_specs were ALREADY folded into p_weights * z_multiplier,
    # so we divide out eval_c_only_weight(c_assign) to avoid double counting.
    final_weights: list[float] = []
    marg_acc: dict[int, dict[Any, float]] = {v: {} for v in fm.choice_nids}
    out_acc: dict[Any, float] = {}
    nonzero = 0

    for i in range(num_particles):
        if p_weights[i] == 0.0:
            final_weights.append(0.0)
            continue
        c_assign = particles[i]
        c_only_w = oracle.eval_c_only_weight(c_assign)
        if c_only_w == 0.0:
            final_weights.append(0.0)
            continue
        z_r_full, r_margs, out_d = oracle.evaluate_residual(
            c_assign,
            need_marginals=compute_marginals,
            need_output=want_out,
        )
        z_r_only = z_r_full / c_only_w
        w_i = z_multiplier * p_weights[i] * z_r_only
        final_weights.append(w_i)
        if w_i != 0.0:
            nonzero += 1
            if compute_marginals:
                for v in cutset.sampled_nids:
                    d = marg_acc[v]
                    val = c_assign[v]
                    d[val] = d.get(val, 0.0) + w_i
                for v, rm in r_margs.items():
                    d = marg_acc[v]
                    for val, pv in rm.items():
                        d[val] = d.get(val, 0.0) + w_i * pv
            if want_out and out_d:
                for ov, pv in out_d.items():
                    out_acc[ov] = out_acc.get(ov, 0.0) + w_i * pv

    total_w = sum(final_weights)
    z_hat = total_w / num_particles
    p_hat = (z_hat / prior_f) if prior_f > 0.0 else 0.0
    if num_particles > 1:
        var_z = sum((w - z_hat) ** 2 for w in final_weights) / (num_particles - 1)
        se_p = math.sqrt(var_z / num_particles) / prior_f if prior_f > 0.0 else 0.0
    else:
        se_p = 0.0
    ci = (max(0.0, p_hat - 1.96 * se_p), p_hat + 1.96 * se_p)

    margs_named: dict[str, dict[Any, float]] = {}
    if compute_marginals and total_w != 0.0:
        for v in fm.choice_nids:
            margs_named[fm.var_names[v]] = {val: mass / total_w for val, mass in marg_acc[v].items()}

    out_norm: dict[Any, float] | None = None
    if want_out:
        out_norm = {k: v / total_w for k, v in out_acc.items()} if total_w != 0.0 else {}

    return HybridInferenceResult(
        method="rb_smc",
        count_estimate=z_hat,
        prob_estimate=p_hat,
        std_error=se_p,
        ci_95=ci,
        ess=_compute_ess(final_weights),
        num_samples=num_particles,
        num_nonzero_particles=nonzero,
        marginals=margs_named,
        dist=out_norm,
        samples=(),
        cutset=cutset,
        execution_time_s=time.perf_counter() - t0,
    )


def rb_collapsed_gibbs(
    prog: Program,
    *,
    num_samples: int = 200,
    burn_in: int = 50,
    thin: int = 1,
    max_exact_treewidth: int = 4,
    sample_vars: Sequence[str] | None = None,
    seed: int | None = None,
    keep_output: bool = False,
) -> HybridInferenceResult:
    """Rao-Blackwellized Collapsed Gibbs sampler analytically integrating out `R`.

    At every single-site update `v in C`, evaluates the exact collapsed
    conditional `P(v = a | C_{-v}, E) propto unary(v=a) * Z_exact(R | C_{-v}, v=a)`,
    accumulating exact Rao-Blackwellized marginal probabilities across both `C` and `R`.
    """
    if num_samples < 1:
        raise ValueError("num_samples must be >= 1")
    if burn_in < 0 or thin < 1:
        raise ValueError("burn_in must be >= 0 and thin must be >= 1")

    t0 = time.perf_counter()
    traced = trace(prog)
    want_out = keep_output and traced.output_nid is not None
    fm = _extract_factor_model(traced, keep_output=want_out)
    cutset = select_exact_cutset(
        traced,
        max_exact_treewidth=max_exact_treewidth,
        sample_vars=sample_vars,
        keep_output=want_out,
    )
    oracle = _ExactResidualOracle(fm, cutset, keep_output=want_out)

    if not cutset.sampled_nids:
        z_exact, r_margs, out_d = oracle.evaluate_residual(
            {}, need_marginals=True, need_output=want_out
        )
        margs_named = {fm.var_names[v]: d for v, d in r_margs.items()}
        prior_f = float(fm.prior_total)
        p_est = (z_exact / prior_f) if prior_f > 0.0 else 0.0
        return HybridInferenceResult(
            method="rb_collapsed_gibbs",
            count_estimate=z_exact,
            prob_estimate=p_est,
            std_error=0.0,
            ci_95=(p_est, p_est),
            ess=float(num_samples),
            num_samples=num_samples,
            num_nonzero_particles=num_samples if z_exact > 0.0 else 0,
            marginals=margs_named,
            dist=out_d,
            samples=(),
            cutset=cutset,
            execution_time_s=time.perf_counter() - t0,
        )

    rng = random.Random(seed)

    # Find a feasible starting assignment for C: try randomized draws first, then exact DFS solve()
    c_state: dict[int, Any] | None = None
    for _ in range(128):
        cand: dict[int, Any] = {}
        ok = True
        for v in cutset.sampled_nids:
            u_tbl = oracle.unary_weights[v]
            if not u_tbl:
                ok = False
                break
            val, _ = _sample_discrete(rng, list(u_tbl.items()))
            cand[v] = val
        if not ok:
            break
        z_r, _, _ = oracle.evaluate_residual(cand)
        if z_r > 0.0:
            c_state = cand
            break

    if c_state is None:
        from twofoil.queries import solve

        sol = solve(traced)
        if sol is None:
            return HybridInferenceResult(
                method="rb_collapsed_gibbs",
                count_estimate=None,
                prob_estimate=0.0,
                std_error=0.0,
                ci_95=(0.0, 0.0),
                ess=0.0,
                num_samples=0,
                num_nonzero_particles=0,
                marginals={},
                dist={} if want_out else None,
                samples=(),
                cutset=cutset,
                execution_time_s=time.perf_counter() - t0,
            )
        c_state = {v: sol[fm.var_names[v]] for v in cutset.sampled_nids}

    total_sweeps = burn_in + num_samples * thin
    marg_acc: dict[int, dict[Any, float]] = {v: {} for v in fm.choice_nids}
    out_acc: dict[Any, float] = {}
    collected_c: list[dict[str, Any]] = []

    for sweep in range(total_sweeps):
        collect = sweep >= burn_in and ((sweep - burn_in) % thin == 0)
        for v in cutset.sampled_nids:
            u_tbl = oracle.unary_weights[v]
            cands: list[tuple[Any, float]] = []
            tot_c = 0.0
            for val, uw in u_tbl.items():
                c_state[v] = val
                z_r, _, _ = oracle.evaluate_residual(c_state)
                w = uw * z_r
                if w > 0.0:
                    cands.append((val, w))
                    tot_c += w
            if cands:
                if collect:
                    d = marg_acc[v]
                    for val, w in cands:
                        d[val] = d.get(val, 0.0) + (w / tot_c)
                chosen, _ = _sample_discrete(rng, cands)
                c_state[v] = chosen

        if collect:
            _, r_margs, out_d = oracle.evaluate_residual(
                c_state,
                need_marginals=True,
                need_output=want_out,
            )
            for v, rm in r_margs.items():
                d = marg_acc[v]
                for val, pv in rm.items():
                    d[val] = d.get(val, 0.0) + pv
            if want_out and out_d:
                for ov, pv in out_d.items():
                    out_acc[ov] = out_acc.get(ov, 0.0) + pv
            collected_c.append({fm.var_names[v]: c_state[v] for v in cutset.sampled_nids})

    n_col = len(collected_c)
    margs_named = {
        fm.var_names[v]: {val: mass / n_col for val, mass in marg_acc[v].items()}
        for v in fm.choice_nids
    }
    out_norm = (
        {k: v / n_col for k, v in out_acc.items()} if (want_out and n_col > 0) else ({} if want_out else None)
    )
    return HybridInferenceResult(
        method="rb_collapsed_gibbs",
        count_estimate=None,
        prob_estimate=None,
        std_error=None,
        ci_95=None,
        ess=float(n_col),
        num_samples=n_col,
        num_nonzero_particles=n_col,
        marginals=margs_named,
        dist=out_norm,
        samples=tuple(collected_c),
        cutset=cutset,
        execution_time_s=time.perf_counter() - t0,
    )
