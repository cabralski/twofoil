//! Dense multidimensional tensor-network contraction backend:
//! - Floating-point `f64` batched GEMM powered by `faer` (AVX2 + FMA + Rayon).
//! - Exact arbitrary-precision integer contraction via cache-blocked `u128` GEMM
//!   and Rayon-parallel 62-bit multi-prime modular CRT + Garner reconstruction.

use crate::crt::{add_mod, select_62bit_primes_for_bound, GarnerPlan};
use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};
use num_bigint::BigUint;
use rayon::prelude::*;

#[derive(Clone, Debug)]
pub enum TensorError {
    TooLarge { entries: usize, limit: usize },
    Overflow,
    InvalidSpec(String),
}

#[derive(Clone, Debug)]
pub struct DenseTensor<T> {
    pub axes: Vec<usize>,
    pub data: Vec<T>,
}

type DenseOutput<T> = (Vec<usize>, Vec<T>, usize);
type ExactOutput = (Vec<usize>, Vec<BigUint>, usize, &'static str);

/// Check the Python-supplied shapes once before indexing or dispatching CRT workers.
fn validate_network<T>(
    initial: &[DenseTensor<T>],
    dims: &[usize],
    contractions: &[(usize, usize, Vec<usize>)],
    output_axes: &[usize],
    max_entries: Option<usize>,
) -> Result<(), TensorError> {
    let invalid = || TensorError::InvalidSpec("Invalid dense tensor shape or axes".into());
    let limit = max_entries.unwrap_or(usize::MAX);
    let size = |axes: &[usize]| {
        let mut entries = 1usize;
        for (i, &ax) in axes.iter().enumerate() {
            let &dim = dims.get(ax).ok_or_else(invalid)?;
            if dim == 0 || axes[..i].contains(&ax) {
                return Err(invalid());
            }
            entries = entries.checked_mul(dim).ok_or(TensorError::Overflow)?;
        }
        if entries > limit {
            return Err(TensorError::TooLarge { entries, limit });
        }
        Ok(entries)
    };
    if contractions.len() != initial.len().saturating_sub(1) {
        return Err(TensorError::InvalidSpec(
            "Incomplete contraction plan".into(),
        ));
    }
    let mut pool = Vec::with_capacity(initial.len() + contractions.len());
    for tensor in initial {
        if size(&tensor.axes)? != tensor.data.len() {
            return Err(invalid());
        }
        pool.push(Some(tensor.axes.as_slice()));
    }
    for (ia, ib, keep) in contractions {
        let a = pool
            .get_mut(*ia)
            .and_then(Option::take)
            .ok_or_else(invalid)?;
        let b = pool
            .get_mut(*ib)
            .and_then(Option::take)
            .ok_or_else(invalid)?;
        size(keep)?;
        if keep.iter().any(|ax| !a.contains(ax) && !b.contains(ax)) {
            return Err(invalid());
        }
        pool.push(Some(keep.as_slice()));
    }
    size(output_axes)?;
    let final_axes = pool.last().copied().flatten().unwrap_or_default();
    if output_axes.iter().any(|ax| !final_axes.contains(ax)) {
        return Err(invalid());
    }
    Ok(())
}

/// Compute row-major strides for a sequence of axis IDs given global `dims`.
fn compute_strides(axes: &[usize], dims: &[usize]) -> Vec<usize> {
    let n = axes.len();
    let mut strides = vec![1usize; n];
    for i in (0..n.saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * dims[axes[i + 1]];
    }
    strides
}

/// Permute a row-major tensor from `src_axes` to `dst_axes` (must be a permutation).
fn permute_tensor<T: Copy + Default>(
    data: &[T],
    src_axes: &[usize],
    dst_axes: &[usize],
    dims: &[usize],
) -> Vec<T> {
    if src_axes == dst_axes || data.len() <= 1 {
        return data.to_vec();
    }
    let rank = src_axes.len();
    let src_strides = compute_strides(src_axes, dims);
    // For each destination axis position `d`, find its position in `src_axes`
    let mut mapped_src_strides = vec![0usize; rank];
    let mut dst_dims = vec![0usize; rank];
    for (d, &ax) in dst_axes.iter().enumerate() {
        let s_pos = src_axes.iter().position(|&x| x == ax).unwrap();
        mapped_src_strides[d] = src_strides[s_pos];
        dst_dims[d] = dims[ax];
    }

    let total = data.len();
    let mut out = vec![T::default(); total];
    let mut coord = vec![0usize; rank];
    let mut src_idx = 0usize;

    for dest in &mut out {
        *dest = data[src_idx];
        // Increment multi-index in row-major order
        for d in (0..rank).rev() {
            coord[d] += 1;
            src_idx += mapped_src_strides[d];
            if coord[d] < dst_dims[d] {
                break;
            }
            coord[d] = 0;
            src_idx -= dst_dims[d] * mapped_src_strides[d];
        }
    }
    out
}

/// Sum out all axes of `t` not present in `keep_set`.
fn reduce_axes<T, FAdd>(
    t: &DenseTensor<T>,
    keep_axes: &[usize],
    dims: &[usize],
    zero: T,
    mut add_fn: FAdd,
) -> DenseTensor<T>
where
    T: Copy,
    FAdd: FnMut(T, T) -> T,
{
    if t.axes.len() == keep_axes.len() && t.axes.iter().all(|a| keep_axes.contains(a)) {
        return t.clone();
    }
    let kept: Vec<usize> = t
        .axes
        .iter()
        .copied()
        .filter(|a| keep_axes.contains(a))
        .collect();
    let out_len: usize = kept.iter().map(|&a| dims[a]).product::<usize>().max(1);
    let mut out = vec![zero; out_len];

    let rank = t.axes.len();
    if rank == 0 {
        out[0] = t.data[0];
        return DenseTensor {
            axes: kept,
            data: out,
        };
    }

    let kept_strides = compute_strides(&kept, dims);
    let mut axis_dst_stride = vec![0usize; rank];
    let mut src_dims = vec![0usize; rank];
    for (i, &ax) in t.axes.iter().enumerate() {
        src_dims[i] = dims[ax];
        if let Some(pos) = kept.iter().position(|&k| k == ax) {
            axis_dst_stride[i] = kept_strides[pos];
        }
    }

    let mut coord = vec![0usize; rank];
    let mut dst_idx = 0usize;
    for &val in &t.data {
        out[dst_idx] = add_fn(out[dst_idx], val);
        for d in (0..rank).rev() {
            coord[d] += 1;
            dst_idx += axis_dst_stride[d];
            if coord[d] < src_dims[d] {
                break;
            }
            coord[d] = 0;
            dst_idx -= src_dims[d] * axis_dst_stride[d];
        }
    }
    DenseTensor {
        axes: kept,
        data: out,
    }
}

/// Classify axes of a pairwise contraction `(A, B) -> keep_axes`.
struct PairLayout {
    a_order: Vec<usize>,
    b_order: Vec<usize>,
    c_order: Vec<usize>,
    b_sz: usize,
    m: usize,
    n: usize,
    k: usize,
}

fn plan_pair_layout(
    a_axes: &[usize],
    b_axes: &[usize],
    keep_axes: &[usize],
    dims: &[usize],
) -> PairLayout {
    let mut batch = Vec::new();
    let mut free_a = Vec::new();
    let mut free_b = Vec::new();
    let mut contract = Vec::new();

    for &ax in a_axes {
        let in_b = b_axes.contains(&ax);
        let in_keep = keep_axes.contains(&ax);
        if in_b && in_keep {
            batch.push(ax);
        } else if in_b {
            contract.push(ax);
        } else if in_keep {
            free_a.push(ax);
        }
    }
    for &ax in b_axes {
        if !a_axes.contains(&ax) && keep_axes.contains(&ax) {
            free_b.push(ax);
        }
    }

    let mut a_order = Vec::with_capacity(batch.len() + free_a.len() + contract.len());
    a_order.extend_from_slice(&batch);
    a_order.extend_from_slice(&free_a);
    a_order.extend_from_slice(&contract);

    let mut b_order = Vec::with_capacity(batch.len() + contract.len() + free_b.len());
    b_order.extend_from_slice(&batch);
    b_order.extend_from_slice(&contract);
    b_order.extend_from_slice(&free_b);

    let mut c_order = Vec::with_capacity(batch.len() + free_a.len() + free_b.len());
    c_order.extend_from_slice(&batch);
    c_order.extend_from_slice(&free_a);
    c_order.extend_from_slice(&free_b);

    let b_sz = batch.iter().map(|&ax| dims[ax]).product::<usize>().max(1);
    let m = free_a.iter().map(|&ax| dims[ax]).product::<usize>().max(1);
    let n = free_b.iter().map(|&ax| dims[ax]).product::<usize>().max(1);
    let k = contract
        .iter()
        .map(|&ax| dims[ax])
        .product::<usize>()
        .max(1);

    PairLayout {
        a_order,
        b_order,
        c_order,
        b_sz,
        m,
        n,
        k,
    }
}

/// Batched `f64` GEMM powered by `faer` (AVX2 + FMA + Rayon).
fn batched_gemm_f64(a: &[f64], b: &[f64], b_sz: usize, m: usize, n: usize, k: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; b_sz * m * n];
    let stride_a = m * k;
    let stride_b = k * n;
    let stride_c = m * n;
    let work_per_batch = m.saturating_mul(n).saturating_mul(k);

    if b_sz >= 4 && work_per_batch < 32_768 {
        c.par_chunks_mut(stride_c)
            .enumerate()
            .for_each(|(bi, c_slice)| {
                let a_slice = &a[bi * stride_a..(bi + 1) * stride_a];
                let b_slice = &b[bi * stride_b..(bi + 1) * stride_b];
                let a_mat = MatRef::from_row_major_slice(a_slice, m, k);
                let b_mat = MatRef::from_row_major_slice(b_slice, k, n);
                let c_mat = MatMut::from_row_major_slice_mut(c_slice, m, n);
                matmul(c_mat, Accum::Replace, a_mat, b_mat, 1.0f64, Par::Seq);
            });
    } else {
        let par = if work_per_batch >= 32_768 {
            Par::rayon(0)
        } else {
            Par::Seq
        };
        for bi in 0..b_sz {
            let a_slice = &a[bi * stride_a..(bi + 1) * stride_a];
            let b_slice = &b[bi * stride_b..(bi + 1) * stride_b];
            let c_slice = &mut c[bi * stride_c..(bi + 1) * stride_c];
            let a_mat = MatRef::from_row_major_slice(a_slice, m, k);
            let b_mat = MatRef::from_row_major_slice(b_slice, k, n);
            let c_mat = MatMut::from_row_major_slice_mut(c_slice, m, n);
            matmul(c_mat, Accum::Replace, a_mat, b_mat, 1.0f64, par);
        }
    }
    c
}

/// Cache-blocked exact modular `u64` GEMM modulo `p < 2^62`.
/// Accumulates up to 16 `u128` products per reduction (`16 * (2^62)^2 < 2^128`),
/// cutting modulo instructions by 16x with zero overflow risk!
fn gemm_mod_u64_single(a: &[u64], b: &[u64], c: &mut [u64], m: usize, n: usize, k: usize, p: u64) {
    let p128 = p as u128;
    // Fast scalar path for tiny inner dimensions
    if k == 1 {
        for i in 0..m {
            let ai = a[i] as u128;
            let c_row = &mut c[i * n..(i + 1) * n];
            for j in 0..n {
                c_row[j] = ((ai * (b[j] as u128)) % p128) as u64;
            }
        }
        return;
    }

    // Transpose B into `bt` (n x k) for cache-friendly inner dot products when large
    let mut bt = vec![0u64; n * k];
    for kk in 0..k {
        let b_row = &b[kk * n..(kk + 1) * n];
        for j in 0..n {
            bt[j * k + kk] = b_row[j];
        }
    }

    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        for j in 0..n {
            let b_col = &bt[j * k..(j + 1) * k];
            let mut acc: u128 = 0;
            let mut kk = 0;
            while kk + 16 <= k {
                for t in 0..16 {
                    acc += (a_row[kk + t] as u128) * (b_col[kk + t] as u128);
                }
                acc %= p128;
                kk += 16;
            }
            while kk < k {
                acc += (a_row[kk] as u128) * (b_col[kk] as u128);
                kk += 1;
            }
            c_row[j] = (acc % p128) as u64;
        }
    }
}

fn batched_gemm_mod_u64(
    a: &[u64],
    b: &[u64],
    layout: &PairLayout,
    p: u64,
    allow_par: bool,
) -> Vec<u64> {
    let PairLayout { b_sz, m, n, k, .. } = *layout;
    let mut c = vec![0u64; b_sz * m * n];
    let stride_a = m * k;
    let stride_b = k * n;
    let stride_c = m * n;
    if allow_par && b_sz >= 4 && b_sz * m * n * k >= 16_384 {
        c.par_chunks_mut(stride_c)
            .enumerate()
            .for_each(|(bi, c_slice)| {
                gemm_mod_u64_single(
                    &a[bi * stride_a..(bi + 1) * stride_a],
                    &b[bi * stride_b..(bi + 1) * stride_b],
                    c_slice,
                    m,
                    n,
                    k,
                    p,
                );
            });
    } else {
        for bi in 0..b_sz {
            gemm_mod_u64_single(
                &a[bi * stride_a..(bi + 1) * stride_a],
                &b[bi * stride_b..(bi + 1) * stride_b],
                &mut c[bi * stride_c..(bi + 1) * stride_c],
                m,
                n,
                k,
                p,
            );
        }
    }
    c
}

/// Exact checked `u128` batched GEMM.
fn batched_gemm_u128(
    a: &[u128],
    b: &[u128],
    b_sz: usize,
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<u128>, TensorError> {
    let mut c = vec![0u128; b_sz * m * n];
    let stride_a = m * k;
    let stride_b = k * n;
    let stride_c = m * n;
    for bi in 0..b_sz {
        let a_s = &a[bi * stride_a..(bi + 1) * stride_a];
        let b_s = &b[bi * stride_b..(bi + 1) * stride_b];
        let c_s = &mut c[bi * stride_c..(bi + 1) * stride_c];
        for i in 0..m {
            for kk in 0..k {
                let aik = a_s[i * k + kk];
                if aik == 0 {
                    continue;
                }
                let b_row = &b_s[kk * n..(kk + 1) * n];
                let c_row = &mut c_s[i * n..(i + 1) * n];
                for j in 0..n {
                    let prod = aik.checked_mul(b_row[j]).ok_or(TensorError::Overflow)?;
                    c_row[j] = c_row[j].checked_add(prod).ok_or(TensorError::Overflow)?;
                }
            }
        }
    }
    Ok(c)
}

/// Contract a dense `f64` tensor network using `faer` BLAS-speed batched GEMM.
pub fn contract_network_f64(
    initial: Vec<DenseTensor<f64>>,
    dims: &[usize],
    contractions: &[(usize, usize, Vec<usize>)],
    output_axes: &[usize],
    max_entries: Option<usize>,
) -> Result<(Vec<usize>, Vec<f64>, usize), TensorError> {
    validate_network(&initial, dims, contractions, output_axes, max_entries)?;
    if initial.is_empty() {
        return Ok((Vec::new(), vec![1.0], 1));
    }
    let mut pool: Vec<Option<DenseTensor<f64>>> = initial.into_iter().map(Some).collect();
    let mut peak_entries: usize = pool
        .iter()
        .filter_map(|t| t.as_ref().map(|x| x.data.len()))
        .max()
        .unwrap_or(1);

    for &(ia, ib, ref keep_axes) in contractions {
        let ta = pool
            .get_mut(ia)
            .and_then(|o| o.take())
            .ok_or_else(|| TensorError::InvalidSpec(format!("Invalid tensor index {ia}")))?;
        let tb = pool
            .get_mut(ib)
            .and_then(|o| o.take())
            .ok_or_else(|| TensorError::InvalidSpec(format!("Invalid tensor index {ib}")))?;

        // Sum out any axes unique to A or B not in keep_axes
        let mut a_keep: Vec<usize> = keep_axes.clone();
        for &ax in &tb.axes {
            if !a_keep.contains(&ax) {
                a_keep.push(ax);
            }
        }
        let ta = reduce_axes(&ta, &a_keep, dims, 0.0, |x, y| x + y);

        let mut b_keep: Vec<usize> = keep_axes.clone();
        for &ax in &ta.axes {
            if !b_keep.contains(&ax) {
                b_keep.push(ax);
            }
        }
        let tb = reduce_axes(&tb, &b_keep, dims, 0.0, |x, y| x + y);

        let pl = plan_pair_layout(&ta.axes, &tb.axes, keep_axes, dims);
        let out_entries = pl
            .b_sz
            .checked_mul(pl.m)
            .and_then(|v| v.checked_mul(pl.n))
            .ok_or(TensorError::TooLarge {
                entries: usize::MAX,
                limit: max_entries.unwrap_or(usize::MAX),
            })?;
        if let Some(lim) = max_entries {
            if out_entries > lim {
                return Err(TensorError::TooLarge {
                    entries: out_entries,
                    limit: lim,
                });
            }
        }
        peak_entries = peak_entries.max(out_entries);

        let a_perm = permute_tensor(&ta.data, &ta.axes, &pl.a_order, dims);
        let b_perm = permute_tensor(&tb.data, &tb.axes, &pl.b_order, dims);
        let c_data = batched_gemm_f64(&a_perm, &b_perm, pl.b_sz, pl.m, pl.n, pl.k);

        let final_axes: Vec<usize> = keep_axes
            .iter()
            .copied()
            .filter(|ax| pl.c_order.contains(ax))
            .collect();
        let final_data = permute_tensor(&c_data, &pl.c_order, &final_axes, dims);
        pool.push(Some(DenseTensor {
            axes: final_axes,
            data: final_data,
        }));
    }

    let last = pool
        .into_iter()
        .rev()
        .find_map(|x| x)
        .ok_or_else(|| TensorError::InvalidSpec("Empty tensor pool".into()))?;
    let reduced = reduce_axes(&last, output_axes, dims, 0.0, |x, y| x + y);
    let final_axes: Vec<usize> = output_axes
        .iter()
        .copied()
        .filter(|ax| reduced.axes.contains(ax))
        .collect();
    let final_data = permute_tensor(&reduced.data, &reduced.axes, &final_axes, dims);
    Ok((final_axes, final_data, peak_entries))
}

/// Contract a dense modular `u64` tensor network modulo `p < 2^62`.
fn contract_network_mod_u64(
    initial: &[DenseTensor<u64>],
    dims: &[usize],
    contractions: &[(usize, usize, Vec<usize>)],
    output_axes: &[usize],
    p: u64,
    max_entries: Option<usize>,
    allow_par: bool,
) -> Result<DenseOutput<u64>, TensorError> {
    if initial.is_empty() {
        return Ok((Vec::new(), vec![1 % p], 1));
    }
    let mut pool: Vec<Option<DenseTensor<u64>>> = initial
        .iter()
        .map(|t| {
            Some(DenseTensor {
                axes: t.axes.clone(),
                data: t.data.iter().map(|&v| v % p).collect(),
            })
        })
        .collect();
    let mut peak_entries: usize = pool
        .iter()
        .filter_map(|t| t.as_ref().map(|x| x.data.len()))
        .max()
        .unwrap_or(1);

    for &(ia, ib, ref keep_axes) in contractions {
        let ta = pool
            .get_mut(ia)
            .and_then(|o| o.take())
            .ok_or_else(|| TensorError::InvalidSpec(format!("Invalid tensor index {ia}")))?;
        let tb = pool
            .get_mut(ib)
            .and_then(|o| o.take())
            .ok_or_else(|| TensorError::InvalidSpec(format!("Invalid tensor index {ib}")))?;

        let mut a_keep: Vec<usize> = keep_axes.clone();
        for &ax in &tb.axes {
            if !a_keep.contains(&ax) {
                a_keep.push(ax);
            }
        }
        let ta = reduce_axes(&ta, &a_keep, dims, 0u64, |x, y| add_mod(x, y, p));

        let mut b_keep: Vec<usize> = keep_axes.clone();
        for &ax in &ta.axes {
            if !b_keep.contains(&ax) {
                b_keep.push(ax);
            }
        }
        let tb = reduce_axes(&tb, &b_keep, dims, 0u64, |x, y| add_mod(x, y, p));

        let pl = plan_pair_layout(&ta.axes, &tb.axes, keep_axes, dims);
        let out_entries = pl
            .b_sz
            .checked_mul(pl.m)
            .and_then(|v| v.checked_mul(pl.n))
            .ok_or(TensorError::TooLarge {
                entries: usize::MAX,
                limit: max_entries.unwrap_or(usize::MAX),
            })?;
        if let Some(lim) = max_entries {
            if out_entries > lim {
                return Err(TensorError::TooLarge {
                    entries: out_entries,
                    limit: lim,
                });
            }
        }
        peak_entries = peak_entries.max(out_entries);

        let a_perm = permute_tensor(&ta.data, &ta.axes, &pl.a_order, dims);
        let b_perm = permute_tensor(&tb.data, &tb.axes, &pl.b_order, dims);
        let c_data = batched_gemm_mod_u64(&a_perm, &b_perm, &pl, p, allow_par);

        let final_axes: Vec<usize> = keep_axes
            .iter()
            .copied()
            .filter(|ax| pl.c_order.contains(ax))
            .collect();
        let final_data = permute_tensor(&c_data, &pl.c_order, &final_axes, dims);
        pool.push(Some(DenseTensor {
            axes: final_axes,
            data: final_data,
        }));
    }

    let last = pool
        .into_iter()
        .rev()
        .find_map(|x| x)
        .ok_or_else(|| TensorError::InvalidSpec("Empty tensor pool".into()))?;
    let reduced = reduce_axes(&last, output_axes, dims, 0u64, |x, y| add_mod(x, y, p));
    let final_axes: Vec<usize> = output_axes
        .iter()
        .copied()
        .filter(|ax| reduced.axes.contains(ax))
        .collect();
    let final_data = permute_tensor(&reduced.data, &reduced.axes, &final_axes, dims);
    Ok((final_axes, final_data, peak_entries))
}

/// Exact single-pass `u128` tensor network contraction.
fn contract_network_u128(
    initial: &[DenseTensor<u64>],
    dims: &[usize],
    contractions: &[(usize, usize, Vec<usize>)],
    output_axes: &[usize],
    max_entries: Option<usize>,
) -> Result<(Vec<usize>, Vec<u128>, usize), TensorError> {
    if initial.is_empty() {
        return Ok((Vec::new(), vec![1u128], 1));
    }
    let mut pool: Vec<Option<DenseTensor<u128>>> = initial
        .iter()
        .map(|t| {
            Some(DenseTensor {
                axes: t.axes.clone(),
                data: t.data.iter().map(|&v| v as u128).collect(),
            })
        })
        .collect();
    let mut peak_entries: usize = pool
        .iter()
        .filter_map(|t| t.as_ref().map(|x| x.data.len()))
        .max()
        .unwrap_or(1);

    for &(ia, ib, ref keep_axes) in contractions {
        let ta = pool
            .get_mut(ia)
            .and_then(|o| o.take())
            .ok_or_else(|| TensorError::InvalidSpec(format!("Invalid tensor index {ia}")))?;
        let tb = pool
            .get_mut(ib)
            .and_then(|o| o.take())
            .ok_or_else(|| TensorError::InvalidSpec(format!("Invalid tensor index {ib}")))?;

        let mut a_keep: Vec<usize> = keep_axes.clone();
        for &ax in &tb.axes {
            if !a_keep.contains(&ax) {
                a_keep.push(ax);
            }
        }
        let mut overflow = false;
        let ta = reduce_axes(&ta, &a_keep, dims, 0u128, |x, y| match x.checked_add(y) {
            Some(v) => v,
            None => {
                overflow = true;
                0
            }
        });
        if overflow {
            return Err(TensorError::Overflow);
        }

        let mut b_keep: Vec<usize> = keep_axes.clone();
        for &ax in &ta.axes {
            if !b_keep.contains(&ax) {
                b_keep.push(ax);
            }
        }
        let tb = reduce_axes(&tb, &b_keep, dims, 0u128, |x, y| match x.checked_add(y) {
            Some(v) => v,
            None => {
                overflow = true;
                0
            }
        });
        if overflow {
            return Err(TensorError::Overflow);
        }

        let pl = plan_pair_layout(&ta.axes, &tb.axes, keep_axes, dims);
        let out_entries = pl
            .b_sz
            .checked_mul(pl.m)
            .and_then(|v| v.checked_mul(pl.n))
            .ok_or(TensorError::TooLarge {
                entries: usize::MAX,
                limit: max_entries.unwrap_or(usize::MAX),
            })?;
        if let Some(lim) = max_entries {
            if out_entries > lim {
                return Err(TensorError::TooLarge {
                    entries: out_entries,
                    limit: lim,
                });
            }
        }
        peak_entries = peak_entries.max(out_entries);

        let a_perm = permute_tensor(&ta.data, &ta.axes, &pl.a_order, dims);
        let b_perm = permute_tensor(&tb.data, &tb.axes, &pl.b_order, dims);
        let c_data = batched_gemm_u128(&a_perm, &b_perm, pl.b_sz, pl.m, pl.n, pl.k)?;

        let final_axes: Vec<usize> = keep_axes
            .iter()
            .copied()
            .filter(|ax| pl.c_order.contains(ax))
            .collect();
        let final_data = permute_tensor(&c_data, &pl.c_order, &final_axes, dims);
        pool.push(Some(DenseTensor {
            axes: final_axes,
            data: final_data,
        }));
    }

    let last = pool
        .into_iter()
        .rev()
        .find_map(|x| x)
        .ok_or_else(|| TensorError::InvalidSpec("Empty tensor pool".into()))?;
    let mut overflow = false;
    let reduced = reduce_axes(&last, output_axes, dims, 0u128, |x, y| {
        match x.checked_add(y) {
            Some(v) => v,
            None => {
                overflow = true;
                0
            }
        }
    });
    if overflow {
        return Err(TensorError::Overflow);
    }
    let final_axes: Vec<usize> = output_axes
        .iter()
        .copied()
        .filter(|ax| reduced.axes.contains(ax))
        .collect();
    let final_data = permute_tensor(&reduced.data, &reduced.axes, &final_axes, dims);
    Ok((final_axes, final_data, peak_entries))
}

/// Exact arbitrary-precision dense tensor contraction:
/// - `mod_p`: single-pass `u64` modulo `mod_p` (if `< 2^62`)
/// - `upper_bound < 2^128`: single-pass `u128` GEMM
/// - Otherwise: Rayon-parallel 62-bit multi-prime modular GEMM + Garner `BigUint` CRT reconstruction!
pub fn contract_network_exact(
    initial: Vec<DenseTensor<u64>>,
    dims: &[usize],
    contractions: &[(usize, usize, Vec<usize>)],
    output_axes: &[usize],
    upper_bound: &BigUint,
    mod_p: Option<u64>,
    max_entries: Option<usize>,
) -> Result<ExactOutput, TensorError> {
    validate_network(&initial, dims, contractions, output_axes, max_entries)?;
    if let Some(m) = mod_p {
        if m == 0 {
            return Err(TensorError::InvalidSpec("mod_p must be positive".into()));
        }
        if m < (1u64 << 62) {
            let (axes, vals, peak) = contract_network_mod_u64(
                &initial,
                dims,
                contractions,
                output_axes,
                m,
                max_entries,
                true,
            )?;
            return Ok((
                axes,
                vals.into_iter().map(BigUint::from).collect(),
                peak,
                "rust_dense_modp",
            ));
        }
    }

    if mod_p.is_none() && upper_bound.bits() <= 128 {
        match contract_network_u128(&initial, dims, contractions, output_axes, max_entries) {
            Ok((axes, vals, peak)) => {
                return Ok((
                    axes,
                    vals.into_iter().map(BigUint::from).collect(),
                    peak,
                    "rust_dense_u128",
                ));
            }
            Err(TensorError::Overflow) => {
                // Fall through to exact multi-prime CRT
            }
            Err(e) => return Err(e),
        }
    }

    // Parallel multi-prime 62-bit CRT over Rayon!
    let primes = select_62bit_primes_for_bound(upper_bound);
    let per_prime: Result<Vec<DenseOutput<u64>>, TensorError> = primes
        .par_iter()
        .map(|&p| {
            contract_network_mod_u64(
                &initial,
                dims,
                contractions,
                output_axes,
                p,
                max_entries,
                false,
            )
        })
        .collect();
    let per_prime = per_prime?;
    let out_axes = per_prime[0].0.clone();
    let out_len = per_prime[0].1.len();
    let peak = per_prime.iter().map(|x| x.2).max().unwrap_or(1);

    let garner = GarnerPlan::new(primes);
    let n_primes = per_prime.len();
    let out_vals: Vec<BigUint> = (0..out_len)
        .into_par_iter()
        .map(|idx| {
            let mut residues = Vec::with_capacity(n_primes);
            for pp in &per_prime {
                residues.push(pp.1[idx]);
            }
            let val = garner.reconstruct(&residues);
            if let Some(m) = mod_p {
                val % m
            } else {
                val
            }
        })
        .collect();

    Ok((out_axes, out_vals, peak, "rust_dense_crt"))
}
