//! High-performance Rust Frontier-DP Execution Engine:
//! - 4-tier state keys: Empty scalar, Dense direct-indexed array, Bit-packed u64/u128 SwissTable,
//!   and flat contiguous i64 Arena + hashbrown::HashTable (zero per-state heap allocation).
//! - 4 exact arithmetic semirings:
//!   1. `ModU64` (exact u64 mod p)
//!   2. `ExactU128` (single-pass exact u128 up to 2^128 - 1)
//!   3. `SimdMod4x62` (4x62-bit prime lanes per hash lookup + Rayon parallel CRT across prime chunks)
//!   4. `ExactBigInt` (signed arbitrary-precision BigInt fallback)
//! - Rayon multi-threaded parallel slice execution with GIL released.

use crate::crt::{
    add_mod, mul_mod, select_62bit_primes_for_bound, GarnerPlan, Mod4x62, Mod4x62Ctx,
};
use crate::ir::{
    eval_native_op, ExecError, KeyLayout, NativeOp, NativeProgram, NativeStep, SlotPack,
};
use hashbrown::{HashMap, HashTable};
use num_bigint::{BigInt, BigUint};
use num_traits::Zero;
use rayon::prelude::*;
use rustc_hash::{FxBuildHasher, FxHasher};
use smallvec::SmallVec;
use std::hash::Hasher;

#[derive(Clone, Copy, Debug, Default)]
pub struct NativeStats {
    pub peak_frontier_states: usize,
    pub total_expanded_states: u64,
    pub total_merged_states: u64,
}

impl NativeStats {
    #[inline(always)]
    fn observe(&mut self, sz: usize) {
        if sz > self.peak_frontier_states {
            self.peak_frontier_states = sz;
        }
    }

    #[inline(always)]
    fn record_step(&mut self, expanded: u64, merged: u64, sz: usize) {
        self.total_expanded_states += expanded;
        self.total_merged_states += merged;
        if sz > self.peak_frontier_states {
            self.peak_frontier_states = sz;
        }
    }
}

/// Exact semiring arithmetic interface for generic frontier sweeps.
pub trait NativeSemiring: Sized + Sync {
    type Val: Clone + Send + Sync;

    fn zero(&self) -> Self::Val;
    fn one(&self) -> Self::Val;
    fn is_zero(&self, v: &Self::Val) -> bool;
    fn unsigned_weight(&self, v: u64) -> Self::Val;
    fn signed_weight(&self, v: i64, require_nonneg: bool) -> Result<Self::Val, ExecError>;
    fn add_assign(&self, dst: &mut Self::Val, src: &Self::Val) -> Result<(), ExecError>;
    fn mul(&self, a: &Self::Val, b: &Self::Val) -> Result<Self::Val, ExecError>;
}

/// Exact modular `u64` semiring (`mod < 2^63`).
#[derive(Clone, Copy)]
pub struct ModU64Semiring {
    pub modulus: u64,
}

impl NativeSemiring for ModU64Semiring {
    type Val = u64;

    #[inline(always)]
    fn zero(&self) -> u64 {
        0
    }
    #[inline(always)]
    fn one(&self) -> u64 {
        1 % self.modulus
    }
    #[inline(always)]
    fn is_zero(&self, v: &u64) -> bool {
        *v == 0
    }
    #[inline(always)]
    fn unsigned_weight(&self, v: u64) -> u64 {
        v % self.modulus
    }
    #[inline(always)]
    fn signed_weight(&self, v: i64, require_nonneg: bool) -> Result<u64, ExecError> {
        if require_nonneg && v < 0 {
            return Err(ExecError::NegativeWeight);
        }
        let m = self.modulus as i128;
        Ok((v as i128).rem_euclid(m) as u64)
    }
    #[inline(always)]
    fn add_assign(&self, dst: &mut u64, src: &u64) -> Result<(), ExecError> {
        if self.modulus < (1u64 << 63) {
            *dst = add_mod(*dst, *src, self.modulus);
        } else {
            *dst = ((*dst as u128 + *src as u128) % (self.modulus as u128)) as u64;
        }
        Ok(())
    }
    #[inline(always)]
    fn mul(&self, a: &u64, b: &u64) -> Result<u64, ExecError> {
        Ok(mul_mod(*a, *b, self.modulus))
    }
}

/// Exact single-pass `u128` semiring with checked overflow.
#[derive(Clone, Copy)]
pub struct ExactU128Semiring;

impl NativeSemiring for ExactU128Semiring {
    type Val = u128;

    #[inline(always)]
    fn zero(&self) -> u128 {
        0
    }
    #[inline(always)]
    fn one(&self) -> u128 {
        1
    }
    #[inline(always)]
    fn is_zero(&self, v: &u128) -> bool {
        *v == 0
    }
    #[inline(always)]
    fn unsigned_weight(&self, v: u64) -> u128 {
        v as u128
    }
    #[inline(always)]
    fn signed_weight(&self, v: i64, _require_nonneg: bool) -> Result<u128, ExecError> {
        if v < 0 {
            return Err(ExecError::NegativeWeight);
        }
        Ok(v as u128)
    }
    #[inline(always)]
    fn add_assign(&self, dst: &mut u128, src: &u128) -> Result<(), ExecError> {
        *dst = dst.checked_add(*src).ok_or(ExecError::Overflow)?;
        Ok(())
    }
    #[inline(always)]
    fn mul(&self, a: &u128, b: &u128) -> Result<u128, ExecError> {
        a.checked_mul(*b).ok_or(ExecError::Overflow)
    }
}

/// 4-lane 62-bit prime SIMD modular semiring (248 bits per pass!).
#[derive(Clone, Copy)]
pub struct SimdMod4x62Semiring {
    pub ctx: Mod4x62Ctx,
}

impl NativeSemiring for SimdMod4x62Semiring {
    type Val = Mod4x62;

    #[inline(always)]
    fn zero(&self) -> Mod4x62 {
        Mod4x62::ZERO
    }
    #[inline(always)]
    fn one(&self) -> Mod4x62 {
        Mod4x62::ONE
    }
    #[inline(always)]
    fn is_zero(&self, v: &Mod4x62) -> bool {
        v.is_zero()
    }
    #[inline(always)]
    fn unsigned_weight(&self, v: u64) -> Mod4x62 {
        Mod4x62::from_u64(v, &self.ctx)
    }
    #[inline(always)]
    fn signed_weight(&self, v: i64, _require_nonneg: bool) -> Result<Mod4x62, ExecError> {
        if v < 0 {
            return Err(ExecError::NegativeWeight);
        }
        Ok(Mod4x62::from_u64(v as u64, &self.ctx))
    }
    #[inline(always)]
    fn add_assign(&self, dst: &mut Mod4x62, src: &Mod4x62) -> Result<(), ExecError> {
        *dst = dst.add(*src, &self.ctx);
        Ok(())
    }
    #[inline(always)]
    fn mul(&self, a: &Mod4x62, b: &Mod4x62) -> Result<Mod4x62, ExecError> {
        Ok(a.mul(*b, &self.ctx))
    }
}

/// Arbitrary-precision signed `BigInt` semiring (fallback for signed weights or explicit non-CRT).
#[derive(Clone, Copy)]
pub struct ExactBigIntSemiring;

impl NativeSemiring for ExactBigIntSemiring {
    type Val = BigInt;

    fn zero(&self) -> BigInt {
        BigInt::zero()
    }
    fn one(&self) -> BigInt {
        BigInt::from(1u32)
    }
    fn is_zero(&self, v: &BigInt) -> bool {
        v.is_zero()
    }
    fn unsigned_weight(&self, v: u64) -> BigInt {
        BigInt::from(v)
    }
    fn signed_weight(&self, v: i64, require_nonneg: bool) -> Result<BigInt, ExecError> {
        if require_nonneg && v < 0 {
            return Err(ExecError::NegativeWeight);
        }
        Ok(BigInt::from(v))
    }
    fn add_assign(&self, dst: &mut BigInt, src: &BigInt) -> Result<(), ExecError> {
        *dst += src;
        Ok(())
    }
    fn mul(&self, a: &BigInt, b: &BigInt) -> Result<BigInt, ExecError> {
        Ok(a * b)
    }
}

// ---------------------------------------------------------------------------
// Contiguous Arena HashMap for arbitrary-arity i64 tuple keys (zero per-state alloc)
// ---------------------------------------------------------------------------

#[inline(always)]
fn hash_i64_slice(slice: &[i64]) -> u64 {
    let mut h = FxHasher::default();
    for &x in slice {
        h.write_i64(x);
    }
    h.finish()
}

pub struct ArenaMap<V> {
    pub arity: usize,
    pub keys: Vec<i64>,
    pub vals: Vec<V>,
    table: HashTable<u32>,
}

impl<V> ArenaMap<V> {
    pub fn with_capacity(arity: usize, cap: usize) -> Self {
        Self {
            arity,
            keys: Vec::with_capacity(cap * arity),
            vals: Vec::with_capacity(cap),
            table: HashTable::with_capacity(cap),
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.vals.len()
    }

    #[inline(always)]
    pub fn key_slice(&self, idx: usize) -> &[i64] {
        let start = idx * self.arity;
        &self.keys[start..start + self.arity]
    }

    /// Insert or accumulate `val` for `key`. Returns `true` if merged into existing key.
    #[inline(always)]
    pub fn insert_add<S: NativeSemiring<Val = V>>(
        &mut self,
        key: &[i64],
        val: V,
        sr: &S,
    ) -> Result<bool, ExecError> {
        let h = hash_i64_slice(key);
        let arity = self.arity;
        let keys_ref = &self.keys;
        if let Some(&idx) = self.table.find(h, |&row| {
            let s = (row as usize) * arity;
            &keys_ref[s..s + arity] == key
        }) {
            sr.add_assign(&mut self.vals[idx as usize], &val)?;
            Ok(true)
        } else {
            let new_idx = u32::try_from(self.vals.len()).map_err(|_| ExecError::Overflow)?;
            self.keys.extend_from_slice(key);
            self.vals.push(val);
            let keys_ref2 = &self.keys;
            self.table.insert_unique(h, new_idx, |&row| {
                let s = (row as usize) * arity;
                hash_i64_slice(&keys_ref2[s..s + arity])
            });
            Ok(false)
        }
    }
}

// ---------------------------------------------------------------------------
// 4-Tier Frontier Container
// ---------------------------------------------------------------------------

type FxMap64<V> = HashMap<u64, V, FxBuildHasher>;
type FxMap128<V> = HashMap<u128, V, FxBuildHasher>;

pub enum Frontier<V> {
    Empty {
        has_val: bool,
        val: V,
    },
    Dense64 {
        vals: Vec<V>,
        active: Vec<u32>,
        #[allow(dead_code)]
        seen_bits: Vec<u64>,
    },
    Map64(FxMap64<V>),
    Map128(FxMap128<V>),
    Arena(ArenaMap<V>),
}

impl<V: Clone> Frontier<V> {
    fn len(&self) -> usize {
        match self {
            Frontier::Empty { has_val, .. } => usize::from(*has_val),
            Frontier::Dense64 { active, .. } => active.len(),
            Frontier::Map64(m) => m.len(),
            Frontier::Map128(m) => m.len(),
            Frontier::Arena(a) => a.len(),
        }
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn scale<S: NativeSemiring<Val = V>>(&mut self, factor: &V, sr: &S) -> Result<(), ExecError> {
        let scale = |v: &mut V| {
            *v = sr.mul(v, factor)?;
            Ok(())
        };
        match self {
            Self::Empty { has_val: true, val } => scale(val),
            Self::Empty { .. } => Ok(()),
            Self::Dense64 { vals, active, .. } => active.iter().try_for_each(|&idx| {
                let val = &mut vals[idx as usize];
                if !sr.is_zero(val) {
                    scale(val)?;
                }
                Ok(())
            }),
            Self::Map64(m) => m.values_mut().try_for_each(scale),
            Self::Map128(m) => m.values_mut().try_for_each(scale),
            Self::Arena(a) => a.vals.iter_mut().try_for_each(scale),
        }
    }
}

/// Output accumulator matching a step's `out_layout`.
enum OutFrontier<V> {
    Empty {
        has_val: bool,
        val: V,
    },
    Dense64 {
        vals: Vec<V>,
        active: Vec<u32>,
        #[allow(dead_code)]
        seen_bits: Vec<u64>,
    },
    Map64(FxMap64<V>),
    Map128(FxMap128<V>),
    Arena(ArenaMap<V>),
}

impl<V: Clone> OutFrontier<V> {
    fn new<S: NativeSemiring<Val = V>>(layout: &KeyLayout, est_cap: usize, sr: &S) -> Self {
        match layout {
            KeyLayout::Empty => OutFrontier::Empty {
                has_val: false,
                val: sr.zero(),
            },
            KeyLayout::Packed64 {
                total_bits,
                allow_dense,
                ..
            } => {
                // A full-word hash key has no representable dense table size.
                let table_sz = if *allow_dense {
                    1usize << *total_bits
                } else {
                    0
                };
                // Use flat dense direct-indexed array when small or sufficiently dense!
                if *allow_dense && (table_sz <= 4096 || est_cap.saturating_mul(3) >= table_sz) {
                    let words = (table_sz + 63) >> 6;
                    OutFrontier::Dense64 {
                        vals: vec![sr.zero(); table_sz],
                        active: Vec::with_capacity(est_cap.min(table_sz)),
                        seen_bits: vec![0u64; words],
                    }
                } else {
                    OutFrontier::Map64(HashMap::with_capacity_and_hasher(
                        est_cap.min(1 << 20),
                        FxBuildHasher,
                    ))
                }
            }
            KeyLayout::Packed128 { .. } => OutFrontier::Map128(HashMap::with_capacity_and_hasher(
                est_cap.min(1 << 20),
                FxBuildHasher,
            )),
            KeyLayout::Arena { arity } => {
                OutFrontier::Arena(ArenaMap::with_capacity(*arity, est_cap.min(1 << 20)))
            }
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        match self {
            OutFrontier::Empty { has_val, .. } => usize::from(*has_val),
            OutFrontier::Dense64 { active, .. } => active.len(),
            OutFrontier::Map64(m) => m.len(),
            OutFrontier::Map128(m) => m.len(),
            OutFrontier::Arena(a) => a.len(),
        }
    }

    #[inline(always)]
    fn insert_packed64<S: NativeSemiring<Val = V>>(
        &mut self,
        key: u64,
        val: V,
        sr: &S,
    ) -> Result<bool, ExecError> {
        match self {
            OutFrontier::Dense64 {
                vals,
                active,
                seen_bits,
            } => {
                let idx = key as usize;
                let w = idx >> 6;
                let bit = 1u64 << (idx & 63);
                if (seen_bits[w] & bit) == 0 {
                    seen_bits[w] |= bit;
                    active.push(idx as u32);
                    vals[idx] = val;
                    Ok(false)
                } else {
                    sr.add_assign(&mut vals[idx], &val)?;
                    Ok(true)
                }
            }
            OutFrontier::Map64(m) => {
                if let Some(existing) = m.get_mut(&key) {
                    sr.add_assign(existing, &val)?;
                    Ok(true)
                } else {
                    m.insert(key, val);
                    Ok(false)
                }
            }
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    fn insert_from_regs<S: NativeSemiring<Val = V>>(
        &mut self,
        layout: &KeyLayout,
        keep: &[u16],
        regs: &[i64],
        scratch_key: &mut [i64],
        val: V,
        sr: &S,
    ) -> Result<bool, ExecError> {
        match layout {
            KeyLayout::Empty => match self {
                OutFrontier::Empty { has_val, val: dst } => {
                    if *has_val {
                        sr.add_assign(dst, &val)?;
                        Ok(true)
                    } else {
                        *has_val = true;
                        *dst = val;
                        Ok(false)
                    }
                }
                _ => unreachable!(),
            },
            KeyLayout::Packed64 { slots, .. } => {
                let key = pack_u64(slots, keep, regs)?;
                self.insert_packed64(key, val, sr)
            }
            KeyLayout::Packed128 { slots, .. } => {
                let key = pack_u128(slots, keep, regs)?;
                match self {
                    OutFrontier::Map128(m) => {
                        if let Some(existing) = m.get_mut(&key) {
                            sr.add_assign(existing, &val)?;
                            Ok(true)
                        } else {
                            m.insert(key, val);
                            Ok(false)
                        }
                    }
                    _ => unreachable!(),
                }
            }
            KeyLayout::Arena { arity } => {
                for (i, &r) in keep.iter().enumerate() {
                    scratch_key[i] = regs[r as usize];
                }
                match self {
                    OutFrontier::Arena(a) => a.insert_add(&scratch_key[..*arity], val, sr),
                    _ => unreachable!(),
                }
            }
        }
    }

    fn finish(self) -> Frontier<V> {
        match self {
            OutFrontier::Empty { has_val, val } => Frontier::Empty { has_val, val },
            OutFrontier::Dense64 {
                vals,
                active,
                seen_bits,
            } => Frontier::Dense64 {
                vals,
                active,
                seen_bits,
            },
            OutFrontier::Map64(m) => Frontier::Map64(m),
            OutFrontier::Map128(m) => Frontier::Map128(m),
            OutFrontier::Arena(a) => Frontier::Arena(a),
        }
    }
}

#[inline(always)]
fn pack_u64(slots: &[SlotPack], keep: &[u16], regs: &[i64]) -> Result<u64, ExecError> {
    let mut key: u64 = 0;
    for (slot_idx, &reg_idx) in keep.iter().enumerate() {
        let sp = &slots[slot_idx];
        let v = regs[reg_idx as usize];
        let delta = (v as i128) - (sp.offset as i128);
        if delta < 0 || delta > sp.span as i128 {
            return Err(ExecError::PackRangeOverflow);
        }
        key |= (delta as u64) << sp.shift;
    }
    Ok(key)
}

#[inline(always)]
fn pack_u128(slots: &[SlotPack], keep: &[u16], regs: &[i64]) -> Result<u128, ExecError> {
    let mut key: u128 = 0;
    for (slot_idx, &reg_idx) in keep.iter().enumerate() {
        let sp = &slots[slot_idx];
        let v = regs[reg_idx as usize];
        let delta = (v as i128) - (sp.offset as i128);
        if delta < 0 || delta > sp.span as i128 {
            return Err(ExecError::PackRangeOverflow);
        }
        key |= (delta as u128) << sp.shift;
    }
    Ok(key)
}

#[inline(always)]
fn unpack_u64(slots: &[SlotPack], key: u64, regs: &mut [i64]) {
    for (i, sp) in slots.iter().enumerate() {
        regs[i] = sp.offset.wrapping_add(((key >> sp.shift) & sp.mask) as i64);
    }
}

#[inline(always)]
fn unpack_u128(slots: &[SlotPack], key: u128, regs: &mut [i64]) {
    for (i, sp) in slots.iter().enumerate() {
        regs[i] = sp
            .offset
            .wrapping_add((((key >> sp.shift) as u64) & sp.mask) as i64);
    }
}

/// Iterate every `(regs[0..n_in], &val)` entry in `frontier` with zero allocation.
#[inline(always)]
fn for_each_state<V: Clone, S: NativeSemiring<Val = V>, F>(
    frontier: &Frontier<V>,
    in_layout: &KeyLayout,
    regs: &mut [i64],
    sr: &S,
    mut body: F,
) -> Result<(), ExecError>
where
    F: FnMut(&mut [i64], &V) -> Result<(), ExecError>,
{
    if frontier.is_empty() {
        return Ok(());
    }
    match (frontier, in_layout) {
        (Frontier::Empty { has_val, val }, KeyLayout::Empty) => {
            if *has_val && !sr.is_zero(val) {
                body(regs, val)?;
            }
        }
        (Frontier::Dense64 { vals, active, .. }, KeyLayout::Packed64 { slots, .. }) => {
            for &idx in active {
                let v = &vals[idx as usize];
                if sr.is_zero(v) {
                    continue;
                }
                unpack_u64(slots, idx as u64, regs);
                body(regs, v)?;
            }
        }
        (Frontier::Map64(m), KeyLayout::Packed64 { slots, .. }) => {
            for (&k, v) in m.iter() {
                if sr.is_zero(v) {
                    continue;
                }
                unpack_u64(slots, k, regs);
                body(regs, v)?;
            }
        }
        (Frontier::Map128(m), KeyLayout::Packed128 { slots, .. }) => {
            for (&k, v) in m.iter() {
                if sr.is_zero(v) {
                    continue;
                }
                unpack_u128(slots, k, regs);
                body(regs, v)?;
            }
        }
        (Frontier::Arena(a), KeyLayout::Arena { arity }) => {
            let ar = *arity;
            for i in 0..a.len() {
                let v = &a.vals[i];
                if sr.is_zero(v) {
                    continue;
                }
                regs[..ar].copy_from_slice(a.key_slice(i));
                body(regs, v)?;
            }
        }
        _ => unreachable!("Mismatched frontier storage and input KeyLayout"),
    }
    Ok(())
}

/// Core generic forward pass over any `NativeSemiring`.
pub fn execute_forward<S: NativeSemiring>(
    prog: &NativeProgram,
    sr: &S,
    require_nonneg: bool,
    max_frontier_states: Option<usize>,
) -> Result<(Frontier<S::Val>, NativeStats), ExecError> {
    let mut stats = NativeStats::default();
    let mut frontier: Frontier<S::Val> = Frontier::Empty {
        has_val: true,
        val: sr.one(),
    };
    let mut cur_layout = KeyLayout::Empty;
    stats.observe(1);

    // Reusable stack/heap register & key buffers (allocated once for the whole sweep).
    let max_regs = prog
        .steps
        .iter()
        .map(|s| match s {
            NativeStep::Choose { n_in, .. } => n_in + 1,
            NativeStep::FusedChain { num_regs, .. } => *num_regs,
            NativeStep::ConstWeight { .. } => 1,
        })
        .max()
        .unwrap_or(1)
        .max(1);
    let max_arity = prog
        .steps
        .iter()
        .map(|s| match s {
            NativeStep::Choose { out_layout, .. }
            | NativeStep::FusedChain { out_layout, .. }
            | NativeStep::ConstWeight { out_layout, .. } => out_layout.arity(),
        })
        .max()
        .unwrap_or(0);

    let mut regs: Vec<i64> = vec![0i64; max_regs];
    let mut scratch_key: Vec<i64> = vec![0i64; max_arity.max(1)];

    for step in &prog.steps {
        if frontier.is_empty() {
            return Ok((frontier, stats));
        }

        match step {
            NativeStep::ConstWeight {
                weight, out_layout, ..
            } => {
                let cw = sr.unsigned_weight(*weight);
                if sr.is_zero(&cw) {
                    stats.record_step(0, 0, 0);
                    frontier = OutFrontier::new(out_layout, 0, sr).finish();
                    cur_layout = out_layout.clone();
                    continue;
                }
                if *weight != 1 {
                    frontier.scale(&cw, sr)?;
                }
                let n = frontier.len();
                stats.record_step(n as u64, 0, n);
            }

            NativeStep::Choose {
                orig_step_idx,
                domain,
                weights,
                all_unit,
                distinct,
                n_in,
                keep,
                is_append,
                is_identity,
                out_layout,
            } => {
                // Convert active (val, semiring_weight) pairs once for this step
                let mut active: SmallVec<[(i64, S::Val); 16]> =
                    SmallVec::with_capacity(domain.len());
                if *all_unit {
                    let one = sr.one();
                    if !sr.is_zero(&one) {
                        for &val in domain {
                            active.push((val, one.clone()));
                        }
                    }
                } else {
                    for (&val, &w) in domain.iter().zip(weights.iter()) {
                        let cw = sr.unsigned_weight(w);
                        if !sr.is_zero(&cw) {
                            active.push((val, cw));
                        }
                    }
                }

                if active.is_empty() {
                    stats.record_step(0, 0, 0);
                    frontier = OutFrontier::new(out_layout, 0, sr).finish();
                    cur_layout = out_layout.clone();
                    continue;
                }

                // An unused choice contributes its full mass to every existing state.
                if *is_identity && &cur_layout == out_layout {
                    let mut total_w = sr.zero();
                    for (_, w) in &active {
                        sr.add_assign(&mut total_w, w)?;
                    }
                    let n_act = active.len() as u64;
                    let n_in_states = frontier.len() as u64;
                    if sr.is_zero(&total_w) {
                        stats.record_step(0, 0, 0);
                        frontier = OutFrontier::new(out_layout, 0, sr).finish();
                        cur_layout = out_layout.clone();
                        continue;
                    }
                    frontier.scale(&total_w, sr)?;
                    stats.record_step(
                        n_in_states * n_act,
                        n_in_states * n_act.saturating_sub(1),
                        frontier.len(),
                    );
                    continue;
                }

                // Fast path: Empty output (sum all masses * sum(active_weights))
                if matches!(out_layout, KeyLayout::Empty) {
                    let mut total_w = sr.zero();
                    for (_, w) in &active {
                        sr.add_assign(&mut total_w, w)?;
                    }
                    let mut sum_in = sr.zero();
                    let mut count_in: u64 = 0;
                    for_each_state(&frontier, &cur_layout, &mut regs, sr, |_r, sw| {
                        sr.add_assign(&mut sum_in, sw)?;
                        count_in += 1;
                        Ok(())
                    })?;
                    let final_w = sr.mul(&sum_in, &total_w)?;
                    let has_val = !sr.is_zero(&final_w);
                    let exp_n = count_in * (active.len() as u64);
                    stats.record_step(
                        exp_n,
                        exp_n.saturating_sub(u64::from(has_val)),
                        usize::from(has_val),
                    );
                    frontier = Frontier::Empty {
                        has_val,
                        val: final_w,
                    };
                    cur_layout = KeyLayout::Empty;
                    continue;
                }

                let est_cap = frontier
                    .len()
                    .saturating_mul(active.len())
                    .min(max_frontier_states.unwrap_or(usize::MAX));
                let mut nxt = OutFrontier::new(out_layout, est_cap, sr);
                let mut expanded: u64 = 0;
                let mut merged: u64 = 0;
                let val_reg = *n_in;
                let unit = *all_unit;

                // Ultra-fast zero-unpack append path: Packed64 -> Packed64 with matching prefix slots!
                let direct_append_slot: Option<SlotPack> = if *is_append && *distinct {
                    match (&cur_layout, out_layout) {
                        (
                            KeyLayout::Packed64 { slots: in_s, .. },
                            KeyLayout::Packed64 { slots: out_s, .. },
                        ) if out_s.len() == in_s.len() + 1
                            && in_s.iter().zip(out_s.iter()).all(|(a, b)| {
                                a.offset == b.offset && a.shift == b.shift && a.mask == b.mask
                            }) =>
                        {
                            Some(out_s[in_s.len()])
                        }
                        (KeyLayout::Empty, KeyLayout::Packed64 { slots: out_s, .. })
                            if out_s.len() == 1 =>
                        {
                            Some(out_s[0])
                        }
                        _ => None,
                    }
                } else {
                    None
                };

                if let Some(new_sp) = direct_append_slot {
                    // Pre-compute shifted deltas for every active domain value once!
                    let mut shifted_active: SmallVec<[(u64, S::Val); 16]> =
                        SmallVec::with_capacity(active.len());
                    for (dom_val, vw) in &active {
                        let delta = (*dom_val as i128) - (new_sp.offset as i128);
                        if delta < 0 || delta > new_sp.span as i128 {
                            return Err(ExecError::PackRangeOverflow);
                        }
                        shifted_active.push(((delta as u64) << new_sp.shift, vw.clone()));
                    }
                    let mut emit = |in_key: u64, sw: &S::Val| -> Result<(), ExecError> {
                        for (shifted, vw) in &shifted_active {
                            let nw = if unit { sw.clone() } else { sr.mul(sw, vw)? };
                            if sr.is_zero(&nw) {
                                continue;
                            }
                            let out_key = in_key | *shifted;
                            let _ = nxt.insert_packed64(out_key, nw, sr)?;
                            expanded += 1;
                            if let Some(cap) = max_frontier_states {
                                if nxt.len() > cap {
                                    return Err(ExecError::FrontierTooWide {
                                        step_idx: *orig_step_idx,
                                        actual_states: nxt.len(),
                                    });
                                }
                            }
                        }
                        Ok(())
                    };
                    match &frontier {
                        Frontier::Empty { has_val, val } => {
                            if *has_val && !sr.is_zero(val) {
                                emit(0, val)?;
                            }
                        }
                        Frontier::Dense64 {
                            vals, active: act, ..
                        } => {
                            for &idx in act {
                                let sw = &vals[idx as usize];
                                if !sr.is_zero(sw) {
                                    emit(idx as u64, sw)?;
                                }
                            }
                        }
                        Frontier::Map64(m) => {
                            for (&k, sw) in m.iter() {
                                if !sr.is_zero(sw) {
                                    emit(k, sw)?;
                                }
                            }
                        }
                        _ => unreachable!(),
                    }
                    let out_len = nxt.len();
                    stats.record_step(expanded, 0, out_len);
                    frontier = nxt.finish();
                    cur_layout = out_layout.clone();
                    continue;
                }

                for_each_state(&frontier, &cur_layout, &mut regs, sr, |r, sw| {
                    for (dom_val, vw) in &active {
                        let nw = if unit { sw.clone() } else { sr.mul(sw, vw)? };
                        if sr.is_zero(&nw) {
                            continue;
                        }
                        r[val_reg] = *dom_val;
                        let did_merge =
                            nxt.insert_from_regs(out_layout, keep, r, &mut scratch_key, nw, sr)?;
                        expanded += 1;
                        if did_merge {
                            merged += 1;
                        }
                        if let Some(cap) = max_frontier_states {
                            if nxt.len() > cap {
                                return Err(ExecError::FrontierTooWide {
                                    step_idx: *orig_step_idx,
                                    actual_states: nxt.len(),
                                });
                            }
                        }
                    }
                    Ok(())
                })?;

                let out_len = nxt.len();
                stats.record_step(expanded, merged, out_len);
                frontier = nxt.finish();
                cur_layout = out_layout.clone();
            }

            NativeStep::FusedChain {
                orig_step_idx,
                n_in,
                ops,
                keep,
                pure_filter_identity,
                out_layout,
                ..
            } => {
                let est_cap = frontier.len();
                let mut nxt = OutFrontier::new(out_layout, est_cap, sr);
                let mut expanded: u64 = 0;
                let mut merged: u64 = 0;
                let n_in_val = *n_in;
                let is_filter_id = *pure_filter_identity;

                for_each_state(&frontier, &cur_layout, &mut regs, sr, |r, sw| {
                    let mut cur_w = sw.clone();
                    let mut reg_ptr = n_in_val;
                    let mut alive = true;

                    for op in ops {
                        match op {
                            NativeOp::Require(arg) => {
                                if arg.read(r) == 0 {
                                    alive = false;
                                    break;
                                }
                            }
                            NativeOp::Weight(arg) => {
                                let w_i64 = arg.read(r);
                                let cw = sr.signed_weight(w_i64, require_nonneg)?;
                                if sr.is_zero(&cw) {
                                    alive = false;
                                    break;
                                }
                                cur_w = sr.mul(&cur_w, &cw)?;
                                if sr.is_zero(&cur_w) {
                                    alive = false;
                                    break;
                                }
                            }
                            _ => {
                                let res =
                                    eval_native_op(op, r, &prog.prior_tables, &prog.lut_tables)?;
                                r[reg_ptr] = res;
                                reg_ptr += 1;
                            }
                        }
                    }

                    if alive {
                        let did_merge =
                            nxt.insert_from_regs(out_layout, keep, r, &mut scratch_key, cur_w, sr)?;
                        expanded += 1;
                        if !is_filter_id && did_merge {
                            merged += 1;
                        }
                        if let Some(cap) = max_frontier_states {
                            if nxt.len() > cap {
                                return Err(ExecError::FrontierTooWide {
                                    step_idx: *orig_step_idx,
                                    actual_states: nxt.len(),
                                });
                            }
                        }
                    }
                    Ok(())
                })?;

                let out_len = nxt.len();
                stats.record_step(expanded, merged, out_len);
                frontier = nxt.finish();
                cur_layout = out_layout.clone();
            }
        }
    }

    Ok((frontier, stats))
}

type Entries<V> = Vec<(Vec<i64>, V)>;

/// Extract `(Vec<i64> key, V val)` entries from a finished `Frontier<V>`.
pub fn extract_entries<V: Clone, S: NativeSemiring<Val = V>>(
    frontier: &Frontier<V>,
    layout: &KeyLayout,
    sr: &S,
) -> Entries<V> {
    let arity = layout.arity();
    let mut regs = vec![0i64; arity.max(1)];
    let mut out = Vec::with_capacity(frontier.len());
    let _ = for_each_state(frontier, layout, &mut regs, sr, |r, v| {
        out.push((r[..arity].to_vec(), v.clone()));
        Ok(())
    });
    out
}

/// Extract scalar result from a `KeyLayout::Empty` frontier.
pub fn extract_scalar<V: Clone, S: NativeSemiring<Val = V>>(frontier: &Frontier<V>, sr: &S) -> V {
    match frontier {
        Frontier::Empty { has_val, val } if *has_val => val.clone(),
        _ => sr.zero(),
    }
}

/// Execute exact multi-prime CRT count (or distribution!) using 4x62-bit SIMD lanes
/// parallelized across prime chunks with Rayon.
pub fn execute_crt_scalar(
    prog: &NativeProgram,
    upper_bound: &BigUint,
    require_nonneg: bool,
    max_frontier_states: Option<usize>,
) -> Result<(BigUint, NativeStats, usize), ExecError> {
    let primes = select_62bit_primes_for_bound(upper_bound);
    let num_primes = primes.len();

    // Pad primes to chunks of 4 using extra verified primes (never reused!)
    let n_chunks = num_primes.div_ceil(4);
    let padded_primes = if n_chunks * 4 > num_primes {
        crate::crt::get_62bit_primes(n_chunks * 4)
    } else {
        primes.clone()
    };

    let chunks: Vec<[u64; 4]> = (0..n_chunks)
        .map(|c| {
            [
                padded_primes[4 * c],
                padded_primes[4 * c + 1],
                padded_primes[4 * c + 2],
                padded_primes[4 * c + 3],
            ]
        })
        .collect();

    // Run chunks in parallel with Rayon when > 1 chunk (each chunk handles 248 bits!)
    let chunk_results: Result<Vec<(Mod4x62, NativeStats)>, ExecError> = if chunks.len() == 1 {
        let sr = SimdMod4x62Semiring {
            ctx: Mod4x62Ctx { primes: chunks[0] },
        };
        let (f, st) = execute_forward(prog, &sr, require_nonneg, max_frontier_states)?;
        Ok(vec![(extract_scalar(&f, &sr), st)])
    } else {
        chunks
            .par_iter()
            .map(|&chunk_p| {
                let sr = SimdMod4x62Semiring {
                    ctx: Mod4x62Ctx { primes: chunk_p },
                };
                let (f, st) = execute_forward(prog, &sr, require_nonneg, max_frontier_states)?;
                Ok((extract_scalar(&f, &sr), st))
            })
            .collect()
    };

    let chunk_results = chunk_results?;
    let mut residues = Vec::with_capacity(num_primes);
    let mut agg_stats = NativeStats::default();
    for (val4, st) in chunk_results {
        if st.peak_frontier_states > agg_stats.peak_frontier_states {
            agg_stats.peak_frontier_states = st.peak_frontier_states;
        }
        agg_stats.total_expanded_states += st.total_expanded_states;
        agg_stats.total_merged_states += st.total_merged_states;
        for lane in 0..4 {
            if residues.len() < num_primes {
                residues.push(val4.lanes[lane]);
            }
        }
    }

    let plan = GarnerPlan::new(primes);
    let exact = plan.reconstruct(&residues);
    Ok((exact, agg_stats, num_primes))
}

/// Execute exact multi-prime CRT distribution (returning `Vec<(Vec<i64>, BigUint)>`)
/// using 4x62-bit SIMD lanes + Rayon across prime chunks and Garner reconstruction.
pub fn execute_crt_dist(
    prog: &NativeProgram,
    upper_bound: &BigUint,
    require_nonneg: bool,
    max_frontier_states: Option<usize>,
) -> Result<(Entries<BigUint>, NativeStats, usize), ExecError> {
    let primes = select_62bit_primes_for_bound(upper_bound);
    let num_primes = primes.len();
    let n_chunks = num_primes.div_ceil(4);
    let padded_primes = if n_chunks * 4 > num_primes {
        crate::crt::get_62bit_primes(n_chunks * 4)
    } else {
        primes.clone()
    };
    let chunks: Vec<[u64; 4]> = (0..n_chunks)
        .map(|c| {
            [
                padded_primes[4 * c],
                padded_primes[4 * c + 1],
                padded_primes[4 * c + 2],
                padded_primes[4 * c + 3],
            ]
        })
        .collect();

    let chunk_results: Result<Vec<(Entries<Mod4x62>, NativeStats)>, ExecError> =
        if chunks.len() == 1 {
            let sr = SimdMod4x62Semiring {
                ctx: Mod4x62Ctx { primes: chunks[0] },
            };
            let (f, st) = execute_forward(prog, &sr, require_nonneg, max_frontier_states)?;
            Ok(vec![(extract_entries(&f, &prog.final_layout, &sr), st)])
        } else {
            chunks
                .par_iter()
                .map(|&chunk_p| {
                    let sr = SimdMod4x62Semiring {
                        ctx: Mod4x62Ctx { primes: chunk_p },
                    };
                    let (f, st) = execute_forward(prog, &sr, require_nonneg, max_frontier_states)?;
                    Ok((extract_entries(&f, &prog.final_layout, &sr), st))
                })
                .collect()
        };

    let chunk_results = chunk_results?;
    let mut agg_stats = NativeStats::default();
    let mut by_key: HashMap<Vec<i64>, Vec<u64>, FxBuildHasher> = HashMap::default();

    for (chunk_idx, (entries, st)) in chunk_results.into_iter().enumerate() {
        if st.peak_frontier_states > agg_stats.peak_frontier_states {
            agg_stats.peak_frontier_states = st.peak_frontier_states;
        }
        agg_stats.total_expanded_states += st.total_expanded_states;
        agg_stats.total_merged_states += st.total_merged_states;

        for (k, val4) in entries {
            let res_vec = by_key.entry(k).or_insert_with(|| vec![0u64; num_primes]);
            for lane in 0..4 {
                let p_idx = 4 * chunk_idx + lane;
                if p_idx < num_primes {
                    res_vec[p_idx] = val4.lanes[lane];
                }
            }
        }
    }

    let plan = GarnerPlan::new(primes);
    let pairs: Vec<(Vec<i64>, Vec<u64>)> = by_key.into_iter().collect();
    let reconstructed: Entries<BigUint> = if pairs.len() > 256 {
        pairs
            .into_par_iter()
            .filter_map(|(k, r)| {
                let v = plan.reconstruct(&r);
                if v.is_zero() {
                    None
                } else {
                    Some((k, v))
                }
            })
            .collect()
    } else {
        pairs
            .into_iter()
            .filter_map(|(k, r)| {
                let v = plan.reconstruct(&r);
                if v.is_zero() {
                    None
                } else {
                    Some((k, v))
                }
            })
            .collect()
    };

    Ok((reconstructed, agg_stats, num_primes))
}

/// Execute multiple sliced `NativeProgram`s in parallel with Rayon (exact scalar sum).
pub fn execute_sliced_scalar_parallel(
    programs: &[NativeProgram],
    slice_weights: &[BigUint],
    upper_bound: Option<&BigUint>,
    mod_p: Option<u64>,
    require_nonneg: bool,
    max_frontier_states: Option<usize>,
) -> Result<(BigInt, NativeStats), ExecError> {
    if programs.len() != slice_weights.len()
        || programs
            .iter()
            .any(|p| !matches!(p.final_layout, KeyLayout::Empty))
    {
        return Err(ExecError::OutOfBounds);
    }
    if let Some(m) = mod_p {
        if m == 0 {
            return Err(ExecError::DivByZero);
        }
        let sr = ModU64Semiring { modulus: m };
        let results: Result<Vec<(u64, NativeStats)>, ExecError> = programs
            .par_iter()
            .enumerate()
            .map(|(idx, prog)| {
                let (f, st) = execute_forward(prog, &sr, require_nonneg, max_frontier_states)?;
                let raw = extract_scalar(&f, &sr);
                let sw = (&slice_weights[idx] % m).to_u64_digits();
                let sw_u64 = if sw.is_empty() { 0 } else { sw[0] };
                Ok((mul_mod(raw, sw_u64, m), st))
            })
            .collect();
        let results = results?;
        let mut total = 0u64;
        let mut agg = NativeStats::default();
        for (val, st) in results {
            sr.add_assign(&mut total, &val)?;
            agg.peak_frontier_states = agg.peak_frontier_states.max(st.peak_frontier_states);
            agg.total_expanded_states += st.total_expanded_states;
            agg.total_merged_states += st.total_merged_states;
        }
        return Ok((BigInt::from(total), agg));
    }

    let fits_u128 = upper_bound.is_some_and(|b| b.bits() <= 128);
    let results: Result<Vec<(BigInt, NativeStats)>, ExecError> = programs
        .par_iter()
        .enumerate()
        .map(|(idx, prog)| {
            if fits_u128 {
                let sr = ExactU128Semiring;
                match execute_forward(prog, &sr, require_nonneg, max_frontier_states) {
                    Ok((f, st)) => {
                        let raw = BigUint::from(extract_scalar(&f, &sr));
                        return Ok((BigInt::from(raw * &slice_weights[idx]), st));
                    }
                    Err(ExecError::Overflow) => {} // Retry with bounded CRT below.
                    Err(err) => return Err(err),
                }
            }
            if let Some(ub) = upper_bound {
                let (raw, st, _) =
                    execute_crt_scalar(prog, ub, require_nonneg, max_frontier_states)?;
                Ok((BigInt::from(raw * &slice_weights[idx]), st))
            } else {
                let sr = ExactBigIntSemiring;
                let (f, st) = execute_forward(prog, &sr, require_nonneg, max_frontier_states)?;
                // Dynamic count weights can be negative even for nonnegative slice weights.
                let (sign, raw) = extract_scalar(&f, &sr).into_parts();
                Ok((BigInt::from_biguint(sign, raw * &slice_weights[idx]), st))
            }
        })
        .collect();

    let results = results?;
    let mut total = BigInt::zero();
    let mut agg = NativeStats::default();
    for (val, st) in results {
        total += val;
        agg.peak_frontier_states = agg.peak_frontier_states.max(st.peak_frontier_states);
        agg.total_expanded_states += st.total_expanded_states;
        agg.total_merged_states += st.total_merged_states;
    }
    Ok((total, agg))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Operand;

    #[test]
    fn crt_distribution_preserves_keys_missing_from_a_whole_prime_chunk() {
        let layout = KeyLayout::from_ranges(&[(true, 0, 1)]);
        let mut steps = vec![NativeStep::Choose {
            orig_step_idx: 0,
            domain: vec![0, 1],
            weights: vec![1, 1],
            all_unit: true,
            distinct: true,
            n_in: 0,
            keep: smallvec::smallvec![0],
            is_append: true,
            is_identity: false,
            out_layout: layout.clone(),
        }];
        let mut mass = BigUint::from(1u32);
        // Each dropped choice multiplies both live masses by p. The first four
        // lanes see no surviving keys, but a fifth prime recovers the counts.
        for p in crate::crt::get_62bit_primes(4) {
            steps.push(NativeStep::Choose {
                orig_step_idx: steps.len(),
                domain: vec![0, 0],
                weights: vec![1, p - 1],
                all_unit: false,
                distinct: false,
                n_in: 1,
                keep: smallvec::smallvec![0],
                is_append: false,
                is_identity: true,
                out_layout: layout.clone(),
            });
            mass *= p;
        }
        let prog = NativeProgram {
            steps,
            prior_tables: vec![],
            lut_tables: vec![],
            final_layout: layout,
        };
        assert!(prog.validate());
        let (mut entries, _, n) = execute_crt_dist(&prog, &(&mass * 2u32), false, None).unwrap();
        entries.sort();
        assert_eq!(n, 5);
        assert_eq!(entries, vec![(vec![0], mass.clone()), (vec![1], mass)]);
    }

    #[test]
    fn signed_slice_totals_keep_their_sign() {
        let leaf = |w| NativeProgram {
            steps: vec![NativeStep::FusedChain {
                orig_step_idx: 0,
                n_in: 0,
                num_regs: 0,
                ops: vec![NativeOp::Weight(Operand::Const(w))],
                keep: SmallVec::new(),
                pure_filter_identity: true,
                out_layout: KeyLayout::Empty,
            }],
            prior_tables: vec![],
            lut_tables: vec![],
            final_layout: KeyLayout::Empty,
        };
        let leaves = [leaf(-4), leaf(3)];
        let weights = [BigUint::from(2u32), BigUint::from(1u32)];
        let run = |m| execute_sliced_scalar_parallel(&leaves, &weights, None, m, false, None);
        assert_eq!(run(None).unwrap().0, BigInt::from(-5));
        assert_eq!(run(Some(7)).unwrap().0, BigInt::from(2));
    }

    #[test]
    fn packed_keys_can_fill_the_word_and_end_with_a_constant() {
        for n in [2, 4] {
            let mut ranges = vec![(true, 0, u32::MAX as i64); n];
            ranges.push((true, -7, -7));
            let layout = KeyLayout::from_ranges(&ranges);
            let sr = ExactU128Semiring;
            let mut out = OutFrontier::new(&layout, 1, &sr);
            let keep: Vec<u16> = (0..=n as u16).collect();
            let regs: Vec<_> = ranges.iter().map(|&(_, _, hi)| hi).collect();
            out.insert_from_regs(&layout, &keep, &regs, &mut [], 1, &sr)
                .unwrap();
            assert_eq!(
                extract_entries(&out.finish(), &layout, &sr),
                vec![(regs, 1)]
            );
        }
    }
}
