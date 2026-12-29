//! Compiled native bytecode IR, exact Python-semantics integer operations,
//! and static interval-based bit-packing layouts.

use smallvec::SmallVec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecError {
    Overflow,
    DivByZero,
    InvalidShift,
    NegativeWeight,
    OutOfBounds,
    PackRangeOverflow,
    FrontierTooWide {
        step_idx: usize,
        actual_states: usize,
    },
}

/// Operand referencing either a live/temp register or an inline i64 constant.
#[derive(Clone, Copy, Debug)]
pub enum Operand {
    Reg(u16),
    Const(i64),
}

impl Operand {
    #[inline(always)]
    pub fn read(self, regs: &[i64]) -> i64 {
        match self {
            Operand::Reg(idx) => regs[idx as usize],
            Operand::Const(c) => c,
        }
    }
}

/// Single operation inside a fused deterministic chain.
#[derive(Clone, Debug)]
pub enum NativeOp {
    Add(Operand, Operand),
    Sub(Operand, Operand),
    Mul(Operand, Operand),
    FloorDiv(Operand, Operand),
    Mod(Operand, Operand),
    Xor(Operand, Operand),
    Band(Operand, Operand),
    Bor(Operand, Operand),
    LShift(Operand, Operand),
    RShift(Operand, Operand),
    Neg(Operand),
    Lnot(Operand),
    Land(Operand, Operand),
    Lor(Operand, Operand),
    Eq(Operand, Operand),
    Ne(Operand, Operand),
    Lt(Operand, Operand),
    Le(Operand, Operand),
    Gt(Operand, Operand),
    Ge(Operand, Operand),
    Where(Operand, Operand, Operand),
    /// Lookup into `program.prior_tables[table_idx]`.
    Prior {
        arg: Operand,
        table_idx: u32,
    },
    /// Lookup into `program.lut_tables[table_idx]` (e.g., S-boxes).
    Lut1D {
        arg: Operand,
        table_idx: u32,
    },
    /// `base ^ regs[r0] ^ regs[r1] ^ ...`
    AffineXor {
        base: i64,
        regs: SmallVec<[u16; 4]>,
    },
    /// `((rhs - sum(c_i * regs[r_i])) mod p)` (or `// (p // 2)` if `is_bit`).
    AffineMod {
        mod_p: i64,
        rhs: i64,
        pairs: SmallVec<[(u16, i64); 4]>,
        is_bit: bool,
    },
    /// Prune path if operand == 0.
    Require(Operand),
    /// Multiply path mass by dynamic integer operand (prunes if 0).
    Weight(Operand),
}

/// Bit-packing descriptor for a single live variable slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotPack {
    pub offset: i64,
    pub shift: u8,
    #[allow(dead_code)]
    pub bits: u8,
    pub mask: u64,
    pub span: u64,
}

/// Key layout for a step's frontier.
// Keep small, frequently traversed slot lists inline to avoid allocations.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KeyLayout {
    Empty,
    Packed64 {
        slots: SmallVec<[SlotPack; 16]>,
        total_bits: u8,
        /// If `true`, `total_bits <= 14` so dense direct-indexed array mode is allowed.
        allow_dense: bool,
    },
    Packed128 {
        slots: SmallVec<[SlotPack; 32]>,
        #[allow(dead_code)]
        total_bits: u8,
    },
    Arena {
        arity: usize,
    },
}

impl KeyLayout {
    pub fn arity(&self) -> usize {
        match self {
            KeyLayout::Empty => 0,
            KeyLayout::Packed64 { slots, .. } => slots.len(),
            KeyLayout::Packed128 { slots, .. } => slots.len(),
            KeyLayout::Arena { arity } => *arity,
        }
    }

    pub fn from_ranges(ranges: &[(bool, i64, i64)]) -> Self {
        if ranges.is_empty() {
            return KeyLayout::Empty;
        }
        // Check if every slot has a finite static range fitting cleanly in <= 128 bits total.
        let mut total_bits: u32 = 0;
        let mut all_bounded = true;
        let mut bit_widths: SmallVec<[u8; 32]> = SmallVec::with_capacity(ranges.len());
        let mut spans: SmallVec<[u64; 32]> = SmallVec::with_capacity(ranges.len());

        for &(bounded, lo, hi) in ranges {
            if !bounded || hi < lo {
                all_bounded = false;
                break;
            }
            let diff = (hi as i128) - (lo as i128);
            if diff >= (1i128 << 62) {
                all_bounded = false;
                break;
            }
            let span = diff as u64;
            let bits = if span == 0 {
                0u8
            } else {
                (64 - span.leading_zeros()) as u8
            };
            total_bits += bits as u32;
            bit_widths.push(bits);
            spans.push(span);
        }

        if all_bounded && total_bits <= 64 {
            let mut slots = SmallVec::with_capacity(ranges.len());
            let mut shift = 0u8;
            for (i, &(_, lo, _)) in ranges.iter().enumerate() {
                let bits = bit_widths[i];
                let mask = if bits == 0 {
                    0
                } else if bits == 64 {
                    u64::MAX
                } else {
                    (1u64 << bits) - 1
                };
                slots.push(SlotPack {
                    offset: lo,
                    // A trailing constant may start at bit 64, an invalid shift.
                    shift: if bits == 0 { 0 } else { shift },
                    bits,
                    mask,
                    span: spans[i],
                });
                shift += bits;
            }
            return KeyLayout::Packed64 {
                slots,
                total_bits: total_bits as u8,
                allow_dense: total_bits <= 14,
            };
        }

        if all_bounded && total_bits <= 128 {
            let mut slots = SmallVec::with_capacity(ranges.len());
            let mut shift = 0u8;
            for (i, &(_, lo, _)) in ranges.iter().enumerate() {
                let bits = bit_widths[i];
                let mask = if bits == 0 {
                    0
                } else if bits == 64 {
                    u64::MAX
                } else {
                    (1u64 << bits) - 1
                };
                slots.push(SlotPack {
                    offset: lo,
                    shift: if bits == 0 { 0 } else { shift },
                    bits,
                    mask,
                    span: spans[i],
                });
                shift += bits;
            }
            return KeyLayout::Packed128 {
                slots,
                total_bits: total_bits as u8,
            };
        }

        KeyLayout::Arena {
            arity: ranges.len(),
        }
    }
}

/// A compiled step in a `NativeProgram`.
#[derive(Clone, Debug)]
pub enum NativeStep {
    /// Branch over `(domain[i], weights[i])` with optional projection onto `out_layout`.
    Choose {
        orig_step_idx: usize,
        domain: Vec<i64>,
        weights: Vec<u64>,
        all_unit: bool,
        distinct: bool,
        n_in: usize,
        keep: SmallVec<[u16; 16]>,
        /// Fast check: `is_append && distinct` on compatible Packed64 -> Packed64 (no unpack/repack!)
        is_append: bool,
        /// True when `keep == 0..n_in` (choice value immediately dropped -> multiply mass by sum(weights)).
        is_identity: bool,
        out_layout: KeyLayout,
    },
    /// Fused contiguous sequence of deterministic `OP`, `REQUIRE`, and `WEIGHT` instructions.
    FusedChain {
        orig_step_idx: usize,
        n_in: usize,
        num_regs: usize,
        ops: Vec<NativeOp>,
        keep: SmallVec<[u16; 16]>,
        pure_filter_identity: bool,
        out_layout: KeyLayout,
    },
    /// Constant scalar weight step.
    ConstWeight {
        #[allow(dead_code)]
        orig_step_idx: usize,
        weight: u64,
        out_layout: KeyLayout,
    },
}

/// Complete compiled native frontier-DP program.
#[derive(Clone, Debug)]
pub struct NativeProgram {
    pub steps: Vec<NativeStep>,
    pub prior_tables: Vec<Vec<u64>>,
    pub lut_tables: Vec<Vec<i64>>,
    pub final_layout: KeyLayout,
}

impl NativeProgram {
    /// Validate once at the Python boundary, before indexing registers in the hot loop.
    pub fn validate(&self) -> bool {
        let mut layout = &KeyLayout::Empty;
        for step in &self.steps {
            let (n_in, keep, out_layout, written) = match step {
                NativeStep::ConstWeight { out_layout, .. } => {
                    if layout != out_layout {
                        return false;
                    }
                    continue;
                }
                NativeStep::Choose {
                    n_in,
                    keep,
                    domain,
                    weights,
                    all_unit,
                    is_append,
                    is_identity,
                    out_layout,
                    ..
                } => {
                    if *n_in > u16::MAX as usize
                        || domain.len() != weights.len()
                        || (*all_unit && weights.iter().any(|&w| w != 1))
                        || (*is_append && keep.len() != n_in + 1)
                        || (*is_identity && keep.len() != *n_in)
                        || ((*is_append || *is_identity)
                            && keep.iter().enumerate().any(|(i, &r)| i != r as usize))
                    {
                        return false;
                    }
                    (*n_in, keep, out_layout, n_in + 1)
                }
                NativeStep::FusedChain {
                    n_in,
                    keep,
                    num_regs,
                    ops,
                    out_layout,
                    ..
                } => {
                    let mut next = layout.arity();
                    for op in ops {
                        if !self.valid_inputs(op, next) {
                            return false;
                        }
                        if !matches!(op, NativeOp::Weight(_) | NativeOp::Require(_)) {
                            next += 1;
                        }
                    }
                    if next != *num_regs || next > u16::MAX as usize + 1 {
                        return false;
                    }
                    (*n_in, keep, out_layout, next)
                }
            };
            if n_in != layout.arity()
                || keep.len() != out_layout.arity()
                || keep.iter().any(|&r| r as usize >= written)
            {
                return false;
            }
            layout = out_layout;
        }
        layout == &self.final_layout
    }

    fn valid_inputs(&self, op: &NativeOp, next: usize) -> bool {
        use NativeOp::*;
        let valid = |arg: &Operand| !matches!(arg, Operand::Reg(r) if *r as usize >= next);
        match op {
            Add(a, b)
            | Sub(a, b)
            | Mul(a, b)
            | FloorDiv(a, b)
            | Mod(a, b)
            | Xor(a, b)
            | Band(a, b)
            | Bor(a, b)
            | LShift(a, b)
            | RShift(a, b)
            | Land(a, b)
            | Lor(a, b)
            | Eq(a, b)
            | Ne(a, b)
            | Lt(a, b)
            | Le(a, b)
            | Gt(a, b)
            | Ge(a, b) => valid(a) && valid(b),
            Neg(a) | Lnot(a) | Require(a) | Weight(a) => valid(a),
            Where(a, b, c) => valid(a) && valid(b) && valid(c),
            Prior { arg, table_idx } => {
                valid(arg) && (*table_idx as usize) < self.prior_tables.len()
            }
            Lut1D { arg, table_idx } => valid(arg) && (*table_idx as usize) < self.lut_tables.len(),
            AffineXor { regs, .. } => regs.iter().all(|&r| (r as usize) < next),
            AffineMod { pairs, .. } => pairs.iter().all(|&(r, _)| (r as usize) < next),
        }
    }
}

/// Exact Python floor-division `a // b` (rounds toward `-infinity`).
#[inline(always)]
pub fn py_floordiv(a: i64, b: i64) -> Result<i64, ExecError> {
    if b == 0 {
        return Err(ExecError::DivByZero);
    }
    if a == i64::MIN && b == -1 {
        return Err(ExecError::Overflow);
    }
    let q = a / b;
    let r = a % b;
    if r != 0 && ((r < 0) != (b < 0)) {
        Ok(q - 1)
    } else {
        Ok(q)
    }
}

/// Exact Python modulo `a % b` (result has same sign as `b`, or is 0).
#[inline(always)]
pub fn py_mod(a: i64, b: i64) -> Result<i64, ExecError> {
    if b == 0 {
        return Err(ExecError::DivByZero);
    }
    if a == i64::MIN && b == -1 {
        return Ok(0);
    }
    let r = a % b;
    if r != 0 && ((r < 0) != (b < 0)) {
        Ok(r + b)
    } else {
        Ok(r)
    }
}

/// Exact Python left-shift with overflow detection.
#[inline(always)]
pub fn py_lshift(a: i64, b: i64) -> Result<i64, ExecError> {
    if b < 0 {
        return Err(ExecError::InvalidShift);
    }
    if a == 0 || b == 0 {
        return Ok(a);
    }
    if b >= 64 {
        return Err(ExecError::Overflow);
    }
    let sh = b as u32;
    let shifted = (a as i128) << sh;
    if shifted < i64::MIN as i128 || shifted > i64::MAX as i128 {
        return Err(ExecError::Overflow);
    }
    Ok(shifted as i64)
}

/// Exact Python arithmetic right-shift.
#[inline(always)]
pub fn py_rshift(a: i64, b: i64) -> Result<i64, ExecError> {
    if b < 0 {
        return Err(ExecError::InvalidShift);
    }
    if b >= 63 {
        Ok(if a < 0 { -1 } else { 0 })
    } else {
        Ok(a >> (b as u32))
    }
}

/// Python sequence indexing, including negative positions from the end.
#[inline(always)]
fn lookup<T: Copy>(tables: &[Vec<T>], table_idx: u32, idx: i64) -> Result<T, ExecError> {
    let table = tables
        .get(table_idx as usize)
        .ok_or(ExecError::OutOfBounds)?;
    let pos = if idx < 0 {
        idx + table.len() as i64
    } else {
        idx
    };
    let pos = usize::try_from(pos).map_err(|_| ExecError::OutOfBounds)?;
    table.get(pos).copied().ok_or(ExecError::OutOfBounds)
}

/// Evaluate a single `NativeOp` (excluding `Require` and `Weight`, which are handled inline).
#[inline(always)]
pub fn eval_native_op(
    op: &NativeOp,
    regs: &[i64],
    prior_tables: &[Vec<u64>],
    lut_tables: &[Vec<i64>],
) -> Result<i64, ExecError> {
    match op {
        NativeOp::Add(a, b) => a
            .read(regs)
            .checked_add(b.read(regs))
            .ok_or(ExecError::Overflow),
        NativeOp::Sub(a, b) => a
            .read(regs)
            .checked_sub(b.read(regs))
            .ok_or(ExecError::Overflow),
        NativeOp::Mul(a, b) => a
            .read(regs)
            .checked_mul(b.read(regs))
            .ok_or(ExecError::Overflow),
        NativeOp::FloorDiv(a, b) => py_floordiv(a.read(regs), b.read(regs)),
        NativeOp::Mod(a, b) => py_mod(a.read(regs), b.read(regs)),
        NativeOp::Xor(a, b) => Ok(a.read(regs) ^ b.read(regs)),
        NativeOp::Band(a, b) => Ok(a.read(regs) & b.read(regs)),
        NativeOp::Bor(a, b) => Ok(a.read(regs) | b.read(regs)),
        NativeOp::LShift(a, b) => py_lshift(a.read(regs), b.read(regs)),
        NativeOp::RShift(a, b) => py_rshift(a.read(regs), b.read(regs)),
        NativeOp::Neg(a) => a.read(regs).checked_neg().ok_or(ExecError::Overflow),
        NativeOp::Lnot(a) => Ok(if a.read(regs) == 0 { 1 } else { 0 }),
        NativeOp::Land(a, b) => Ok(if a.read(regs) != 0 && b.read(regs) != 0 {
            1
        } else {
            0
        }),
        NativeOp::Lor(a, b) => Ok(if a.read(regs) != 0 || b.read(regs) != 0 {
            1
        } else {
            0
        }),
        NativeOp::Eq(a, b) => Ok(if a.read(regs) == b.read(regs) { 1 } else { 0 }),
        NativeOp::Ne(a, b) => Ok(if a.read(regs) != b.read(regs) { 1 } else { 0 }),
        NativeOp::Lt(a, b) => Ok(if a.read(regs) < b.read(regs) { 1 } else { 0 }),
        NativeOp::Le(a, b) => Ok(if a.read(regs) <= b.read(regs) { 1 } else { 0 }),
        NativeOp::Gt(a, b) => Ok(if a.read(regs) > b.read(regs) { 1 } else { 0 }),
        NativeOp::Ge(a, b) => Ok(if a.read(regs) >= b.read(regs) { 1 } else { 0 }),
        NativeOp::Where(c, t, f) => Ok(if c.read(regs) != 0 {
            t.read(regs)
        } else {
            f.read(regs)
        }),
        NativeOp::Prior { arg, table_idx } => {
            let val = lookup(prior_tables, *table_idx, arg.read(regs))?;
            i64::try_from(val).map_err(|_| ExecError::Overflow)
        }
        NativeOp::Lut1D { arg, table_idx } => lookup(lut_tables, *table_idx, arg.read(regs)),
        NativeOp::AffineXor { base, regs: rlist } => {
            let mut acc = *base;
            for &r in rlist {
                acc ^= regs[r as usize];
            }
            Ok(acc)
        }
        NativeOp::AffineMod {
            mod_p,
            rhs,
            pairs,
            is_bit,
        } => {
            let mp = *mod_p as i128;
            if mp <= 0 || (*is_bit && mp < 2) {
                return Err(ExecError::DivByZero);
            }
            let mut acc = *rhs as i128;
            for &(r, c) in pairs {
                // Each product fits in i128, but their sum need not. Reduce only
                // when needed so small affine expressions pay for one division.
                let term = (c as i128) * (regs[r as usize] as i128);
                acc = acc.checked_sub(term).unwrap_or_else(|| acc % mp - term);
            }
            let rem = acc.rem_euclid(mp) as i64;
            if *is_bit {
                Ok(rem / (*mod_p / 2))
            } else {
                Ok(rem)
            }
        }
        NativeOp::Require(_) | NativeOp::Weight(_) => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_rejects_unwritten_registers_and_mismatched_layouts() {
        let program = |ops, num_regs| NativeProgram {
            steps: vec![NativeStep::FusedChain {
                orig_step_idx: 0,
                n_in: 0,
                num_regs,
                ops,
                keep: SmallVec::new(),
                pure_filter_identity: true,
                out_layout: KeyLayout::Empty,
            }],
            prior_tables: vec![],
            lut_tables: vec![],
            final_layout: KeyLayout::Empty,
        };
        let write = NativeOp::Neg(Operand::Const(1));
        let read = NativeOp::Require(Operand::Reg(0));
        assert!(!program(vec![read.clone(), write.clone()], 1).validate());
        assert!(!program(vec![write.clone()], 0).validate());
        let mut valid = program(vec![write, read], 1);
        assert!(valid.validate());
        valid.final_layout = KeyLayout::from_ranges(&[(true, 0, 1)]);
        assert!(!valid.validate());
    }

    #[test]
    fn affine_mod_can_exceed_i128_before_reduction() {
        let x = (1i64 << 62) - 1;
        let op = NativeOp::AffineMod {
            mod_p: 13,
            rhs: 0,
            pairs: SmallVec::from_vec(vec![(0, x); 10]),
            is_bit: false,
        };
        assert_eq!(eval_native_op(&op, &[x], &[], &[]), Ok(1));
    }

    #[test]
    fn lookup_uses_python_negative_indices() {
        let lookup = |idx| {
            let op = NativeOp::Lut1D {
                arg: Operand::Const(idx),
                table_idx: 0,
            };
            eval_native_op(&op, &[], &[], &[vec![7, 9]])
        };
        assert_eq!(lookup(-1), Ok(9));
        assert_eq!(lookup(-2), Ok(7));
        assert_eq!(lookup(-3), Err(ExecError::OutOfBounds));
        assert_eq!(lookup(2), Err(ExecError::OutOfBounds));
    }
}
