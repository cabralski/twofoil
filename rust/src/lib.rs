//! PyO3 Python bindings for the Twofoil optional Rust native execution engine.

mod crt;
mod frontier;
mod ir;
mod ntt;
mod tensor;

use crt::GarnerPlan;
use frontier::{
    execute_crt_dist, execute_crt_scalar, execute_forward, execute_sliced_scalar_parallel,
    extract_entries, ExactBigIntSemiring, ExactU128Semiring, ModU64Semiring, NativeStats,
};
use ir::{ExecError, KeyLayout, NativeOp, NativeProgram, NativeStep, Operand};
use num_bigint::{BigInt, BigUint, Sign};
use pyo3::exceptions::{PyOverflowError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBytes, PyDict, PyList, PyTuple};
use smallvec::SmallVec;
use tensor::{contract_network_exact, contract_network_f64, DenseTensor, TensorError};

// ---------------------------------------------------------------------------
// Conversion helpers: Python int <-> BigUint/BigInt, Program spec -> NativeProgram
// ---------------------------------------------------------------------------

fn py_int_to_biguint(obj: &Bound<'_, PyAny>) -> PyResult<BigUint> {
    let bytes: Vec<u8> = if let Ok(b) = obj.downcast::<PyBytes>() {
        b.as_bytes().to_vec()
    } else {
        let bit_len: usize = obj.call_method0("bit_length")?.extract()?;
        let n_bytes = bit_len.div_ceil(8);
        if n_bytes == 0 {
            return Ok(BigUint::from(0u32));
        }
        let b_obj = obj.call_method1("to_bytes", (n_bytes, "little"))?;
        b_obj.downcast::<PyBytes>()?.as_bytes().to_vec()
    };
    Ok(BigUint::from_bytes_le(&bytes))
}

fn biguint_to_py_int(py: Python<'_>, val: &BigUint) -> PyResult<Py<PyAny>> {
    let bytes = val.to_bytes_le();
    if bytes.is_empty() {
        return Ok(0u64.into_pyobject(py)?.into_any().unbind());
    }
    if bytes.len() <= 8 {
        let mut buf = [0u8; 8];
        buf[..bytes.len()].copy_from_slice(&bytes);
        let v = u64::from_le_bytes(buf);
        return Ok(v.into_pyobject(py)?.into_any().unbind());
    }
    let builtins = py.import("builtins")?;
    let int_cls = builtins.getattr("int")?;
    let py_bytes = PyBytes::new(py, &bytes);
    let obj = int_cls.call_method1("from_bytes", (py_bytes, "little"))?;
    Ok(obj.unbind())
}

fn bigint_to_py_int(py: Python<'_>, val: &BigInt) -> PyResult<Py<PyAny>> {
    let mag_obj = biguint_to_py_int(py, val.magnitude())?;
    if val.sign() == Sign::Minus {
        let neg = mag_obj.bind(py).neg()?;
        Ok(neg.unbind())
    } else {
        Ok(mag_obj)
    }
}

fn parse_operand(obj: &Bound<'_, PyAny>) -> PyResult<Operand> {
    let (is_const, val): (bool, i64) = obj.extract()?;
    if is_const {
        Ok(Operand::Const(val))
    } else {
        Ok(Operand::Reg(
            u16::try_from(val).map_err(|_| PyValueError::new_err("Invalid register"))?,
        ))
    }
}

fn parse_layout(obj: &Bound<'_, PyAny>) -> PyResult<KeyLayout> {
    let ranges: Vec<(bool, i64, i64)> = obj.extract()?;
    Ok(KeyLayout::from_ranges(&ranges))
}

fn parse_op(obj: &Bound<'_, PyAny>) -> PyResult<NativeOp> {
    let tup = obj.downcast::<PyTuple>()?;
    let opcode: u8 = tup.get_item(0)?.extract()?;
    match opcode {
        0 => Ok(NativeOp::Add(
            parse_operand(&tup.get_item(1)?)?,
            parse_operand(&tup.get_item(2)?)?,
        )),
        1 => Ok(NativeOp::Sub(
            parse_operand(&tup.get_item(1)?)?,
            parse_operand(&tup.get_item(2)?)?,
        )),
        2 => Ok(NativeOp::Mul(
            parse_operand(&tup.get_item(1)?)?,
            parse_operand(&tup.get_item(2)?)?,
        )),
        3 => Ok(NativeOp::FloorDiv(
            parse_operand(&tup.get_item(1)?)?,
            parse_operand(&tup.get_item(2)?)?,
        )),
        4 => Ok(NativeOp::Mod(
            parse_operand(&tup.get_item(1)?)?,
            parse_operand(&tup.get_item(2)?)?,
        )),
        5 => Ok(NativeOp::Xor(
            parse_operand(&tup.get_item(1)?)?,
            parse_operand(&tup.get_item(2)?)?,
        )),
        6 => Ok(NativeOp::Band(
            parse_operand(&tup.get_item(1)?)?,
            parse_operand(&tup.get_item(2)?)?,
        )),
        7 => Ok(NativeOp::Bor(
            parse_operand(&tup.get_item(1)?)?,
            parse_operand(&tup.get_item(2)?)?,
        )),
        8 => Ok(NativeOp::LShift(
            parse_operand(&tup.get_item(1)?)?,
            parse_operand(&tup.get_item(2)?)?,
        )),
        9 => Ok(NativeOp::RShift(
            parse_operand(&tup.get_item(1)?)?,
            parse_operand(&tup.get_item(2)?)?,
        )),
        10 => Ok(NativeOp::Neg(parse_operand(&tup.get_item(1)?)?)),
        11 => Ok(NativeOp::Lnot(parse_operand(&tup.get_item(1)?)?)),
        12 => Ok(NativeOp::Land(
            parse_operand(&tup.get_item(1)?)?,
            parse_operand(&tup.get_item(2)?)?,
        )),
        13 => Ok(NativeOp::Lor(
            parse_operand(&tup.get_item(1)?)?,
            parse_operand(&tup.get_item(2)?)?,
        )),
        14 => Ok(NativeOp::Eq(
            parse_operand(&tup.get_item(1)?)?,
            parse_operand(&tup.get_item(2)?)?,
        )),
        15 => Ok(NativeOp::Ne(
            parse_operand(&tup.get_item(1)?)?,
            parse_operand(&tup.get_item(2)?)?,
        )),
        16 => Ok(NativeOp::Lt(
            parse_operand(&tup.get_item(1)?)?,
            parse_operand(&tup.get_item(2)?)?,
        )),
        17 => Ok(NativeOp::Le(
            parse_operand(&tup.get_item(1)?)?,
            parse_operand(&tup.get_item(2)?)?,
        )),
        18 => Ok(NativeOp::Gt(
            parse_operand(&tup.get_item(1)?)?,
            parse_operand(&tup.get_item(2)?)?,
        )),
        19 => Ok(NativeOp::Ge(
            parse_operand(&tup.get_item(1)?)?,
            parse_operand(&tup.get_item(2)?)?,
        )),
        20 => Ok(NativeOp::Where(
            parse_operand(&tup.get_item(1)?)?,
            parse_operand(&tup.get_item(2)?)?,
            parse_operand(&tup.get_item(3)?)?,
        )),
        21 => Ok(NativeOp::Prior {
            arg: parse_operand(&tup.get_item(1)?)?,
            table_idx: tup.get_item(2)?.extract()?,
        }),
        22 => Ok(NativeOp::Lut1D {
            arg: parse_operand(&tup.get_item(1)?)?,
            table_idx: tup.get_item(2)?.extract()?,
        }),
        23 => {
            let base: i64 = tup.get_item(1)?.extract()?;
            let regs_vec: Vec<u16> = tup.get_item(2)?.extract()?;
            Ok(NativeOp::AffineXor {
                base,
                regs: SmallVec::from_vec(regs_vec),
            })
        }
        24 => {
            let mod_p: i64 = tup.get_item(1)?.extract()?;
            let rhs: i64 = tup.get_item(2)?.extract()?;
            let pairs_vec: Vec<(u16, i64)> = tup.get_item(3)?.extract()?;
            let is_bit: bool = tup.get_item(4)?.extract()?;
            Ok(NativeOp::AffineMod {
                mod_p,
                rhs,
                pairs: SmallVec::from_vec(pairs_vec),
                is_bit,
            })
        }
        25 => Ok(NativeOp::Require(parse_operand(&tup.get_item(1)?)?)),
        26 => Ok(NativeOp::Weight(parse_operand(&tup.get_item(1)?)?)),
        _ => Err(PyValueError::new_err(format!(
            "Unknown native opcode {opcode}"
        ))),
    }
}

fn parse_program(spec: &Bound<'_, PyDict>) -> PyResult<NativeProgram> {
    let field = |name: &str| {
        spec.get_item(name)?
            .ok_or_else(|| PyValueError::new_err(format!("Missing {name}")))
    };
    let prior_tables: Vec<Vec<u64>> = field("prior_tables")?.extract()?;
    let lut_tables: Vec<Vec<i64>> = field("lut_tables")?.extract()?;
    let final_layout = parse_layout(&field("final_ranges")?)?;
    let steps_obj = field("steps")?;
    let steps_list = steps_obj.downcast::<PyList>()?;
    let mut steps = Vec::with_capacity(steps_list.len());

    for item in steps_list.iter() {
        let tup = item.downcast::<PyTuple>()?;
        let tag: u8 = tup.get_item(0)?.extract()?;
        match tag {
            // Choose: (0, orig_idx, domain, weights, all_unit, distinct, n_in, keep, is_append, is_identity, out_ranges)
            0 => {
                let orig_step_idx: usize = tup.get_item(1)?.extract()?;
                let domain: Vec<i64> = tup.get_item(2)?.extract()?;
                let weights: Vec<u64> = tup.get_item(3)?.extract()?;
                let all_unit: bool = tup.get_item(4)?.extract()?;
                let distinct: bool = tup.get_item(5)?.extract()?;
                let n_in: usize = tup.get_item(6)?.extract()?;
                let keep_vec: Vec<u16> = tup.get_item(7)?.extract()?;
                let is_append: bool = tup.get_item(8)?.extract()?;
                let is_identity: bool = tup.get_item(9)?.extract()?;
                let out_layout = parse_layout(&tup.get_item(10)?)?;
                steps.push(NativeStep::Choose {
                    orig_step_idx,
                    domain,
                    weights,
                    all_unit,
                    distinct,
                    n_in,
                    keep: SmallVec::from_vec(keep_vec),
                    is_append,
                    is_identity,
                    out_layout,
                });
            }
            // FusedChain: (1, orig_idx, n_in, num_regs, ops, keep, pure_filter_identity, out_ranges)
            1 => {
                let orig_step_idx: usize = tup.get_item(1)?.extract()?;
                let n_in: usize = tup.get_item(2)?.extract()?;
                let num_regs: usize = tup.get_item(3)?.extract()?;
                let ops_obj = tup.get_item(4)?;
                let ops_list = ops_obj.downcast::<PyList>()?;
                let mut ops = Vec::with_capacity(ops_list.len());
                for op_item in ops_list.iter() {
                    ops.push(parse_op(&op_item)?);
                }
                let keep_vec: Vec<u16> = tup.get_item(5)?.extract()?;
                let pure_filter_identity: bool = tup.get_item(6)?.extract()?;
                let out_layout = parse_layout(&tup.get_item(7)?)?;
                steps.push(NativeStep::FusedChain {
                    orig_step_idx,
                    n_in,
                    num_regs,
                    ops,
                    keep: SmallVec::from_vec(keep_vec),
                    pure_filter_identity,
                    out_layout,
                });
            }
            // ConstWeight: (2, orig_idx, weight, out_ranges)
            2 => {
                let orig_step_idx: usize = tup.get_item(1)?.extract()?;
                let weight: u64 = tup.get_item(2)?.extract()?;
                let out_layout = parse_layout(&tup.get_item(3)?)?;
                steps.push(NativeStep::ConstWeight {
                    orig_step_idx,
                    weight,
                    out_layout,
                });
            }
            _ => return Err(PyValueError::new_err(format!("Unknown step tag {tag}"))),
        }
    }

    let program = NativeProgram {
        steps,
        prior_tables,
        lut_tables,
        final_layout,
    };
    if !program.validate() {
        return Err(PyValueError::new_err(
            "Invalid native program layout or register",
        ));
    }
    Ok(program)
}

type StatsTuple = (usize, u64, u64, String, usize);

fn stats_to_tuple(st: NativeStats, engine: &str, num_primes: usize) -> StatsTuple {
    (
        st.peak_frontier_states,
        st.total_expanded_states,
        st.total_merged_states,
        engine.to_string(),
        num_primes,
    )
}

fn map_exec_err(err: ExecError) -> PyErr {
    match err {
        ExecError::FrontierTooWide {
            step_idx,
            actual_states,
        } => PyRuntimeError::new_err(format!("FRONTIER_TOO_WIDE:{step_idx}:{actual_states}")),
        ExecError::NegativeWeight => PyValueError::new_err("NEGATIVE_WEIGHT"),
        ExecError::DivByZero => PyRuntimeError::new_err("FALLBACK:DIV_BY_ZERO"),
        ExecError::InvalidShift => PyRuntimeError::new_err("FALLBACK:INVALID_SHIFT"),
        ExecError::OutOfBounds => PyRuntimeError::new_err("FALLBACK:OUT_OF_BOUNDS"),
        ExecError::Overflow => PyOverflowError::new_err("FALLBACK:OVERFLOW"),
        ExecError::PackRangeOverflow => PyOverflowError::new_err("FALLBACK:PACK_RANGE"),
    }
}

// ---------------------------------------------------------------------------
// Exported Python Functions
// ---------------------------------------------------------------------------

/// Return runtime diagnostics about the compiled Rust native engine.
#[pyfunction]
fn native_info(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let info = PyDict::new(py);
    info.set_item("version", env!("CARGO_PKG_VERSION"))?;
    info.set_item("rayon_threads", rayon::current_num_threads())?;
    info.set_item("faer", true)?;
    #[cfg(target_arch = "x86_64")]
    {
        info.set_item("avx2", std::arch::is_x86_feature_detected!("avx2"))?;
        info.set_item("fma", std::arch::is_x86_feature_detected!("fma"))?;
        info.set_item("bmi2", std::arch::is_x86_feature_detected!("bmi2"))?;
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        info.set_item("avx2", false)?;
        info.set_item("fma", false)?;
        info.set_item("bmi2", false)?;
    }
    Ok(info.unbind())
}

/// Execute a compiled frontier-DP program natively in Rust.
///
/// `mode`:
///   - `"modp"`: exact u64 modulo `mod_p`
///   - `"u128"`: single-pass exact u128
///   - `"crt"`: 4x62-bit SIMD modular lanes + Rayon multi-prime CRT + Garner reconstruction
///   - `"bigint"`: exact arbitrary-precision signed BigInt
///   - `"auto"`: checked u128, parallel CRT for large bounded counts, BigInt on signed input or overflow
///
/// Returns `(entries, (peak_states, expanded, merged, engine_name, num_primes))`
/// where `entries` is `list[tuple[tuple[int, ...], int]]`.
#[pyfunction]
#[pyo3(signature = (spec, mode="auto", upper_bound=None, mod_p=None, require_nonneg=false, max_frontier_states=None))]
fn run_frontier(
    py: Python<'_>,
    spec: &Bound<'_, PyDict>,
    mode: &str,
    upper_bound: Option<&Bound<'_, PyAny>>,
    mod_p: Option<u64>,
    require_nonneg: bool,
    max_frontier_states: Option<usize>,
) -> PyResult<(Py<PyList>, StatsTuple)> {
    let prog = parse_program(spec)?;
    let ub_opt = match upper_bound {
        Some(obj) => Some(py_int_to_biguint(obj)?),
        None => None,
    };
    let is_scalar = matches!(prog.final_layout, KeyLayout::Empty);

    enum NativeResult {
        U64(Vec<(Vec<i64>, u64)>, NativeStats, &'static str, usize),
        U128(Vec<(Vec<i64>, u128)>, NativeStats, &'static str, usize),
        BigU(Vec<(Vec<i64>, BigUint)>, NativeStats, &'static str, usize),
        BigI(Vec<(Vec<i64>, BigInt)>, NativeStats, &'static str, usize),
    }

    if mod_p == Some(0) || (mode == "modp" && mod_p.is_none()) {
        return Err(PyValueError::new_err("Expected a positive modulus"));
    }
    if mode == "crt" && ub_opt.is_none() {
        return Err(PyValueError::new_err("CRT requires an upper bound"));
    }
    if !matches!(mode, "auto" | "modp" | "crt" | "u128" | "bigint") {
        return Err(PyValueError::new_err("Unknown frontier mode"));
    }
    let exec_res: Result<NativeResult, ExecError> = py.allow_threads(|| {
        if let Some(m) = mod_p {
            let sr = ModU64Semiring { modulus: m };
            let (f, st) = execute_forward(&prog, &sr, require_nonneg, max_frontier_states)?;
            let entries = extract_entries(&f, &prog.final_layout, &sr);
            return Ok(NativeResult::U64(entries, st, "rust_modp", 1));
        }
        if let Some(ub) = ub_opt.as_ref() {
            if mode == "crt" || (mode == "auto" && ub.bits() > 128) {
                let (entries, st, n_primes) = if is_scalar {
                    let (v, st, n) =
                        execute_crt_scalar(&prog, ub, require_nonneg, max_frontier_states)?;
                    let entries = if v == BigUint::from(0u32) {
                        Vec::new()
                    } else {
                        vec![(Vec::new(), v)]
                    };
                    (entries, st, n)
                } else {
                    execute_crt_dist(&prog, ub, require_nonneg, max_frontier_states)?
                };
                return Ok(NativeResult::BigU(entries, st, "rust_crt_4x62", n_primes));
            }
        }
        if mode != "bigint" {
            let sr = ExactU128Semiring;
            match execute_forward(&prog, &sr, require_nonneg, max_frontier_states) {
                Ok((f, st)) => {
                    let entries = extract_entries(&f, &prog.final_layout, &sr);
                    return Ok(NativeResult::U128(entries, st, "rust_u128", 0));
                }
                // A bound on final mass need not bound intermediate products.
                Err(ExecError::Overflow) if mode == "auto" => {}
                Err(ExecError::NegativeWeight) if mode == "auto" && !require_nonneg => {}
                Err(e) => return Err(e),
            }
        }
        let sr = ExactBigIntSemiring;
        let (f, st) = execute_forward(&prog, &sr, require_nonneg, max_frontier_states)?;
        let entries = extract_entries(&f, &prog.final_layout, &sr);
        Ok(NativeResult::BigI(entries, st, "rust_bigint", 0))
    });

    let result = exec_res.map_err(map_exec_err)?;
    match result {
        NativeResult::U64(entries, st, eng, np) => {
            let py_list = PyList::empty(py);
            for (k, v) in entries {
                let k_tup = PyTuple::new(py, k)?;
                py_list.append((k_tup, v))?;
            }
            Ok((py_list.unbind(), stats_to_tuple(st, eng, np)))
        }
        NativeResult::U128(entries, st, eng, np) => {
            let py_list = PyList::empty(py);
            for (k, v) in entries {
                let k_tup = PyTuple::new(py, k)?;
                py_list.append((k_tup, v))?;
            }
            Ok((py_list.unbind(), stats_to_tuple(st, eng, np)))
        }
        NativeResult::BigU(entries, st, eng, np) => {
            let py_list = PyList::empty(py);
            for (k, v) in entries {
                let k_tup = PyTuple::new(py, k)?;
                let py_v = biguint_to_py_int(py, &v)?;
                py_list.append((k_tup, py_v))?;
            }
            Ok((py_list.unbind(), stats_to_tuple(st, eng, np)))
        }
        NativeResult::BigI(entries, st, eng, np) => {
            let py_list = PyList::empty(py);
            for (k, v) in entries {
                let k_tup = PyTuple::new(py, k)?;
                let py_v = bigint_to_py_int(py, &v)?;
                py_list.append((k_tup, py_v))?;
            }
            Ok((py_list.unbind(), stats_to_tuple(st, eng, np)))
        }
    }
}

/// Execute a batch of sliced `NativeProgram`s in parallel with Rayon (exact scalar sum).
#[pyfunction]
#[pyo3(signature = (specs, slice_weights, upper_bound=None, mod_p=None, require_nonneg=false, max_frontier_states=None, workers=None))]
#[allow(clippy::too_many_arguments)] // Keep the Python keyword arguments independent.
fn run_sliced_scalar(
    py: Python<'_>,
    specs: &Bound<'_, PyList>,
    slice_weights: &Bound<'_, PyList>,
    upper_bound: Option<&Bound<'_, PyAny>>,
    mod_p: Option<u64>,
    require_nonneg: bool,
    max_frontier_states: Option<usize>,
    workers: Option<usize>,
) -> PyResult<(Py<PyAny>, StatsTuple)> {
    if workers == Some(0) || mod_p == Some(0) || specs.len() != slice_weights.len() {
        return Err(PyValueError::new_err(
            "Invalid slice weights, workers or modulus",
        ));
    }
    let mut programs = Vec::with_capacity(specs.len());
    for item in specs.iter() {
        let d = item.downcast::<PyDict>()?;
        programs.push(parse_program(d)?);
    }
    let mut weights = Vec::with_capacity(slice_weights.len());
    for w_item in slice_weights.iter() {
        weights.push(py_int_to_biguint(&w_item)?);
    }
    let ub_opt = match upper_bound {
        Some(obj) => Some(py_int_to_biguint(obj)?),
        None => None,
    };

    let (total, st) = py.allow_threads(|| {
        let run = || {
            execute_sliced_scalar_parallel(
                &programs,
                &weights,
                ub_opt.as_ref(),
                mod_p,
                require_nonneg,
                max_frontier_states,
            )
        };
        // A local pool bounds both slice and nested CRT parallelism.
        if let Some(n) = workers {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n.min(programs.len().max(1)))
                .build()
                .map_err(|err| PyRuntimeError::new_err(err.to_string()))?
                .install(run)
        } else {
            run()
        }
        .map_err(map_exec_err)
    })?;
    let py_total = bigint_to_py_int(py, &total)?;
    Ok((py_total, stats_to_tuple(st, "rust_sliced_rayon", 0)))
}

/// Contract a dense `f64` tensor network via `faer` (AVX2 + FMA + Rayon GEMM).
#[pyfunction]
#[pyo3(signature = (tensors, dims, contractions, output_axes, max_entries=None))]
fn contract_dense_f64(
    py: Python<'_>,
    tensors: Vec<(Vec<usize>, Vec<f64>)>,
    dims: Vec<usize>,
    contractions: Vec<(usize, usize, Vec<usize>)>,
    output_axes: Vec<usize>,
    max_entries: Option<usize>,
) -> PyResult<(Vec<usize>, Vec<f64>, usize)> {
    let initial: Vec<DenseTensor<f64>> = tensors
        .into_iter()
        .map(|(axes, data)| DenseTensor { axes, data })
        .collect();
    let res = py.allow_threads(|| {
        contract_network_f64(initial, &dims, &contractions, &output_axes, max_entries)
    });
    match res {
        Ok(out) => Ok(out),
        Err(TensorError::TooLarge { entries, limit }) => Err(PyRuntimeError::new_err(format!(
            "TENSOR_TOO_LARGE:{entries}:{limit}"
        ))),
        Err(TensorError::Overflow) => Err(PyOverflowError::new_err("DENSE_OVERFLOW")),
        Err(TensorError::InvalidSpec(msg)) => Err(PyValueError::new_err(msg)),
    }
}

/// Contract an exact integer dense tensor network via `u128` or Rayon-parallel 62-bit CRT GEMM.
#[pyfunction]
#[pyo3(signature = (tensors, dims, contractions, output_axes, upper_bound, mod_p=None, max_entries=None))]
#[allow(clippy::too_many_arguments)] // Match the public Python calling convention.
fn contract_dense_exact(
    py: Python<'_>,
    tensors: Vec<(Vec<usize>, Vec<u64>)>,
    dims: Vec<usize>,
    contractions: Vec<(usize, usize, Vec<usize>)>,
    output_axes: Vec<usize>,
    upper_bound: &Bound<'_, PyAny>,
    mod_p: Option<u64>,
    max_entries: Option<usize>,
) -> PyResult<(Vec<usize>, Py<PyList>, usize, String)> {
    let ub = py_int_to_biguint(upper_bound)?;
    let initial: Vec<DenseTensor<u64>> = tensors
        .into_iter()
        .map(|(axes, data)| DenseTensor { axes, data })
        .collect();
    let res = py.allow_threads(|| {
        contract_network_exact(
            initial,
            &dims,
            &contractions,
            &output_axes,
            &ub,
            mod_p,
            max_entries,
        )
    });
    match res {
        Ok((axes, vals, peak, engine)) => {
            let py_list = PyList::empty(py);
            for v in &vals {
                py_list.append(biguint_to_py_int(py, v)?)?;
            }
            Ok((axes, py_list.unbind(), peak, engine.to_string()))
        }
        Err(TensorError::TooLarge { entries, limit }) => Err(PyRuntimeError::new_err(format!(
            "TENSOR_TOO_LARGE:{entries}:{limit}"
        ))),
        Err(TensorError::Overflow) => Err(PyOverflowError::new_err("DENSE_OVERFLOW")),
        Err(TensorError::InvalidSpec(msg)) => Err(PyValueError::new_err(msg)),
    }
}

/// Native u64 multi-array NTT convolution modulo an NTT-friendly prime (< 2^62).
#[pyfunction]
fn ntt_convolve_many_u64(
    py: Python<'_>,
    arrays: Vec<Vec<u64>>,
    modulus: u64,
    root: u64,
) -> PyResult<Vec<u64>> {
    if !(2..1 << 62).contains(&modulus) {
        return Err(PyValueError::new_err("Invalid NTT modulus"));
    }
    let len = 1 + arrays
        .iter()
        .map(|a| a.len().saturating_sub(1))
        .sum::<usize>();
    let size = len.next_power_of_two() as u64;
    if (modulus - 1) % size != 0 {
        return Err(PyValueError::new_err(format!(
            "NTT length {size} does not divide mod - 1 ({})",
            modulus - 1
        )));
    }
    Ok(py.allow_threads(|| ntt::ntt_convolve_many_u64(&arrays, modulus, root)))
}

/// Native Garner CRT reconstruction for u64 residues and 62-bit prime moduli.
#[pyfunction]
fn garner_reconstruct(py: Python<'_>, residues: Vec<u64>, primes: Vec<u64>) -> PyResult<Py<PyAny>> {
    if residues.len() != primes.len()
        || primes
            .iter()
            .enumerate()
            .any(|(i, &p)| p >= 1 << 63 || !crt::is_prime_u64(p) || primes[..i].contains(&p))
    {
        return Err(PyValueError::new_err(
            "Expected one residue per distinct prime below 2^63",
        ));
    }
    let exact = py.allow_threads(|| {
        let plan = GarnerPlan::new(primes);
        plan.reconstruct(&residues)
    });
    biguint_to_py_int(py, &exact)
}

#[pymodule]
fn _twofoil_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(native_info, m)?)?;
    m.add_function(wrap_pyfunction!(run_frontier, m)?)?;
    m.add_function(wrap_pyfunction!(run_sliced_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(contract_dense_f64, m)?)?;
    m.add_function(wrap_pyfunction!(contract_dense_exact, m)?)?;
    m.add_function(wrap_pyfunction!(ntt_convolve_many_u64, m)?)?;
    m.add_function(wrap_pyfunction!(garner_reconstruct, m)?)?;
    Ok(())
}
