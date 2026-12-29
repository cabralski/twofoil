"""Optional Rust native execution bridge (`_twofoil_native`) with transparent pure-Python fallback.

Compiles eligible `CompiledPlan` schedules into a flat Rust bytecode specification
with static interval-based bit-packing (`u64` / `u128` / dense array / contiguous arena),
4x62-bit SIMD modular arithmetic with Rayon multi-prime CRT, and Rayon parallel slicing.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from twofoil.compiler import CompiledPlan, Step
from twofoil.ir import Node

try:
    import _twofoil_native as _native_mod  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - pure-Python fallback path
    _native_mod = None

NATIVE_AVAILABLE: bool = _native_mod is not None

_NATIVE_ENABLED_GLOBAL: bool = True
_NATIVE_ENABLED_CTX: contextvars.ContextVar[bool | None] = contextvars.ContextVar(
    "twofoil_native_enabled", default=None
)

_I64_SAFE_MIN = -(1 << 62)
_I64_SAFE_MAX = (1 << 62) - 1
_U64_SAFE_MAX = (1 << 62) - 1
_MAX_REGISTERS = 1 << 16  # Operand::Reg and projection indices are u16.

# Opcode table matching `rust/src/lib.rs::parse_op`
_OP_CODES: dict[str, int] = {
    "ADD": 0,
    "SUB": 1,
    "MUL": 2,
    "FLOORDIV": 3,
    "MOD": 4,
    "XOR": 5,
    "BAND": 6,
    "BOR": 7,
    "LSHIFT": 8,
    "RSHIFT": 9,
    "NEG": 10,
    "LNOT": 11,
    "LAND": 12,
    "LOR": 13,
    "EQ": 14,
    "NE": 15,
    "LT": 16,
    "LE": 17,
    "GT": 18,
    "GE": 19,
    "WHERE": 20,
    "PRIOR": 21,
    "LUT1D": 22,
    "AFFINE_XOR": 23,
    "AFFINE_MOD": 24,
    "AFFINE_BIT": 24,
}

_BOOL_OPS = frozenset({"LNOT", "LAND", "LOR", "EQ", "NE", "LT", "LE", "GT", "GE"})


def native_available() -> bool:
    """Return True if the compiled Rust native extension (`_twofoil_native`) is importable."""
    return _native_mod is not None


def native_info() -> dict[str, Any]:
    """Return diagnostics about the optional Rust native execution engine."""
    if _native_mod is None:
        return {"available": False, "enabled": False}
    info = dict(_native_mod.native_info())
    info["available"] = True
    info["enabled"] = is_native_enabled()
    return info


def is_native_enabled() -> bool:
    """Return True if the Rust native engine is both installed and currently enabled."""
    if _native_mod is None:
        return False
    ctx_val = _NATIVE_ENABLED_CTX.get()
    if ctx_val is not None:
        return ctx_val
    return _NATIVE_ENABLED_GLOBAL


def set_native_enabled(enabled: bool) -> None:
    """Globally enable or disable the optional Rust native execution engine."""
    global _NATIVE_ENABLED_GLOBAL
    _NATIVE_ENABLED_GLOBAL = bool(enabled)


@contextlib.contextmanager
def use_native(enabled: bool) -> Iterator[None]:
    """Temporarily enable or disable the Rust native engine within a `with` block."""
    token = _NATIVE_ENABLED_CTX.set(bool(enabled))
    try:
        yield
    finally:
        _NATIVE_ENABLED_CTX.reset(token)


def get_native_module() -> Any | None:
    """Return the underlying `_twofoil_native` module if available and enabled, else None."""
    return _native_mod if is_native_enabled() else None


def _is_safe_i64(v: Any) -> bool:
    return type(v) in (int, bool) and _I64_SAFE_MIN <= int(v) <= _I64_SAFE_MAX


def _is_safe_u64(v: Any) -> bool:
    return type(v) in (int, bool) and 0 <= int(v) <= _U64_SAFE_MAX


def _output_is_bool(plan: CompiledPlan) -> bool | None:
    """Infer the output type before integer lowering. None means it can vary by path."""
    if not plan.keep_output or plan.output_nid is None:
        return False
    output = plan.nodes[plan.output_nid]
    if output.op == "CONST":
        return False  # The caller supplies the original constant for the scalar key ().
    if output.op == "TUPLE":
        return None
    if output.op not in ("CHOOSE", "CALL", "WHERE", "XOR", "BAND", "BOR"):
        return output.op in _BOOL_OPS

    # Use execution order since elimination may introduce forward references.
    types: dict[int, bool | None] = {}
    for step in plan.steps:
        node = step.node
        if step.kind in ("WEIGHT", "REQUIRE"):
            continue
        is_bool: bool | None
        if node.op == "CONST":
            is_bool = type(node.data) is bool
        elif node.op in ("CHOOSE", "CALL"):
            values = node.data[0] if node.op == "CHOOSE" else getattr(node.data, "_twofoil_lut", None)
            if values is None:
                return None
            kinds = {type(v) is bool for v in values}
            is_bool = kinds.pop() if len(kinds) == 1 else None
        elif node.op == "WHERE":
            yes, no = (types[a] for a in node.args[1:])
            is_bool = yes if yes == no else None
        elif node.op in ("XOR", "BAND", "BOR"):
            # Python's bitwise operations return bool only for two bool operands.
            a, b = (types[arg] for arg in node.args)
            is_bool = False if False in (a, b) else (a and b)
        else:
            is_bool = node.op in _BOOL_OPS
        types[node.nid] = is_bool
        if node.nid == plan.output_nid:
            return is_bool
    return None


def _compute_static_int_ranges(
    nodes: Iterable[Node],
    fold_dists: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] | None = None,
    prior_tables: dict[int, tuple[int, ...]] | None = None,
) -> dict[int, tuple[bool, int, int]]:
    """Compute exact static `[lo, hi]` integer ranges for bit-packing live frontier variables.

    Every entry maps `nid -> (is_bounded, lo, hi)` with guaranteed containment of all
    possible runtime values when `is_bounded` is True.
    """
    ranges: dict[int, tuple[bool, int, int]] = {}
    for node in nodes:
        u = node.nid
        op = node.op
        if op == "CONST":
            v = node.data
            if _is_safe_i64(v):
                iv = int(v)
                ranges[u] = (True, iv, iv)
            else:
                ranges[u] = (False, 0, 0)
        elif op == "CHOOSE":
            dom, _ = node.data
            if dom and all(_is_safe_i64(x) for x in dom):
                ints = [int(x) for x in dom]
                ranges[u] = (True, min(ints), max(ints))
            else:
                ranges[u] = (False, 0, 0)
        elif op == "NTT_FOLD":
            if fold_dists is not None and u in fold_dists:
                dom = fold_dists[u][0]
                if dom and all(_is_safe_i64(x) for x in dom):
                    ranges[u] = (True, min(dom), max(dom))
                    continue
            fold = node.data
            lo = int(fold.const_offset)
            hi = lo + max(1, int(fold.out_span)) - 1
            if _I64_SAFE_MIN <= lo and hi <= _I64_SAFE_MAX:
                ranges[u] = (True, lo, hi)
            else:
                ranges[u] = (False, 0, 0)
        elif op in _BOOL_OPS:
            ranges[u] = (True, 0, 1)
        elif op == "NEG":
            b, lo, hi = ranges.get(node.args[0], (False, 0, 0))
            if b and _I64_SAFE_MIN <= -hi and -lo <= _I64_SAFE_MAX:
                ranges[u] = (True, -hi, -lo)
            else:
                ranges[u] = (False, 0, 0)
        elif op == "ADD":
            ba, loa, hia = ranges.get(node.args[0], (False, 0, 0))
            bb, lob, hib = ranges.get(node.args[1], (False, 0, 0))
            if ba and bb:
                lo, hi = loa + lob, hia + hib
                if _I64_SAFE_MIN <= lo and hi <= _I64_SAFE_MAX:
                    ranges[u] = (True, lo, hi)
                    continue
            ranges[u] = (False, 0, 0)
        elif op == "SUB":
            ba, loa, hia = ranges.get(node.args[0], (False, 0, 0))
            bb, lob, hib = ranges.get(node.args[1], (False, 0, 0))
            if ba and bb:
                lo, hi = loa - hib, hia - lob
                if _I64_SAFE_MIN <= lo and hi <= _I64_SAFE_MAX:
                    ranges[u] = (True, lo, hi)
                    continue
            ranges[u] = (False, 0, 0)
        elif op == "MUL":
            ba, loa, hia = ranges.get(node.args[0], (False, 0, 0))
            bb, lob, hib = ranges.get(node.args[1], (False, 0, 0))
            if ba and bb:
                prods = (loa * lob, loa * hib, hia * lob, hia * hib)
                lo, hi = min(prods), max(prods)
                if _I64_SAFE_MIN <= lo and hi <= _I64_SAFE_MAX:
                    ranges[u] = (True, lo, hi)
                    continue
            ranges[u] = (False, 0, 0)
        elif op == "MOD":
            bb, lob, hib = ranges.get(node.args[1], (False, 0, 0))
            if bb and lob > 0:
                ranges[u] = (True, 0, hib - 1)
            elif bb and hib < 0:
                ranges[u] = (True, lob + 1, 0)
            else:
                ranges[u] = (False, 0, 0)
        elif op == "FLOORDIV":
            ba, loa, hia = ranges.get(node.args[0], (False, 0, 0))
            bb, lob, hib = ranges.get(node.args[1], (False, 0, 0))
            if ba and bb and (lob > 0 or hib < 0):
                qs = (loa // lob, loa // hib, hia // lob, hia // hib)
                lo, hi = min(qs), max(qs)
                if _I64_SAFE_MIN <= lo and hi <= _I64_SAFE_MAX:
                    ranges[u] = (True, lo, hi)
                    continue
            ranges[u] = (False, 0, 0)
        elif op == "BAND":
            ba, loa, hia = ranges.get(node.args[0], (False, 0, 0))
            bb, lob, hib = ranges.get(node.args[1], (False, 0, 0))
            if ba and bb and loa >= 0 and lob >= 0:
                ranges[u] = (True, 0, min(hia, hib))
            elif ba and loa == hia >= 0:
                ranges[u] = (True, 0, hia)
            elif bb and lob == hib >= 0:
                ranges[u] = (True, 0, hib)
            else:
                ranges[u] = (False, 0, 0)
        elif op in ("BOR", "XOR"):
            ba, loa, hia = ranges.get(node.args[0], (False, 0, 0))
            bb, lob, hib = ranges.get(node.args[1], (False, 0, 0))
            if ba and bb and loa >= 0 and lob >= 0:
                bl = max(hia.bit_length(), hib.bit_length())
                hi = (1 << bl) - 1
                if hi <= _I64_SAFE_MAX:
                    ranges[u] = (True, 0, hi)
                    continue
            ranges[u] = (False, 0, 0)
        elif op == "RSHIFT":
            ba, loa, hia = ranges.get(node.args[0], (False, 0, 0))
            bb, lob, hib = ranges.get(node.args[1], (False, 0, 0))
            if ba and bb and lob >= 0:
                vs = (loa >> lob, loa >> min(hib, 63), hia >> lob, hia >> min(hib, 63))
                ranges[u] = (True, min(vs), max(vs))
            else:
                ranges[u] = (False, 0, 0)
        elif op == "LSHIFT":
            ba, loa, hia = ranges.get(node.args[0], (False, 0, 0))
            bb, lob, hib = ranges.get(node.args[1], (False, 0, 0))
            if ba and bb and 0 <= lob and hib <= 60:
                vs = (loa << lob, loa << hib, hia << lob, hia << hib)
                lo, hi = min(vs), max(vs)
                if _I64_SAFE_MIN <= lo and hi <= _I64_SAFE_MAX:
                    ranges[u] = (True, lo, hi)
                    continue
            ranges[u] = (False, 0, 0)
        elif op == "WHERE":
            bt, lot, hit = ranges.get(node.args[1], (False, 0, 0))
            bf, lof, hif = ranges.get(node.args[2], (False, 0, 0))
            if bt and bf:
                ranges[u] = (True, min(lot, lof), max(hit, hif))
            else:
                ranges[u] = (False, 0, 0)
        elif op == "AFFINE_MOD":
            q = int(node.data[0])
            if 1 <= q <= _I64_SAFE_MAX:
                ranges[u] = (True, 0, q - 1)
            else:
                ranges[u] = (False, 0, 0)
        elif op == "AFFINE_BIT":
            ranges[u] = (True, 0, 1)
        elif op == "AFFINE_XOR":
            base = int(node.data)
            if base >= 0 and all(
                ranges.get(a, (False, 0, 0))[0] and ranges[a][1] >= 0 for a in node.args
            ):
                bl = max([base.bit_length()] + [ranges[a][2].bit_length() for a in node.args])
                hi = (1 << bl) - 1
                if hi <= _I64_SAFE_MAX:
                    ranges[u] = (True, 0, hi)
                    continue
            ranges[u] = (False, 0, 0)
        elif op == "PRIOR":
            tbl = prior_tables.get(u, node.data) if prior_tables is not None else node.data
            if tbl and all(_is_safe_u64(x) for x in tbl):
                ints = [int(x) for x in tbl]
                ranges[u] = (True, min(ints), max(ints))
            else:
                ranges[u] = (False, 0, 0)
        elif op == "CALL":
            lut = getattr(node.data, "_twofoil_lut", None)
            if lut is not None and lut and all(_is_safe_i64(x) for x in lut):
                ints = [int(x) for x in lut]
                ranges[u] = (True, min(ints), max(ints))
            else:
                ranges[u] = (False, 0, 0)
        else:
            ranges[u] = (False, 0, 0)
    return ranges


@dataclass(frozen=True)
class CompiledNativeSpec:
    """Serialized native Rust specification and output decoding metadata."""

    spec: dict[str, Any]
    out_is_bool: bool = False
    has_dynamic_weight: bool = False


def compile_native_spec(
    plan: CompiledPlan,
    *,
    scaled_int: Any | None = None,
    fold_cache: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] | None = None,
    eval_fold_fn: Any | None = None,
) -> CompiledNativeSpec | None:
    """Compile a `CompiledPlan` into a Rust `NativeProgram` spec, or return None if ineligible."""
    if plan.has_decisions:
        return None

    const_vals: dict[int, Any] = {}
    for n in plan.nodes:
        if n.op == "CONST":
            const_vals[n.nid] = n.data

    out_is_bool = _output_is_bool(plan)
    if out_is_bool is None:
        return None

    # Pre-materialize any NTT_FOLD nodes
    fold_dists: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}
    for step in plan.steps:
        if step.kind == "NTT_FOLD":
            if fold_cache is not None and step.nid in fold_cache:
                dom, wts = fold_cache[step.nid]
            elif eval_fold_fn is not None:
                dom, wts = eval_fold_fn(step.node.data)
                if fold_cache is not None:
                    fold_cache[step.nid] = (dom, wts)
            else:
                return None
            if any(not _is_safe_i64(v) for v in dom) or any(not _is_safe_u64(w) for w in wts):
                return None
            fold_dists[step.nid] = (dom, wts)

    ranges = _compute_static_int_ranges(
        (st.node for st in plan.steps if st.kind not in ("REQUIRE", "WEIGHT")),
        fold_dists=fold_dists,
        prior_tables=scaled_int.prior_tables if scaled_int is not None else None,
    )
    prior_tables: list[list[int]] = []
    prior_idx_map: dict[int, int] = {}
    lut_tables: list[list[int]] = []
    lut_idx_map: dict[int, int] = {}

    def _layout_ranges(live_vars: tuple[int, ...]) -> list[tuple[bool, int, int]]:
        return [ranges.get(v, (False, 0, 0)) for v in live_vars]

    def _make_operand(nid: int, slots: dict[int, int]) -> tuple[bool, int] | None:
        if nid in const_vals:
            c = const_vals[nid]
            if not _is_safe_i64(c):
                return None
            return (True, int(c))
        if nid not in slots:
            return None
        return (False, slots[nid])

    # Collect non-CONST steps
    active_steps: list[tuple[int, Step]] = [
        (idx, st) for idx, st in enumerate(plan.steps) if st.kind != "CONST"
    ]
    native_steps: list[tuple[Any, ...]] = []
    has_dynamic_weight = False
    n_active = len(active_steps)
    i = 0

    while i < n_active:
        orig_idx, step = active_steps[i]
        kind = step.kind

        if kind in ("CHOOSE", "NTT_FOLD"):
            if kind == "NTT_FOLD":
                dom, wts = fold_dists[step.nid]
            elif scaled_int is not None and step.nid in scaled_int.choice_weights:
                dom = step.node.data[0]
                wts = scaled_int.choice_weights[step.nid]
            else:
                dom, wts = step.node.data

            if not dom or any(not _is_safe_i64(v) for v in dom):
                return None
            dom_ints = [int(v) for v in dom]
            if wts is None:
                wts_ints = [1] * len(dom_ints)
                all_unit = True
            else:
                if any(not _is_safe_u64(w) for w in wts):
                    return None
                wts_ints = [int(w) for w in wts]
                all_unit = all(w == 1 for w in wts_ints)

            distinct = len(set(dom_ints)) == len(dom_ints)
            n_in = len(step.live_in)
            if n_in >= _MAX_REGISTERS:
                return None
            keep = list(step.keep_indices)
            is_append = len(keep) == n_in + 1 and keep == list(range(n_in + 1))
            is_identity = len(keep) == n_in and keep == list(range(n_in))
            out_ranges = _layout_ranges(step.live_out)
            native_steps.append(
                (
                    0,
                    orig_idx,
                    dom_ints,
                    wts_ints,
                    all_unit,
                    distinct,
                    n_in,
                    keep,
                    is_append,
                    is_identity,
                    out_ranges,
                )
            )
            i += 1
            continue

        if kind == "WEIGHT" and step.nid in const_vals:
            if scaled_int is not None and step.nid in scaled_int.const_weights:
                cw = scaled_int.const_weights[step.nid]
            else:
                cw = const_vals[step.nid]
            if _is_safe_u64(cw):
                native_steps.append((2, orig_idx, int(cw), _layout_ranges(step.live_out)))
                i += 1
                continue
            elif not _is_safe_i64(cw):
                return None
            # Negative constant weight falls through to FusedChain Weight op

        # Collect maximal contiguous run of deterministic OP / REQUIRE / dynamic WEIGHT steps
        j = i
        while j < n_active:
            _, st = active_steps[j]
            if st.kind in ("OP", "REQUIRE"):
                j += 1
            elif st.kind == "WEIGHT":
                if st.nid in const_vals:
                    cw_check = (
                        scaled_int.const_weights[st.nid]
                        if (scaled_int is not None and st.nid in scaled_int.const_weights)
                        else const_vals[st.nid]
                    )
                    if _is_safe_u64(cw_check):
                        break  # Handle nonnegative constant weight as ConstWeight
                j += 1
            else:
                break

        if j == i:
            return None

        run = active_steps[i:j]
        first_idx, first_step = run[0]
        _, last_step = run[-1]
        slots: dict[int, int] = dict(first_step.in_index)
        n_in = len(first_step.live_in)
        next_reg = n_in
        ops_spec: list[tuple[Any, ...]] = []

        for _, st in run:
            if st.kind == "REQUIRE":
                op_arg = _make_operand(st.nid, slots)
                if op_arg is None:
                    return None
                ops_spec.append((25, op_arg))
            elif st.kind == "WEIGHT":
                has_dynamic_weight = True
                if st.nid in const_vals:
                    cw_v = (
                        scaled_int.const_weights[st.nid]
                        if (scaled_int is not None and st.nid in scaled_int.const_weights)
                        else const_vals[st.nid]
                    )
                    if not _is_safe_i64(cw_v):
                        return None
                    ops_spec.append((26, (True, int(cw_v))))
                else:
                    op_arg = _make_operand(st.nid, slots)
                    if op_arg is None:
                        return None
                    ops_spec.append((26, op_arg))
            else:
                # OP
                if next_reg >= _MAX_REGISTERS:
                    return None
                node = st.node
                op = node.op
                args = node.args
                if op == "CALL":
                    lut = getattr(node.data, "_twofoil_lut", None)
                    if lut is None or len(args) != 1 or not all(_is_safe_i64(x) for x in lut):
                        return None
                    op_arg = _make_operand(args[0], slots)
                    if op_arg is None:
                        return None
                    t_idx = lut_idx_map.get(id(lut))
                    if t_idx is None:
                        t_idx = len(lut_tables)
                        lut_tables.append([int(x) for x in lut])
                        lut_idx_map[id(lut)] = t_idx
                    ops_spec.append((22, op_arg, t_idx))
                elif op == "PRIOR":
                    tbl = (
                        scaled_int.prior_tables[node.nid]
                        if (scaled_int is not None and node.nid in scaled_int.prior_tables)
                        else node.data
                    )
                    if len(args) != 1 or not all(_is_safe_u64(x) for x in tbl):
                        return None
                    op_arg = _make_operand(args[0], slots)
                    if op_arg is None:
                        return None
                    t_idx = prior_idx_map.get(node.nid)
                    if t_idx is None:
                        t_idx = len(prior_tables)
                        prior_tables.append([int(x) for x in tbl])
                        prior_idx_map[node.nid] = t_idx
                    ops_spec.append((21, op_arg, t_idx))
                elif op == "AFFINE_XOR":
                    if not _is_safe_i64(node.data):
                        return None
                    base = int(node.data)
                    reg_list: list[int] = []
                    for a in args:
                        if a in const_vals:
                            if not _is_safe_i64(const_vals[a]):
                                return None
                            base ^= int(const_vals[a])
                        else:
                            if a not in slots:
                                return None
                            reg_list.append(slots[a])
                    ops_spec.append((23, base, reg_list))
                elif op in ("AFFINE_MOD", "AFFINE_BIT"):
                    mod_p, coeffs, const_rhs = node.data
                    if not _is_safe_i64(mod_p) or int(mod_p) <= 0:
                        return None
                    mp = int(mod_p)
                    rhs = int(const_rhs)
                    pairs: list[tuple[int, int]] = []
                    for a, c in zip(args, coeffs):
                        if not _is_safe_i64(c):
                            return None
                        ci = int(c)
                        if a in const_vals:
                            if not _is_safe_i64(const_vals[a]):
                                return None
                            rhs -= ci * int(const_vals[a])
                        else:
                            if a not in slots:
                                return None
                            pairs.append((slots[a], ci))
                    rhs %= mp
                    ops_spec.append((24, mp, rhs, pairs, op == "AFFINE_BIT"))
                elif op in ("NEG", "LNOT"):
                    op_arg = _make_operand(args[0], slots)
                    if op_arg is None:
                        return None
                    ops_spec.append((_OP_CODES[op], op_arg))
                elif op == "WHERE":
                    a0 = _make_operand(args[0], slots)
                    a1 = _make_operand(args[1], slots)
                    a2 = _make_operand(args[2], slots)
                    if a0 is None or a1 is None or a2 is None:
                        return None
                    ops_spec.append((20, a0, a1, a2))
                elif op in _OP_CODES and len(args) == 2:
                    a0 = _make_operand(args[0], slots)
                    a1 = _make_operand(args[1], slots)
                    if a0 is None or a1 is None:
                        return None
                    ops_spec.append((_OP_CODES[op], a0, a1))
                else:
                    return None

                slots[st.nid] = next_reg
                next_reg += 1

        if any(v not in slots for v in last_step.live_out):
            return None
        keep = [slots[v] for v in last_step.live_out]
        pure_filter_identity = len(keep) == n_in and keep == list(range(n_in))
        out_ranges = _layout_ranges(last_step.live_out)
        native_steps.append(
            (
                1,
                first_idx,
                n_in,
                next_reg,
                ops_spec,
                keep,
                pure_filter_identity,
                out_ranges,
            )
        )
        i = j

    final_live = active_steps[-1][1].live_out if active_steps else ()
    final_ranges = _layout_ranges(final_live)
    spec = {
        "steps": native_steps,
        "prior_tables": prior_tables,
        "lut_tables": lut_tables,
        "final_ranges": final_ranges,
    }
    return CompiledNativeSpec(
        spec=spec,
        out_is_bool=out_is_bool,
        has_dynamic_weight=has_dynamic_weight,
    )


def run_native_frontier(
    plan: CompiledPlan,
    *,
    mode: str = "auto",
    upper_bound: int | None = None,
    mod_p: int | None = None,
    require_nonneg: bool = False,
    max_frontier_states: int | None = None,
    scaled_int: Any | None = None,
    fold_cache: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] | None = None,
    eval_fold_fn: Any | None = None,
    format_frontier_error_fn: Any | None = None,
    step_live_labels_fn: Any | None = None,
    query: str | None = None,
) -> tuple[dict[tuple[Any, ...], int], tuple[int, int, int, str, int]] | None:
    """Run `plan` on the Rust native frontier-DP engine if available and eligible.

    Returns `(frontier_dict, (peak_states, expanded, merged, engine_name, num_primes))`
    or `None` if ineligible / runtime overflow requires falling back to pure Python.
    """
    mod = get_native_module()
    if mod is None:
        return None
    if mode == "modp" and mod_p is None:
        return None
    if mod_p is not None and (mod_p <= 0 or mod_p >= (1 << 63)):
        return None

    compiled_native = compile_native_spec(
        plan,
        scaled_int=scaled_int,
        fold_cache=fold_cache,
        eval_fold_fn=eval_fold_fn,
    )
    if compiled_native is None:
        return None

    # If the model has dynamic weights, upper_bound from count_bound() is None;
    # don't invoke CRT mode without a valid upper bound.
    eff_mode = mode
    if eff_mode == "crt" and upper_bound is None:
        return None

    try:
        entries, stats_tup = mod.run_frontier(
            compiled_native.spec,
            mode=eff_mode,
            upper_bound=upper_bound,
            mod_p=mod_p,
            require_nonneg=require_nonneg,
            max_frontier_states=max_frontier_states,
        )
    except ValueError as exc:
        if str(exc) == "NEGATIVE_WEIGHT":
            raise ValueError("Probability weights must be nonnegative") from None
        return None
    except OverflowError:
        # Includes PyO3 conversion failures, e.g. a Python limit larger than usize.
        return None
    except RuntimeError as exc:
        msg = str(exc)
        if msg.startswith("FRONTIER_TOO_WIDE:"):
            _, s_idx_s, actual_s = msg.split(":")
            step_idx = int(s_idx_s)
            actual = int(actual_s)
            if format_frontier_error_fn is not None:
                labels = (
                    step_live_labels_fn(plan, plan.steps[step_idx])
                    if (step_live_labels_fn is not None and 0 <= step_idx < len(plan.steps))
                    else None
                )
                raise format_frontier_error_fn(
                    plan,
                    query=query,
                    actual_frontier_states=actual,
                    max_frontier_states=max_frontier_states,
                    step_index=step_idx,
                    step_live_vars=labels,
                ) from None
            raise
        if msg.startswith("FALLBACK:"):
            return None
        raise

    out_dict: dict[tuple[Any, ...], int] = {}
    if compiled_native.out_is_bool:
        for k, v in entries:
            if v != 0:
                out_dict[(bool(k[0]),)] = v
    else:
        for k, v in entries:
            if v != 0:
                out_dict[k] = v
    return out_dict, stats_tup


def run_native_sliced_scalar_batch(
    plans: Sequence[CompiledPlan],
    slice_weights: Sequence[int],
    *,
    workers: int = 1,
    upper_bound: int | None = None,
    mod_p: int | None = None,
    require_nonneg: bool = False,
    max_frontier_states: int | None = None,
    scaled_ints: Sequence[Any | None] | None = None,
    eval_fold_fn: Any | None = None,
) -> tuple[int, tuple[int, int, int, str, int]] | None:
    """Execute a batch of residual sliced plans in parallel in Rust with Rayon."""
    mod = get_native_module()
    if mod is None or not plans or len(slice_weights) != len(plans):
        return None
    if scaled_ints is not None and len(scaled_ints) != len(plans):
        return None
    if mod_p is not None and (mod_p <= 0 or mod_p >= (1 << 63)):
        return None
    if any(type(w) is not int or w < 0 for w in slice_weights):
        return None

    specs: list[dict[str, Any]] = []
    for idx, p in enumerate(plans):
        sc = scaled_ints[idx] if scaled_ints is not None else None
        cn = compile_native_spec(p, scaled_int=sc, eval_fold_fn=eval_fold_fn)
        if cn is None or cn.spec["final_ranges"]:
            return None
        specs.append(cn.spec)

    try:
        total, stats_tup = mod.run_sliced_scalar(
            specs,
            list(slice_weights),
            workers=workers,
            upper_bound=upper_bound,
            mod_p=mod_p,
            require_nonneg=require_nonneg,
            max_frontier_states=max_frontier_states,
        )
        return int(total), stats_tup
    except TypeError as exc:
        # Earlier extensions cannot enforce the caller's thread limit.
        if "unexpected keyword argument 'workers'" in str(exc):
            return None
        raise
    except (RuntimeError, OverflowError, ValueError) as exc:
        msg = str(exc)
        if msg.startswith("FALLBACK:") or msg.startswith("FRONTIER_TOO_WIDE:"):
            return None
        if msg == "NEGATIVE_WEIGHT":
            raise ValueError("Probability weights must be nonnegative") from None
        return None
