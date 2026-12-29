"""Exact transfer-matrix discovery and repeated-squaring exponentiation (M^n) for SCAN / UNTIL."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from twofoil.ir import Node, ScanSpec, TracedProgram
from twofoil.semirings import (
    ExactIntSemiring,
    FloatSemiring,
    FractionSemiring,
    ModPSemiring,
    ProbabilitySemiring,
    Semiring,
)

# Guard against silently hanging on astronomical unreduced integers (e.g. 2^(10^9) without mod).
_MAX_EXACT_INT_BITS = 1_000_000


def flatten_state_value(struct: Any, val: Any) -> tuple[Any, ...]:
    """Flatten a runtime frontier state value according to `struct` into leaf values."""
    tag, payload = struct
    if tag == "EXPR":
        return (val,)
    if tag in ("TUPLE", "LIST"):
        out: list[Any] = []
        for s, v in zip(payload, val):
            out.extend(flatten_state_value(s, v))
        return tuple(out)
    if tag == "DICT":
        _, val_structs = payload
        out = []
        for s, v in zip(val_structs, val):
            out.extend(flatten_state_value(s, v))
        return tuple(out)
    raise ValueError(f"Unknown state structure tag: {tag!r}")


def _eval_pure_stop(
    stop_prog: TracedProgram,
    input_nids: tuple[int, ...],
    flat_vals: tuple[Any, ...],
    eval_op_fn: Any,
) -> bool:
    """Evaluate a pure deterministic `stop_prog` on concrete input leaf values."""
    env: dict[int, Any] = {nid: val for nid, val in zip(input_nids, flat_vals)}
    for node in stop_prog.nodes:
        op = node.op
        if op == "INPUT":
            continue
        if op == "CONST":
            env[node.nid] = node.data
        else:
            env[node.nid] = eval_op_fn(node, [env[a] for a in node.args])
    assert stop_prog.output_nid is not None
    return bool(env[stop_prog.output_nid])


def _matmul_int(
    a: list[list[int]],
    b: list[list[int]],
    k_dim: int,
    *,
    steps: int,
    query: str | None,
) -> list[list[int]]:
    out: list[list[int]] = []
    for row_a in a:
        acc = [0] * k_dim
        for k, aik in enumerate(row_a):
            if not aik:
                continue
            row_b = b[k]
            for j, bkj in enumerate(row_b):
                if bkj:
                    acc[j] += aik * bkj
        for v in acc:
            if v.bit_length() > _MAX_EXACT_INT_BITS:
                hint = (
                    "pass `mod=...` for exact modular counts"
                    if query in ("count", "mass", None)
                    else "pass `exact=False` or use a smaller horizon"
                )
                raise ValueError(
                    f"Exact unreduced integer mass at steps={steps:,} exceeded "
                    f"{_MAX_EXACT_INT_BITS:,} bits; {hint}."
                )
        out.append(acc)
    return out


def _matmul_mod(a: list[list[int]], b: list[list[int]], k_dim: int, mod: int) -> list[list[int]]:
    out: list[list[int]] = []
    for row_a in a:
        acc = [0] * k_dim
        for k, aik in enumerate(row_a):
            if not aik:
                continue
            row_b = b[k]
            for j, bkj in enumerate(row_b):
                if bkj:
                    acc[j] += aik * bkj
        out.append([v % mod for v in acc])
    return out


def _matmul_float(a: list[list[float]], b: list[list[float]], k_dim: int) -> list[list[float]]:
    out: list[list[float]] = []
    for row_a in a:
        acc = [0.0] * k_dim
        for k, aik in enumerate(row_a):
            if aik == 0.0:
                continue
            row_b = b[k]
            for j, bkj in enumerate(row_b):
                if bkj != 0.0:
                    acc[j] += aik * bkj
        out.append(acc)
    return out


def _matmul_generic(
    a: list[list[Any]],
    b: list[list[Any]],
    k_dim: int,
    semiring: Semiring[Any],
) -> list[list[Any]]:
    zero = semiring.zero
    add = semiring.add
    mul = semiring.mul
    is_zero = semiring.is_zero
    out: list[list[Any]] = []
    for row_a in a:
        acc = [zero] * k_dim
        for k, aik in enumerate(row_a):
            if is_zero(aik):
                continue
            row_b = b[k]
            for j, bkj in enumerate(row_b):
                if not is_zero(bkj):
                    prod = mul(aik, bkj)
                    if not is_zero(prod):
                        acc[j] = prod if is_zero(acc[j]) else add(acc[j], prod)
        out.append(acc)
    return out


def _check_int_bits(
    mat: list[list[int]],
    *,
    factor: int = 1,
    steps: int,
    query: str | None,
) -> None:
    limit = _MAX_EXACT_INT_BITS // max(1, factor)
    for row in mat:
        for v in row:
            if v.bit_length() > limit:
                hint = (
                    "pass `mod=...` for exact modular counts"
                    if query in ("count", "mass", None)
                    else "pass `exact=False` or use a smaller horizon"
                )
                raise ValueError(
                    f"Exact unreduced integer mass at steps={steps:,} would exceed "
                    f"{_MAX_EXACT_INT_BITS:,} bits; {hint}."
                )


def _pow_rows_int(
    rows: list[list[int]],
    mat: list[list[int]],
    steps: int,
    k_dim: int,
    *,
    query: str | None,
) -> list[list[int]]:
    res = rows
    base = mat
    e = steps
    while e > 0:
        if e & 1:
            res = _matmul_int(res, base, k_dim, steps=steps, query=query)
        e >>= 1
        if e:
            _check_int_bits(base, factor=2, steps=steps, query=query)
            base = _matmul_int(base, base, k_dim, steps=steps, query=query)
    return res


def _pow_rows_mod(
    rows: list[list[int]],
    mat: list[list[int]],
    steps: int,
    k_dim: int,
    mod: int,
) -> list[list[int]]:
    res = rows
    base = mat
    e = steps
    while e > 0:
        if e & 1:
            res = _matmul_mod(res, base, k_dim, mod)
        e >>= 1
        if e:
            base = _matmul_mod(base, base, k_dim, mod)
    return res


def _pow_rows_float(
    rows: list[list[float]],
    mat: list[list[float]],
    steps: int,
    k_dim: int,
    *,
    renorm_rows: bool = False,
) -> list[list[float]]:
    def _renorm(m: list[list[float]]) -> None:
        for row in m:
            s = math.fsum(row)
            if s > 0.0:
                inv = 1.0 / s
                for j in range(k_dim):
                    row[j] *= inv

    res = rows
    base = mat
    if renorm_rows:
        _renorm(base)
    e = steps
    while e > 0:
        if e & 1:
            res = _matmul_float(res, base, k_dim)
            if renorm_rows:
                _renorm(res)
        e >>= 1
        if e:
            base = _matmul_float(base, base, k_dim)
            if renorm_rows:
                _renorm(base)
    return res


def _pow_rows_generic(
    rows: list[list[Any]],
    mat: list[list[Any]],
    steps: int,
    k_dim: int,
    semiring: Semiring[Any],
) -> list[list[Any]]:
    res = rows
    base = mat
    e = steps
    while e > 0:
        if e & 1:
            res = _matmul_generic(res, base, k_dim, semiring)
        e >>= 1
        if e:
            base = _matmul_generic(base, base, k_dim, semiring)
    return res


def _sparse_iterate_rows(
    init_indices: Sequence[int],
    adj: list[list[tuple[int, Any]]],
    steps: int,
    semiring: Semiring[Any],
) -> list[dict[int, Any]]:
    """Apply `steps` sparse vector-matrix steps for each initial state index."""
    is_int = isinstance(semiring, ExactIntSemiring)
    is_mod = type(semiring) is ModPSemiring
    mod = semiring.mod if is_mod else 0
    add = semiring.add
    mul = semiring.mul
    is_zero = semiring.is_zero
    one = semiring.one

    results: list[dict[int, Any]] = []
    for s0 in init_indices:
        cur: dict[int, Any] = {s0: one}
        for _ in range(steps):
            nxt: dict[int, Any] = {}
            if is_int:
                for i, w in cur.items():
                    for j, ew in adj[i]:
                        prod = w * ew
                        if prod:
                            prev = nxt.get(j)
                            nxt[j] = prod if prev is None else prev + prod
            elif is_mod:
                for i, w in cur.items():
                    for j, ew in adj[i]:
                        prod = (w * ew) % mod
                        if prod:
                            prev = nxt.get(j)
                            nxt[j] = prod if prev is None else (prev + prod) % mod
            else:
                for i, w in cur.items():
                    for j, ew in adj[i]:
                        prod = mul(w, ew)
                        if not is_zero(prod):
                            prev = nxt.get(j)
                            nxt[j] = prod if prev is None else add(prev, prod)
            cur = nxt
            if not cur:
                break
        results.append(cur)
    return results


@dataclass(frozen=True)
class TransferResult:
    """Computed n-step transition rows `transitions[s_in] = [(s_out, mass), ...]`."""

    transitions: dict[Any, list[tuple[Any, Any]]]
    num_states: int
    used_matrix_pow: bool


def eval_scan_transfer(
    spec: ScanSpec,
    init_states: Sequence[Any],
    semiring: Semiring[Any],
    *,
    max_frontier_states: int | None = None,
    query: str | None = None,
    normalize_step_prior: bool = False,
    _compile_body: Any = None,
    _run_body: Any = None,
    _eval_op: Any = None,
    _format_limit_err: Any = None,
) -> TransferResult:
    """Discover reachable state space and compute exact `M^n` transitions from `init_states`."""
    steps = spec.steps
    unique_inits = list(dict.fromkeys(init_states))
    if not unique_inits:
        return TransferResult({}, 0, False)
    if steps == 0:
        one = semiring.one
        return TransferResult(
            {s: [(s, one)] for s in unique_inits},
            len(unique_inits),
            False,
        )

    body_plan = _compile_body(spec.body_prog, spec.input_nids)
    body_consts = {n.nid: n.data for n in body_plan.nodes if n.op == "CONST"}

    # Determine absorbing self-loop weight and optional step-prior normalization.
    is_float = isinstance(semiring, FloatSemiring)
    is_mod = type(semiring) is ModPSemiring
    is_int = isinstance(semiring, ExactIntSemiring)
    is_frac = isinstance(semiring, (FractionSemiring, ProbabilitySemiring))
    is_zero = semiring.is_zero

    prior_scale: Any = None
    if normalize_step_prior:
        if spec.step_prior_denom == 0:
            return TransferResult({s: [] for s in unique_inits}, len(unique_inits), False)
        if is_float:
            prior_scale = 1.0 / float(spec.step_prior_denom)
        elif is_frac:
            prior_scale = Fraction(1, 1) / (
                spec.step_prior_denom
                if isinstance(spec.step_prior_denom, Fraction)
                else Fraction(spec.step_prior_denom)
            )
        absorbing_w = semiring.one
    else:
        absorbing_w = semiring.coerce(spec.step_prior_denom)

    # Layer-bounded BFS from `unique_inits` up to `steps` layers.
    state_to_idx: dict[Any, int] = {}
    idx_to_state: list[Any] = []
    adj: list[list[tuple[int, Any]]] = []
    queue: deque[tuple[int, int]] = deque()  # (state_idx, depth)

    for s in unique_inits:
        idx = len(idx_to_state)
        state_to_idx[s] = idx
        idx_to_state.append(s)
        adj.append([])
        queue.append((idx, 0))

    init_indices = [state_to_idx[s] for s in unique_inits]
    stop_prog = spec.stop_prog
    input_nids = spec.input_nids
    state_struct = spec.state_struct
    out_nid = body_plan.output_nid

    converged = True
    while queue:
        idx, depth = queue.popleft()
        if depth >= steps:
            converged = False
            continue
        s_val = idx_to_state[idx]
        flat_vals = flatten_state_value(state_struct, s_val)

        if stop_prog is not None and _eval_pure_stop(stop_prog, input_nids, flat_vals, _eval_op):
            if not is_zero(absorbing_w):
                adj[idx] = [(idx, absorbing_w)]
            continue

        body_out = _run_body(body_plan, flat_vals, semiring)
        row: list[tuple[int, Any]] = []
        for out_key, mass in body_out.items():
            if is_zero(mass):
                continue
            if prior_scale is not None:
                mass = mass * prior_scale
                if is_zero(mass):
                    continue
            nxt_val = body_consts[out_nid] if out_nid in body_consts else out_key[0]
            j = state_to_idx.get(nxt_val)
            if j is None:
                j = len(idx_to_state)
                if max_frontier_states is not None and j + 1 > max_frontier_states:
                    if _format_limit_err is not None:
                        raise _format_limit_err(j + 1)
                    raise RuntimeError(f"SCAN state space exceeded max_frontier_states={max_frontier_states}")
                state_to_idx[nxt_val] = j
                idx_to_state.append(nxt_val)
                adj.append([])
                queue.append((j, depth + 1))
            row.append((j, mass))
        adj[idx] = row

    k_dim = len(idx_to_state)
    r_dim = len(init_indices)
    nnz = sum(len(row) for row in adj)

    # Choose between sparse vector-matrix iteration and repeated squaring M^n.
    # Repeated squaring requires the full reachable state space (`converged`).
    log_n = max(1, steps.bit_length())
    use_sparse_iter = (
        not converged
        or steps <= 4
        or (steps * r_dim * max(1, nnz) <= log_n * (k_dim * k_dim * min(k_dim, max(1, nnz)) + r_dim * k_dim * k_dim) // 4)
    )

    if use_sparse_iter:
        sparse_rows = _sparse_iterate_rows(init_indices, adj, steps, semiring)
        transitions: dict[Any, list[tuple[Any, Any]]] = {}
        for s0, row_dict in zip(unique_inits, sparse_rows):
            transitions[s0] = [(idx_to_state[j], w) for j, w in row_dict.items() if not is_zero(w)]
        return TransferResult(transitions, k_dim, False)

    # Repeated squaring M^n!
    if is_mod:
        mod = semiring.mod
        mat_mod = [[0] * k_dim for _ in range(k_dim)]
        for i, row in enumerate(adj):
            r_i = mat_mod[i]
            for j, w in row:
                r_i[j] = (r_i[j] + w) % mod
        rows_mod = [[0] * k_dim for _ in range(r_dim)]
        for r_i, s0_idx in enumerate(init_indices):
            rows_mod[r_i][s0_idx] = 1 % mod
        res_mod = _pow_rows_mod(rows_mod, mat_mod, steps, k_dim, mod)
        transitions = {}
        for s0, r_vec in zip(unique_inits, res_mod):
            transitions[s0] = [(idx_to_state[j], w) for j, w in enumerate(r_vec) if w]
        return TransferResult(transitions, k_dim, True)

    if is_int:
        mat_int = [[0] * k_dim for _ in range(k_dim)]
        for i, row in enumerate(adj):
            r_i = mat_int[i]
            for j, w in row:
                r_i[j] += w
        rows_int = [[0] * k_dim for _ in range(r_dim)]
        for r_i, s0_idx in enumerate(init_indices):
            rows_int[r_i][s0_idx] = 1
        res_int = _pow_rows_int(rows_int, mat_int, steps, k_dim, query=query)
        transitions = {}
        for s0, r_vec in zip(unique_inits, res_int):
            transitions[s0] = [(idx_to_state[j], w) for j, w in enumerate(r_vec) if w]
        return TransferResult(transitions, k_dim, True)

    if is_frac:
        # Clear rational denominators once, exponentiate in exact `int`, then divide by L^n!
        denom_lcm = 1
        for row in adj:
            for _, w in row:
                fw = w if isinstance(w, Fraction) else Fraction(w)
                denom_lcm = math.lcm(denom_lcm, fw.denominator)
        mat_int = [[0] * k_dim for _ in range(k_dim)]
        entry_gcd = denom_lcm
        for i, row in enumerate(adj):
            r_i = mat_int[i]
            for j, w in row:
                fw = w if isinstance(w, Fraction) else Fraction(w)
                scaled_v = fw.numerator * (denom_lcm // fw.denominator)
                r_i[j] += scaled_v
        for r_i in mat_int:
            for v in r_i:
                if v:
                    entry_gcd = math.gcd(entry_gcd, abs(v))
                    if entry_gcd == 1:
                        break
            if entry_gcd == 1:
                break
        if entry_gcd > 1:
            denom_lcm //= entry_gcd
            for r_i in mat_int:
                for j in range(k_dim):
                    r_i[j] //= entry_gcd

        if denom_lcm > 1 and steps * denom_lcm.bit_length() > _MAX_EXACT_INT_BITS:
            raise ValueError(
                f"Exact rational denominator at steps={steps:,} would exceed "
                f"{_MAX_EXACT_INT_BITS:,} bits; pass `exact=False` for IEEE-754 float "
                f"stationary/long-horizon distributions or use a smaller horizon."
            )

        rows_int = [[0] * k_dim for _ in range(r_dim)]
        for r_i, s0_idx in enumerate(init_indices):
            rows_int[r_i][s0_idx] = 1
        res_int = _pow_rows_int(rows_int, mat_int, steps, k_dim, query=query)
        denom_pow = 1 if denom_lcm == 1 else pow(denom_lcm, steps)
        transitions = {}
        for s0, r_vec in zip(unique_inits, res_int):
            transitions[s0] = [(idx_to_state[j], Fraction(w, denom_pow)) for j, w in enumerate(r_vec) if w]
        return TransferResult(transitions, k_dim, True)

    if is_float:
        mat_flt = [[0.0] * k_dim for _ in range(k_dim)]
        for i, row in enumerate(adj):
            r_i = mat_flt[i]
            for j, w in row:
                r_i[j] += float(w)
        rows_flt = [[0.0] * k_dim for _ in range(r_dim)]
        for r_i, s0_idx in enumerate(init_indices):
            rows_flt[r_i][s0_idx] = 1.0
        renorm_stochastic = (
            normalize_step_prior
            and not spec.body_prog.requires
            and not spec.body_prog.weights
            and not any(n.op == "SCAN" for n in spec.body_prog.nodes)
        )
        res_flt = _pow_rows_float(rows_flt, mat_flt, steps, k_dim, renorm_rows=renorm_stochastic)
        transitions = {}
        for s0, r_vec in zip(unique_inits, res_flt):
            transitions[s0] = [(idx_to_state[j], w) for j, w in enumerate(r_vec) if w != 0.0]
        return TransferResult(transitions, k_dim, True)

    # Generic semiring (PolySemiring, DualSemiring, BivariateDualSemiring, etc.)
    zero = semiring.zero
    one = semiring.one
    add = semiring.add
    mat_gen = [[zero] * k_dim for _ in range(k_dim)]
    for i, row in enumerate(adj):
        r_i = mat_gen[i]
        for j, w in row:
            r_i[j] = w if is_zero(r_i[j]) else add(r_i[j], w)
    rows_gen = [[zero] * k_dim for _ in range(r_dim)]
    for r_i, s0_idx in enumerate(init_indices):
        rows_gen[r_i][s0_idx] = one
    res_gen = _pow_rows_generic(rows_gen, mat_gen, steps, k_dim, semiring)
    transitions = {}
    for s0, r_vec in zip(unique_inits, res_gen):
        transitions[s0] = [(idx_to_state[j], w) for j, w in enumerate(r_vec) if not is_zero(w)]
    return TransferResult(transitions, k_dim, True)
