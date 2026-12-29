"""Abelian subgroup / coset compiler passes (Arithmetic Tensor Geometry, Appendix A).

Implements:
- Exact Forney-Trott cut rank formula (Theorem A.1):
      r_{T_C}(S) = |pi_S(C)| * |pi_{J\\S}(C)| / |C|
- Successive-digit coset reparametrization (Lemma A.4):
      m_j = |pi_{S_j u {j}}(C)| / |pi_{S_j}(C)|
  turning linear/XOR/modular constraints into independent local draws +
  deterministic affine decoding rules with zero wasted forks.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from typing import Iterable, Sequence


@dataclass(frozen=True)
class SuccessiveDigitSpec:
    """Result of Lemma A.4 successive-digit decomposition along a variable order."""

    order: tuple[int, ...]
    digit_sizes: tuple[int, ...]
    free_vars: tuple[int, ...]
    forced_rules: dict[int, tuple[int, dict[int, int], int]]
    # forced_rules[var] = (modulus, {pred_var: coeff, ...}, constant_rhs)
    # meaning: var == (constant_rhs - sum(coeff * pred_var)) % modulus
    code_size: int


def _rref_mod_prime(matrix: Sequence[Sequence[int]], p: int) -> tuple[list[list[int]], list[int]]:
    """Reduced row echelon form over prime field F_p."""
    if not matrix:
        return [], []
    m = len(matrix)
    n = len(matrix[0])
    a = [[x % p for x in row] for row in matrix]
    pivots: list[int] = []
    r = 0
    for c in range(n):
        pivot = None
        for i in range(r, m):
            if a[i][c] % p != 0:
                pivot = i
                break
        if pivot is None:
            continue
        a[r], a[pivot] = a[pivot], a[r]
        inv = pow(a[r][c], -1, p)
        a[r] = [(x * inv) % p for x in a[r]]
        for i in range(m):
            if i != r and a[i][c] != 0:
                factor = a[i][c]
                a[i] = [(a[i][j] - factor * a[r][j]) % p for j in range(n)]
        pivots.append(c)
        r += 1
        if r == m:
            break
    return a[:r], pivots


def _rank_mod_prime(matrix: Sequence[Sequence[int]], p: int) -> int:
    if not matrix or not matrix[0]:
        return 0
    _, pivots = _rref_mod_prime(matrix, p)
    return len(pivots)


def _nullspace_basis_mod_prime(parity_matrix: Sequence[Sequence[int]], p: int) -> list[list[int]]:
    """Return a basis of ker(H) over F_p as rows."""
    if not parity_matrix:
        return []
    n = len(parity_matrix[0])
    rref, pivots = _rref_mod_prime(parity_matrix, p)
    pivot_set = set(pivots)
    free_cols = [c for c in range(n) if c not in pivot_set]
    basis: list[list[int]] = []
    for fc in free_cols:
        vec = [0] * n
        vec[fc] = 1
        for row, pc in zip(rref, pivots):
            vec[pc] = (-row[fc]) % p
        basis.append(vec)
    return basis


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    d = 2
    while d * d <= n:
        if n % d == 0:
            return False
        d += 1 if d == 2 else 2
    return True


def _subgroup_size_general(parity_matrix: Sequence[Sequence[int]], modulus: int) -> int:
    """Count solutions to H x = 0 (mod modulus) for small composite modulus or prime modulus."""
    if not parity_matrix:
        return 1
    n = len(parity_matrix[0])
    if _is_prime(modulus):
        rk = _rank_mod_prime(parity_matrix, modulus)
        return modulus ** (n - rk)
    # Factor modulus into prime powers and multiply (CRT).
    total = 1
    rem = modulus
    d = 2
    while d * d <= rem:
        if rem % d == 0:
            pk = 1
            while rem % d == 0:
                rem //= d
                pk *= d
            total *= _subgroup_size_prime_power(parity_matrix, d, pk)
        d += 1 if d == 2 else 2
    if rem > 1:
        rk = _rank_mod_prime(parity_matrix, rem)
        total *= rem ** (n - rk)
    return total


def _subgroup_size_prime_power(parity_matrix: Sequence[Sequence[int]], p: int, pk: int) -> int:
    """Exact |ker(H)| over Z/p^k Z via Smith Normal Form diagonals."""
    if not parity_matrix or not parity_matrix[0]:
        return 1
    n = len(parity_matrix[0])
    diag = _snf_diagonals_mod_pk(parity_matrix, p, pk)
    size = pk ** (n - len(diag))
    for d in diag:
        size *= gcd(d, pk)
    return size


def _snf_diagonals_mod_pk(matrix: Sequence[Sequence[int]], p: int, pk: int) -> list[int]:
    """Compute diagonal invariant factors modulo p^k (entries are powers of p dividing pk)."""
    a = [[x % pk for x in row] for row in matrix]
    m = len(a)
    n = len(a[0]) if m else 0
    diags: list[int] = []

    def val_p(x: int) -> int:
        if x % pk == 0:
            return 10**9
        v = 0
        while x % p == 0:
            x //= p
            v += 1
        return v

    r = 0
    c = 0
    while r < m and c < n:
        # Find entry with minimum p-adic valuation in submatrix [r:, c:]
        best_v = 10**9
        best_pos = None
        for i in range(r, m):
            for j in range(c, n):
                v = val_p(a[i][j])
                if v < best_v:
                    best_v = v
                    best_pos = (i, j)
        if best_pos is None or best_v >= 10**9:
            break
        bi, bj = best_pos
        a[r], a[bi] = a[bi], a[r]
        for i in range(m):
            a[i][c], a[i][bj] = a[i][bj], a[i][c]
        pv = p**best_v
        unit = (a[r][c] // pv) % pk
        inv_unit = pow(unit, -1, pk)
        for j in range(c, n):
            a[r][j] = (a[r][j] * inv_unit) % pk
        for i in range(r + 1, m):
            if a[i][c] != 0:
                q = a[i][c] // pv
                for j in range(c, n):
                    a[i][j] = (a[i][j] - q * a[r][j]) % pk
        for j in range(c + 1, n):
            if a[r][j] != 0:
                q = a[r][j] // pv
                for i in range(r, m):
                    a[i][j] = (a[i][j] - q * a[i][c]) % pk
        diags.append(pv)
        r += 1
        c += 1
    return diags


def abelian_cut_rank(
    parity_matrix: Sequence[Sequence[int]],
    subset: Iterable[int],
    modulus: int = 2,
) -> int:
    """Compute the exact Forney-Trott cut rank (ATG Theorem A.1) for a linear code.

    Given parity-check matrix `H` defining the subgroup code
    `C = {x in (Z/mZ)^n : H x = 0 (mod m)}` and a coordinate cut `S`, returns:

        r_{T_C}(S) = |pi_S(C)| * |pi_{J\\S}(C)| / |C|

    which equals the exact flattening rank (minimum state-space size) across cut `S`.
    """
    if not parity_matrix:
        return 1
    n = len(parity_matrix[0])
    s_set = set(subset)
    if not s_set or len(s_set) == n:
        return 1
    comp = [i for i in range(n) if i not in s_set]
    s_list = sorted(s_set)

    if _is_prime(modulus):
        basis = _nullspace_basis_mod_prime(parity_matrix, modulus)
        dim_c = len(basis)
        if dim_c == 0:
            return 1
        proj_s = [[v[j] for j in s_list] for v in basis]
        proj_comp = [[v[j] for j in comp] for v in basis]
        rk_s = _rank_mod_prime(proj_s, modulus)
        rk_comp = _rank_mod_prime(proj_comp, modulus)
        return modulus ** (rk_s + rk_comp - dim_c)

    # Exact formula via |pi_S(C)| = |C| / |ker(pi_S|_C)|
    # Note ker(pi_S|_C) = {x in C : x_i = 0 for all i in S}, i.e. solutions on comp only.
    code_size = _subgroup_size_general(parity_matrix, modulus)
    h_comp = [[row[j] for j in comp] for row in parity_matrix]
    h_s = [[row[j] for j in s_list] for row in parity_matrix]
    ker_s = _subgroup_size_general(h_comp, modulus)
    ker_comp = _subgroup_size_general(h_s, modulus)
    pi_s = code_size // ker_s
    pi_comp = code_size // ker_comp
    return (pi_s * pi_comp) // code_size


def successive_digits(
    parity_matrix: Sequence[Sequence[int]],
    rhs: Sequence[int] | None = None,
    order: Sequence[int] | None = None,
    modulus: int = 2,
) -> SuccessiveDigitSpec:
    """Compute Lemma A.4 successive digits & deterministic forced-variable rules.

    Reorders variables according to `order` (default `0..n-1`) and runs Gaussian
    elimination (reversed pivot priority so later variables are solved in terms
    of earlier ones). For a prime modulus `p`, each variable is either:
    - free (digit size `p`), or
    - forced (digit size `1`), uniquely determined as an affine combination of
      earlier variables in `order`.
    """
    if not parity_matrix:
        return SuccessiveDigitSpec((), (), (), {}, 1)
    m = len(parity_matrix)
    n = len(parity_matrix[0])
    ord_tuple = tuple(range(n)) if order is None else tuple(order)
    if len(ord_tuple) != n or set(ord_tuple) != set(range(n)):
        raise ValueError("order must be a permutation of range(n)")
    rhs_vec = [0] * m if rhs is None else [r % modulus for r in rhs]
    if len(rhs_vec) != m:
        raise ValueError("rhs length must match number of rows in parity_matrix")

    if not _is_prime(modulus):
        # Compute exact digit sizes via quotient subgroup sizes along the prefix order.
        code_size = _subgroup_size_general(parity_matrix, modulus)
        digit_sizes: list[int] = []
        prefix: list[int] = []
        prev_proj = 1
        for v in ord_tuple:
            prefix.append(v)
            rem = [j for j in range(n) if j not in prefix]
            if rem:
                h_rem = [[row[j] for j in rem] for row in parity_matrix]
                ker_size = _subgroup_size_general(h_rem, modulus)
            else:
                ker_size = 1
            cur_proj = code_size // ker_size
            digit_sizes.append(cur_proj // prev_proj)
            prev_proj = cur_proj
        free_vars = tuple(v for v, sz in zip(ord_tuple, digit_sizes) if sz > 1)
        return SuccessiveDigitSpec(
            order=ord_tuple,
            digit_sizes=tuple(digit_sizes),
            free_vars=free_vars,
            forced_rules={},
            code_size=code_size,
        )

    # For prime modulus p, build augmented matrix with columns ordered in REVERSE
    # of `ord_tuple`. Then RREF pivots correspond to the LATEST variable in each
    # constraint, expressing it solely in terms of strictly EARLIER variables!
    rev_order = list(reversed(ord_tuple))
    aug = [
        [parity_matrix[i][var] % modulus for var in rev_order] + [rhs_vec[i] % modulus]
        for i in range(m)
    ]
    rref, pivots = _rref_mod_prime(aug, modulus)

    # Check consistency: a pivot in the augmented RHS column means 0 = 1 (inconsistent).
    if n in pivots:
        return SuccessiveDigitSpec(
            order=ord_tuple,
            digit_sizes=(0,) * n,
            free_vars=(),
            forced_rules={},
            code_size=0,
        )

    forced_rules: dict[int, tuple[int, dict[int, int], int]] = {}
    forced_set: set[int] = set()
    for row, pcol in zip(rref, pivots):
        target_var = rev_order[pcol]
        forced_set.add(target_var)
        coeffs: dict[int, int] = {}
        for col in range(pcol + 1, n):
            c = row[col] % modulus
            if c != 0:
                coeffs[rev_order[col]] = c
        const_rhs = row[n] % modulus
        forced_rules[target_var] = (modulus, coeffs, const_rhs)

    digit_sizes_list = [1 if v in forced_set else modulus for v in ord_tuple]
    free_vars = tuple(v for v in ord_tuple if v not in forced_set)
    code_size = modulus ** len(free_vars)
    return SuccessiveDigitSpec(
        order=ord_tuple,
        digit_sizes=tuple(digit_sizes_list),
        free_vars=free_vars,
        forced_rules=forced_rules,
        code_size=code_size,
    )
