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

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import gcd, prod

from twofoil.ntt import crt_reconstruct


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
    return prod(_subgroup_size_prime_power(parity_matrix, p, pk)
                for p, pk in _prime_powers(modulus))


def _prime_powers(modulus: int) -> Iterable[tuple[int, int]]:
    """Yield the prime and full prime-power factor for each CRT component."""
    d = 2
    while d * d <= modulus:
        if modulus % d == 0:
            pk = 1
            while modulus % d == 0:
                modulus //= d
                pk *= d
            yield d, pk
        d += 1 if d == 2 else 2
    if modulus > 1:
        yield modulus, modulus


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


def _local_digits(
    matrix: Sequence[Sequence[int]], rhs: Sequence[int], order: tuple[int, ...], q: int,
) -> tuple[list[int], dict[int, list[int]]] | None:
    """Project out one coordinate at a time over a prime power q."""
    rows = [[x % q for x in row] + [b % q] for row, b in zip(matrix, rhs)]
    sizes = [q] * len(order)
    rules: dict[int, list[int]] = {}
    for col in reversed(order):
        # Over a prime power, the smallest gcd divides every other entry.
        pivot = min((i for i, row in enumerate(rows) if row[col]),
                    key=lambda i: gcd(rows[i][col], q), default=None)
        if pivot is None:
            continue
        row = rows.pop(pivot)
        d = sizes[col] = gcd(row[col], q)
        inv = pow(row[col] // d, -1, q)
        row = [x * inv % q for x in row]
        for other in rows:
            if other[col]:
                factor = other[col] // d
                other[:] = [(x - factor * y) % q for x, y in zip(other, row)]
        if d == 1:
            # Back-substitute so rules mention only earlier non-forced digits.
            for other in rules.values():
                if other[col]:
                    factor = other[col]
                    other[:] = [(x - factor * y) % q for x, y in zip(other, row)]
            rules[col] = row
        else:
            # d*x = b has d lifts precisely when d divides b. Multiplying by
            # q/d keeps that condition on the prefix, including the RHS.
            rows.append([x * (q // d) % q for x in row])
    if any(row[-1] for row in rows):
        return None
    return sizes, rules


def successive_digits(
    parity_matrix: Sequence[Sequence[int]],
    rhs: Sequence[int] | None = None,
    order: Sequence[int] | None = None,
    modulus: int = 2,
) -> SuccessiveDigitSpec:
    """Compute successive digit sizes and affine rules for H x = rhs modulo m.

    Each size counts the extensions of a feasible prefix in `order`. A size
    of one gives a forced rule. Composite moduli may also have partial digits
    with several, but fewer than m, possible values. An inconsistent system
    has code size zero and no rules.
    """
    if type(modulus) is not int or modulus < 2:
        raise ValueError("modulus must be an integer >= 2")
    m = len(parity_matrix)
    n = len(parity_matrix[0]) if m else 0
    if any(len(row) != n for row in parity_matrix):
        raise ValueError("parity_matrix rows must have equal length")
    ord_tuple = tuple(range(n)) if order is None else tuple(order)
    if len(ord_tuple) != n or set(ord_tuple) != set(range(n)):
        raise ValueError("order must be a permutation of range(n)")
    rhs_vec = [0] * m if rhs is None else rhs
    if len(rhs_vec) != m:
        raise ValueError("rhs length must match number of rows in parity_matrix")
    if not m:
        return SuccessiveDigitSpec((), (), (), {}, 1)

    sizes = [1] * n
    moduli = []
    components = []
    for _, q in _prime_powers(modulus):
        local = _local_digits(parity_matrix, rhs_vec, ord_tuple, q)
        if local is None:
            return SuccessiveDigitSpec(ord_tuple, (0,) * n, (), {}, 0)
        local_sizes, rules = local
        sizes = [a * b for a, b in zip(sizes, local_sizes)]
        moduli.append(q)
        components.append(rules)

    # A coordinate is forced iff it is forced in every CRT component.
    forced = {}
    for v in ord_tuple:
        if sizes[v] != 1:
            continue
        row = components[0][v]
        if len(components) > 1:
            row = [crt_reconstruct(entries, moduli)
                   for entries in zip(*(rules[v] for rules in components))]
        coeffs = {i: x for i, x in enumerate(row[:-1]) if i != v and x}
        forced[v] = (modulus, coeffs, row[-1])
    return SuccessiveDigitSpec(
        order=ord_tuple,
        digit_sizes=tuple(sizes[v] for v in ord_tuple),
        free_vars=tuple(v for v in ord_tuple if sizes[v] > 1),
        forced_rules=forced,
        code_size=prod(sizes),
    )
