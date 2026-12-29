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

from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import gcd, log2, prod

from twofoil.ntt import crt_reconstruct


@dataclass(frozen=True)
class AbelianOrderResult:
    """Variable ordering minimizing exact Forney-Trott cut rank (ATG Theorem A.1)."""

    order: tuple[int, ...]
    cut_ranks: tuple[int, ...]
    peak_cut_rank: int
    log2_work: float
    blocks: tuple[tuple[int, ...], ...]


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


def _log2_sum_ranks(ranks: Sequence[int]) -> float:
    """Compute log2(sum(ranks)) cleanly without overflow on large integer ranks."""
    if not ranks:
        return 0.0
    total = sum(ranks)
    if total <= 1:
        return 0.0
    return log2(total)


def _f2_col_masks(parity_matrix: Sequence[Sequence[int]]) -> list[int]:
    """Pack each column of a mod-2 parity matrix into a Python int bitmask."""
    if not parity_matrix:
        return []
    n = len(parity_matrix[0])
    masks = [0] * n
    for r, row in enumerate(parity_matrix):
        bit = 1 << r
        for c, val in enumerate(row):
            if val & 1:
                masks[c] |= bit
    return masks


def _f2_basis_insert(basis: dict[int, int], mask: int) -> bool:
    """Insert `mask` into an XOR linear basis keyed by MSB bit_length; return True if rank grew."""
    x = mask
    while x:
        msb = x.bit_length()
        b = basis.get(msb)
        if b is None:
            basis[msb] = x
            return True
        x ^= b
    return False


def _f2_subset_rank(col_masks: Sequence[int], indices: Iterable[int]) -> int:
    basis: dict[int, int] = {}
    for idx in indices:
        m = col_masks[idx]
        if m:
            _f2_basis_insert(basis, m)
    return len(basis)


class _CutRankOracle:
    """Exact Forney-Trott cut-rank oracle matching `abelian_cut_rank(H, S, modulus)`.

    Uses the dual identity `log_p r_{T_C}(S) = rank(H_S) + rank(H_{J\\S}) - rank(H)`
    over prime fields (with integer bitmasks for p = 2) and falls back to exact
    `abelian_cut_rank` via Smith Normal Form for composite moduli.
    """

    def __init__(self, parity_matrix: Sequence[Sequence[int]], modulus: int) -> None:
        self.parity_matrix = [list(row) for row in parity_matrix]
        self.modulus = modulus
        self.n = len(self.parity_matrix[0]) if self.parity_matrix else 0
        self.is_prime = _is_prime(modulus)
        self.col_masks: list[int] | None = None
        self.total_rank: int = 0
        self.cols_mod_p: list[list[int]] | None = None
        if self.parity_matrix and self.is_prime:
            if modulus == 2:
                self.col_masks = _f2_col_masks(self.parity_matrix)
                self.total_rank = _f2_subset_rank(self.col_masks, range(self.n))
            else:
                self.cols_mod_p = [
                    [row[c] % modulus for row in self.parity_matrix]
                    for c in range(self.n)
                ]
                self.total_rank = _rank_mod_prime(self.parity_matrix, modulus)

    def _prime_subset_rank(self, indices: Sequence[int]) -> int:
        if not indices:
            return 0
        assert self.cols_mod_p is not None
        sub = [self.cols_mod_p[c] for c in indices]
        return _rank_mod_prime(sub, self.modulus)

    def cut_rank(self, subset: Iterable[int]) -> int:
        s_set = set(subset)
        if not self.parity_matrix or not s_set or len(s_set) == self.n:
            return 1
        if self.col_masks is not None:
            rk_s = _f2_subset_rank(self.col_masks, s_set)
            rk_comp = _f2_subset_rank(self.col_masks, (i for i in range(self.n) if i not in s_set))
            return 1 << (rk_s + rk_comp - self.total_rank)
        if self.is_prime:
            s_list = sorted(s_set)
            comp = [i for i in range(self.n) if i not in s_set]
            rk_s = self._prime_subset_rank(s_list)
            rk_comp = self._prime_subset_rank(comp)
            return self.modulus ** (rk_s + rk_comp - self.total_rank)
        return abelian_cut_rank(self.parity_matrix, s_set, modulus=self.modulus)

    def cut_profile(self, order: Sequence[int]) -> tuple[int, ...]:
        if self.n <= 1 or not self.parity_matrix:
            return ()
        if self.col_masks is not None:
            # Compute prefix and suffix ranks in O(n * rank) total bit ops!
            prefix_rks = [0] * (self.n - 1)
            p_basis: dict[int, int] = {}
            for i in range(self.n - 1):
                m = self.col_masks[order[i]]
                if m:
                    _f2_basis_insert(p_basis, m)
                prefix_rks[i] = len(p_basis)
            suffix_rks = [0] * (self.n - 1)
            s_basis: dict[int, int] = {}
            for i in range(self.n - 1, 0, -1):
                m = self.col_masks[order[i]]
                if m:
                    _f2_basis_insert(s_basis, m)
                suffix_rks[i - 1] = len(s_basis)
            tot = self.total_rank
            return tuple(1 << (prefix_rks[i] + suffix_rks[i] - tot) for i in range(self.n - 1))
        return tuple(self.cut_rank(order[: i + 1]) for i in range(self.n - 1))


def abelian_cut_profile(
    parity_matrix: Sequence[Sequence[int]],
    order: Sequence[int] | None = None,
    modulus: int = 2,
) -> tuple[int, ...]:
    """Compute the exact Forney-Trott cut rank across every prefix cut of `order`.

    Returns `(r(order[:1]), r(order[:2]), ..., r(order[:n-1]))` where each entry
    equals `abelian_cut_rank(parity_matrix, order[:k], modulus=modulus)`.
    """
    if type(modulus) is not int or modulus < 2:
        raise ValueError("modulus must be an integer >= 2")
    if not parity_matrix:
        return ()
    n = len(parity_matrix[0])
    if any(len(row) != n for row in parity_matrix):
        raise ValueError("parity_matrix rows must have equal length")
    ord_tuple = tuple(range(n)) if order is None else tuple(order)
    if len(ord_tuple) != n or set(ord_tuple) != set(range(n)):
        raise ValueError("order must be a permutation of range(n)")
    return _CutRankOracle(parity_matrix, modulus).cut_profile(ord_tuple)


def abelian_decoupled_blocks(
    parity_matrix: Sequence[Sequence[int]],
    modulus: int = 2,
) -> tuple[tuple[int, ...], ...]:
    """Partition variables into independent zero-cut-rank (decoupled) blocks.

    Across every returned block boundary `B`, `abelian_cut_rank(H, B, modulus) == 1`.
    Over prime moduli, computes the unique RREF of `H` so even algebraically hidden
    decouplings (masked by redundant row combinations) are discovered exactly.
    """
    if type(modulus) is not int or modulus < 2:
        raise ValueError("modulus must be an integer >= 2")
    if not parity_matrix:
        return ()
    n = len(parity_matrix[0])
    if any(len(row) != n for row in parity_matrix):
        raise ValueError("parity_matrix rows must have equal length")
    if n == 0:
        return ()

    if _is_prime(modulus):
        rows, _ = _rref_mod_prime(parity_matrix, modulus)
    else:
        rows = [[x % modulus for x in row] for row in parity_matrix]

    # Bipartite connected components on columns connected through non-zero rows.
    col_rows: list[list[int]] = [[] for _ in range(n)]
    row_cols: list[list[int]] = []
    for r_idx, row in enumerate(rows):
        nz = [c for c, v in enumerate(row) if v % modulus != 0]
        row_cols.append(nz)
        for c in nz:
            col_rows[c].append(r_idx)

    seen_c = [False] * n
    seen_r = [False] * len(rows)
    blocks: list[tuple[int, ...]] = []
    for start in range(n):
        if seen_c[start]:
            continue
        if not col_rows[start]:
            seen_c[start] = True
            blocks.append((start,))
            continue
        comp: list[int] = []
        queue = deque([start])
        seen_c[start] = True
        while queue:
            c = queue.popleft()
            comp.append(c)
            for r_idx in col_rows[c]:
                if seen_r[r_idx]:
                    continue
                seen_r[r_idx] = True
                for nb in row_cols[r_idx]:
                    if not seen_c[nb]:
                        seen_c[nb] = True
                        queue.append(nb)
        blocks.append(tuple(sorted(comp)))

    return tuple(blocks)


def _trellis_cost(ranks: Sequence[int]) -> tuple[int, float, float]:
    """Lexicographic trellis cost: (peak_cut_rank, log2_sum_ranks, sum_log2_ranks)."""
    if not ranks:
        return (1, 0.0, 0.0)
    peak = max(ranks)
    work = _log2_sum_ranks(ranks)
    rent = sum(log2(r) for r in ranks if r > 1)
    return (peak, round(work, 9), round(rent, 9))


def _order_block_trellis(
    sub_matrix: Sequence[Sequence[int]],
    modulus: int,
    locked_local: set[int],
    prefer_free_local: set[int],
    *,
    local_search: bool = True,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Order variables inside one coupled block to minimize exact Forney-Trott cut rank."""
    n = len(sub_matrix[0]) if sub_matrix else 0
    if n <= 1:
        return tuple(range(n)), ()
    if n == 2:
        ord2 = tuple(sorted(range(2), key=lambda c: (c not in locked_local, c not in prefer_free_local, c)))
        oracle = _CutRankOracle(sub_matrix, modulus)
        return ord2, oracle.cut_profile(ord2)

    oracle = _CutRankOracle(sub_matrix, modulus)
    row_cols: list[list[int]] = []
    col_rows: list[list[int]] = [[] for _ in range(n)]
    for r_idx, row in enumerate(sub_matrix):
        nz = [c for c, v in enumerate(row) if v % modulus != 0]
        row_cols.append(nz)
        for c in nz:
            col_rows[c].append(r_idx)

    # Natural order respecting locked_prefix (and prefer_free inside tiers)
    base_ord = tuple(
        sorted(range(n), key=lambda c: (c not in locked_local, c not in prefer_free_local, c))
    )
    best_ord = base_ord
    best_prof = oracle.cut_profile(base_ord)
    best_cost = _trellis_cost(best_prof)

    # Select diverse starting seeds (low-degree / peripheral within first eligible tier)
    first_tier = sorted(locked_local) if locked_local else list(range(n))
    first_tier.sort(key=lambda c: (len(col_rows[c]), c not in prefer_free_local, c))
    seeds: list[int] = first_tier[:2]
    if len(first_tier) > 2:
        # Add a 2-step BFS pseudo-peripheral start within the block
        s0 = first_tier[0]
        dist = {s0: 0}
        q = deque([s0])
        far = s0
        while q:
            u = q.popleft()
            if u in first_tier and (dist[u], -len(col_rows[u])) > (dist.get(far, -1), -len(col_rows[far])):
                far = u
            for r_idx in col_rows[u]:
                for nb in row_cols[r_idx]:
                    if nb not in dist:
                        dist[nb] = dist[u] + 1
                        q.append(nb)
        if far not in seeds:
            seeds.append(far)

    # Candidate cap for greedy evaluation keeps large blocks fast while remaining exact
    max_cands = 24 if oracle.is_prime else 12

    for seed in seeds:
        placed: list[int] = [seed]
        placed_set: set[int] = {seed}
        rem_locked = set(locked_local) - placed_set
        rem_free = (set(range(n)) - locked_local) - placed_set
        row_rem = [len(rc) for rc in row_cols]
        row_open = [False] * len(row_cols)
        for r_idx in col_rows[seed]:
            row_rem[r_idx] -= 1
            row_open[r_idx] = row_rem[r_idx] > 0

        # Maintain incremental prefix XOR basis for p = 2
        f2_p_basis: dict[int, int] | None = {} if oracle.col_masks is not None else None
        if f2_p_basis is not None and oracle.col_masks is not None and oracle.col_masks[seed]:
            _f2_basis_insert(f2_p_basis, oracle.col_masks[seed])

        while len(placed) < n:
            pool = rem_locked if rem_locked else rem_free
            if len(pool) == 1:
                chosen = next(iter(pool))
            else:
                # Prioritize variables adjacent to currently open rows (boundary frontier)
                frontier = [
                    c for c in pool if any(row_open[r_idx] for r_idx in col_rows[c])
                ]
                cands = frontier if frontier else sorted(pool)
                if len(cands) > max_cands:
                    cands.sort(
                        key=lambda c: (
                            sum(1 for r_idx in col_rows[c] if not row_open[r_idx]),
                            -sum(1 for r_idx in col_rows[c] if row_open[r_idx] and row_rem[r_idx] == 1),
                            len(col_rows[c]),
                            c not in prefer_free_local,
                            c,
                        )
                    )
                    cands = cands[:max_cands]

                chosen = cands[0]
                best_step_key: tuple[int, int, int, bool, int] | None = None
                for c in cands:
                    if oracle.col_masks is not None and f2_p_basis is not None:
                        # Exact rank(H_{prefix + c}) in O(rank) without mutating f2_p_basis
                        rk_p = len(f2_p_basis)
                        m = oracle.col_masks[c]
                        if m:
                            x = m
                            while x:
                                b = f2_p_basis.get(x.bit_length())
                                if b is None:
                                    rk_p += 1
                                    break
                                x ^= b
                        rk_comp = _f2_subset_rank(
                            oracle.col_masks,
                            (i for i in range(n) if i not in placed_set and i != c),
                        )
                        cr = 1 << (rk_p + rk_comp - oracle.total_rank)
                    else:
                        cr = oracle.cut_rank(placed_set | {c})
                    closed = sum(1 for r_idx in col_rows[c] if row_open[r_idx] and row_rem[r_idx] == 1)
                    opened = sum(1 for r_idx in col_rows[c] if not row_open[r_idx] and row_rem[r_idx] > 1)
                    step_key = (cr, -closed, opened, c not in prefer_free_local, c)
                    if best_step_key is None or step_key < best_step_key:
                        best_step_key = step_key
                        chosen = c

            placed.append(chosen)
            placed_set.add(chosen)
            rem_locked.discard(chosen)
            rem_free.discard(chosen)
            if f2_p_basis is not None and oracle.col_masks is not None and oracle.col_masks[chosen]:
                _f2_basis_insert(f2_p_basis, oracle.col_masks[chosen])
            for r_idx in col_rows[chosen]:
                row_rem[r_idx] -= 1
                row_open[r_idx] = row_rem[r_idx] > 0

        cand_ord = tuple(placed)
        cand_prof = oracle.cut_profile(cand_ord)
        cand_cost = _trellis_cost(cand_prof)
        if cand_cost < best_cost:
            best_ord, best_prof, best_cost = cand_ord, cand_prof, cand_cost

        # Also evaluate reverse order when no locked prefix restricts orientation
        if not locked_local:
            rev_ord = tuple(reversed(cand_ord))
            rev_prof = tuple(reversed(cand_prof))
            rev_cost = _trellis_cost(rev_prof)
            if rev_cost < best_cost:
                best_ord, best_prof, best_cost = rev_ord, rev_prof, rev_cost

    # Exact adjacent-swap local search: swapping ord[i] and ord[i+1] changes ONLY cut i!
    if local_search and n <= 96:
        cur = list(best_ord)
        prof = list(best_prof)
        max_passes = 8 if oracle.is_prime else 4
        for _ in range(max_passes):
            improved = False
            for i in range(n - 1):
                u, v = cur[i], cur[i + 1]
                # Never swap a locked-prefix variable past an unlocked variable.
                if (u in locked_local) != (v in locked_local):
                    continue
                alt_prefix = set(cur[:i])
                alt_prefix.add(v)
                new_cr = oracle.cut_rank(alt_prefix)
                if new_cr < prof[i]:
                    cur[i], cur[i + 1] = v, u
                    prof[i] = new_cr
                    improved = True
            if not improved:
                break
        cand_ord = tuple(cur)
        cand_prof = tuple(prof)
        cand_cost = _trellis_cost(cand_prof)
        if cand_cost < best_cost:
            best_ord, best_prof = cand_ord, cand_prof

    return best_ord, best_prof


def abelian_trellis_order(
    parity_matrix: Sequence[Sequence[int]],
    modulus: int = 2,
    *,
    locked_prefix: Iterable[int] = (),
    prefer_free: Iterable[int] = (),
    local_search: bool = True,
) -> AbelianOrderResult:
    """Compute a variable ordering minimizing exact Forney-Trott cut rank (ATG Theorem A.1).

    1. Splits the linear system into independent zero-cut-rank (decoupled) blocks
       via `abelian_decoupled_blocks()`.
    2. Orders each block by greedy minimum `abelian_cut_rank` + exact adjacent-swap
       local search (where each swap updates a single cut).
    3. Concatenates decoupled blocks without interleaving so cut rank equals 1
       across every block boundary.

    Optional `locked_prefix` keeps specified columns (e.g. non-unit divisors) before
    other columns within their block; `prefer_free` breaks ties toward keeping
    specified columns (e.g. weighted choices) earlier in the order.
    """
    if type(modulus) is not int or modulus < 2:
        raise ValueError("modulus must be an integer >= 2")
    if not parity_matrix:
        return AbelianOrderResult((), (), 1, 0.0, ())
    n = len(parity_matrix[0])
    if any(len(row) != n for row in parity_matrix):
        raise ValueError("parity_matrix rows must have equal length")
    if n == 0:
        return AbelianOrderResult((), (), 1, 0.0, ())

    locked_set = set(locked_prefix)
    prefer_set = set(prefer_free)
    raw_blocks = abelian_decoupled_blocks(parity_matrix, modulus=modulus)

    # For prime moduli, RREF discovers algebraically hidden decouplings; inside a
    # coupled block, prefer the original sparse parity-check rows whenever they
    # do not couple outside the block (avoids RREF fill-in hurting greedy ties).
    raw_mod_rows = [[x % modulus for x in row] for row in parity_matrix]
    rref_rows = _rref_mod_prime(parity_matrix, modulus)[0] if _is_prime(modulus) else raw_mod_rows

    ordered_blocks: list[tuple[int, int, tuple[int, ...], tuple[int, ...]]] = []
    for blk in raw_blocks:
        if len(blk) == 1:
            ordered_blocks.append((1, 1, blk, ()))
            continue
        blk_set = set(blk)
        # Check whether original rows touching `blk` are self-contained inside `blk`
        orig_touch = [
            row for row in raw_mod_rows
            if any(row[c] != 0 for c in blk)
        ]
        orig_clean = all(
            row[c] == 0
            for row in orig_touch
            for c in range(n)
            if c not in blk_set
        )
        if orig_clean and orig_touch:
            sub_rows = [[row[c] for c in blk] for row in orig_touch]
        else:
            sub_rows = [
                [row[c] for c in blk]
                for row in rref_rows
                if any(row[c] != 0 for c in blk_set)
            ]
        if not sub_rows:
            blk_ord = tuple(sorted(blk, key=lambda c: (c not in locked_set, c not in prefer_set, c)))
            ordered_blocks.append((1, len(blk), blk_ord, (1,) * (len(blk) - 1)))
            continue
        local_locked = {idx for idx, c in enumerate(blk) if c in locked_set}
        local_prefer = {idx for idx, c in enumerate(blk) if c in prefer_set}
        local_ord, local_prof = _order_block_trellis(
            sub_rows,
            modulus,
            local_locked,
            local_prefer,
            local_search=local_search,
        )
        global_ord = tuple(blk[idx] for idx in local_ord)
        peak = max(local_prof, default=1)
        ordered_blocks.append((peak, len(blk), global_ord, local_prof))

    # Place narrower / smaller decoupled blocks first; zero cut rank (rank=1) between blocks!
    ordered_blocks.sort(key=lambda item: (item[0], item[1], item[2][0]))

    full_order: list[int] = []
    full_prof: list[int] = []
    final_blocks: list[tuple[int, ...]] = []
    for idx, (_, _, g_ord, l_prof) in enumerate(ordered_blocks):
        if idx > 0:
            full_prof.append(1)  # Exact zero-cut-rank boundary between decoupled blocks
        full_order.extend(g_ord)
        full_prof.extend(l_prof)
        final_blocks.append(g_ord)

    prof_tuple = tuple(full_prof)
    peak_cr = max(prof_tuple, default=1)
    return AbelianOrderResult(
        order=tuple(full_order),
        cut_ranks=prof_tuple,
        peak_cut_rank=peak_cr,
        log2_work=_log2_sum_ranks(prof_tuple),
        blocks=tuple(final_blocks),
    )
