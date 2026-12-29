"""Number Theoretic Transform (NTT), Walsh-Hadamard Transform (WHT), and CRT.

Inspired by Arithmetic Tensor Geometry (Appendix A, p. 93): choosing NTT-friendly
primes lets exact modular CRT arithmetic and exact local Fourier diagonalization
of additive / XOR group constraints share the same fast integer backend.
"""

from __future__ import annotations

from typing import Sequence

# Primes p = k * 2^m + 1 with primitive root g and large 2-adic valuation m >= 21.
# Each product of 3-4 primes exceeds 2^110, easily handling astronomical path counts.
NTT_PRIMES: tuple[tuple[int, int], ...] = (
    (998_244_353, 3),      # 119 * 2^23 + 1
    (469_762_049, 3),      # 7 * 2^26 + 1
    (167_772_161, 3),      # 5 * 2^25 + 1
    (754_974_721, 11),     # 45 * 2^24 + 1
    (1_004_535_809, 3),    # 479 * 2^21 + 1
    (2_013_265_921, 31),   # 15 * 2^27 + 1
    (2_281_701_377, 3),    # 17 * 2^27 + 1
    (3_221_225_473, 5),    # 3 * 2^30 + 1
)


def _bit_reverse_permute(a: list[int]) -> None:
    n = len(a)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]


def ntt(values: Sequence[int], mod: int = 998_244_353, root: int = 3, *, inverse: bool = False) -> list[int]:
    """Iterative radix-2 Number Theoretic Transform over F_mod.

    `len(values)` must be a power of two dividing `mod - 1`.
    """
    a = [v % mod for v in values]
    n = len(a)
    if n == 0:
        return []
    if n & (n - 1) != 0:
        raise ValueError(f"NTT length must be a power of two, got {n}")
    if (mod - 1) % n != 0:
        raise ValueError(f"NTT length {n} does not divide mod - 1 ({mod - 1})")

    _bit_reverse_permute(a)

    length = 2
    while length <= n:
        wlen = pow(root, (mod - 1) // length, mod)
        if inverse:
            wlen = pow(wlen, mod - 2, mod)
        half = length >> 1
        for i in range(0, n, length):
            w = 1
            for j in range(half):
                u = a[i + j]
                v = (a[i + j + half] * w) % mod
                a[i + j] = (u + v) % mod
                a[i + j + half] = (u - v) % mod
                w = (w * wlen) % mod
        length <<= 1

    if inverse:
        inv_n = pow(n, mod - 2, mod)
        for i in range(n):
            a[i] = (a[i] * inv_n) % mod
    return a


def ntt_convolve(a: Sequence[int], b: Sequence[int], mod: int = 998_244_353, root: int = 3) -> list[int]:
    """Exact polynomial / additive convolution of `a` and `b` modulo an NTT prime."""
    if not a or not b:
        return []
    out_len = len(a) + len(b) - 1
    size = 1
    while size < out_len:
        size <<= 1
    fa = [x % mod for x in a] + [0] * (size - len(a))
    fb = [x % mod for x in b] + [0] * (size - len(b))
    fa = ntt(fa, mod=mod, root=root, inverse=False)
    fb = ntt(fb, mod=mod, root=root, inverse=False)
    fc = [(x * y) % mod for x, y in zip(fa, fb)]
    c = ntt(fc, mod=mod, root=root, inverse=True)
    return c[:out_len]


def ntt_convolve_many(
    arrays: Sequence[Sequence[int]],
    mod: int = 998_244_353,
    root: int = 3,
) -> list[int]:
    """Simultaneously convolve many nonnegative-index sequences via one shared NTT size.

    In ATG terms, this applies a local Fourier change of basis to turn a multi-way
    additive constraint into a pure diagonal index (pointwise multiplication), and
    evaluates repeated tensor powers via modular exponentiation in the NTT basis.
    """
    if not arrays:
        return [1]
    if any(len(arr) == 0 for arr in arrays):
        return []
    out_len = sum(len(arr) - 1 for arr in arrays) + 1
    size = 1
    while size < out_len:
        size <<= 1
    # Deduplicate identical distributions so tensor powers T^{\otimes k} take 1 NTT + pow(..., k, mod)
    counts: dict[tuple[int, ...], int] = {}
    for arr in arrays:
        key = tuple(x % mod for x in arr)
        counts[key] = counts.get(key, 0) + 1

    acc = [1] * size
    for key, mult in counts.items():
        padded = list(key) + [0] * (size - len(key))
        spec = ntt(padded, mod=mod, root=root, inverse=False)
        if mult == 1:
            acc = [(x * y) % mod for x, y in zip(acc, spec)]
        else:
            acc = [(x * pow(y, mult, mod)) % mod for x, y in zip(acc, spec)]
    res = ntt(acc, mod=mod, root=root, inverse=True)
    return res[:out_len]


def wht(values: Sequence[int], mod: int | None = None, *, inverse: bool = False) -> list[int]:
    """Fast Walsh-Hadamard Transform (exact integer or modulo `mod`).

    Diagonalizes multi-way XOR constraints into pointwise products.
    """
    a = list(values) if mod is None else [v % mod for v in values]
    n = len(a)
    if n == 0:
        return []
    if n & (n - 1) != 0:
        raise ValueError(f"WHT length must be a power of two, got {n}")

    h = 1
    while h < n:
        step = h << 1
        if mod is None:
            for i in range(0, n, step):
                for j in range(i, i + h):
                    u = a[j]
                    v = a[j + h]
                    a[j] = u + v
                    a[j + h] = u - v
        else:
            for i in range(0, n, step):
                for j in range(i, i + h):
                    u = a[j]
                    v = a[j + h]
                    a[j] = (u + v) % mod
                    a[j + h] = (u - v) % mod
        h = step

    if inverse:
        if mod is None:
            a = [x // n for x in a]
        else:
            inv_n = pow(n, mod - 2, mod)
            a = [(x * inv_n) % mod for x in a]
    return a


def xor_convolve_many(arrays: Sequence[Sequence[int]], mod: int | None = None) -> list[int]:
    """Exact multi-way XOR convolution via Walsh-Hadamard diagonalization."""
    if not arrays:
        return [1]
    max_len = max(len(a) for a in arrays)
    size = 1
    while size < max_len:
        size <<= 1
    counts: dict[tuple[int, ...], int] = {}
    for arr in arrays:
        key = tuple(arr) if mod is None else tuple(x % mod for x in arr)
        counts[key] = counts.get(key, 0) + 1

    acc = [1] * size
    for key, mult in counts.items():
        padded = list(key) + [0] * (size - len(key))
        spec = wht(padded, mod=mod, inverse=False)
        if mod is None:
            if mult == 1:
                acc = [x * y for x, y in zip(acc, spec)]
            else:
                acc = [x * (y**mult) for x, y in zip(acc, spec)]
        else:
            if mult == 1:
                acc = [(x * y) % mod for x, y in zip(acc, spec)]
            else:
                acc = [(x * pow(y, mult, mod)) % mod for x, y in zip(acc, spec)]
    return wht(acc, mod=mod, inverse=True)


def crt_reconstruct(residues: Sequence[int], moduli: Sequence[int], *, signed: bool = False) -> int:
    """Reconstruct an exact integer from residues modulo pairwise-coprime moduli.

    Uses Garner-style incremental CRT. If `signed=True`, maps residues into
    `(-M // 2, M // 2]`.
    """
    if len(residues) != len(moduli) or not residues:
        raise ValueError("residues and moduli must be non-empty and have the same length")
    x = residues[0] % moduli[0]
    m = moduli[0]
    for r, p in zip(residues[1:], moduli[1:]):
        r_mod = r % p
        inv = pow(m, -1, p)
        k = ((r_mod - x) * inv) % p
        x += m * k
        m *= p
    if signed and x > m // 2:
        x -= m
    return x


def select_ntt_primes(max_abs_value: int) -> list[tuple[int, int]]:
    """Select enough NTT-friendly primes so their product exceeds `max_abs_value`."""
    chosen: list[tuple[int, int]] = []
    prod = 1
    target = max(2, max_abs_value + 1)
    for prime, root in NTT_PRIMES:
        chosen.append((prime, root))
        prod *= prime
        if prod >= target:
            return chosen
    # Dynamically generate extra NTT-friendly primes if someone has >250-bit counts.
    k = 1
    shift = 24
    while prod < target:
        cand = (k << shift) + 1
        k += 1
        if cand <= chosen[-1][0]:
            continue
        if _is_probable_prime(cand):
            root = _find_primitive_root(cand)
            chosen.append((cand, root))
            prod *= cand
    return chosen


def _is_probable_prime(n: int) -> bool:
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def _find_primitive_root(p: int) -> int:
    phi = p - 1
    factors: list[int] = []
    n = phi
    d = 2
    while d * d <= n:
        if n % d == 0:
            factors.append(d)
            while n % d == 0:
                n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        factors.append(n)
    for g in range(2, p):
        if all(pow(g, phi // f, p) != 1 for f in factors):
            return g
    raise RuntimeError(f"No primitive root found for {p}")
