"""Number Theoretic Transform (NTT), Walsh-Hadamard Transform (WHT), and CRT.

Inspired by Arithmetic Tensor Geometry (Appendix A, p. 93): choosing NTT-friendly
primes lets exact modular CRT arithmetic and exact local Fourier diagonalization
of additive / XOR group constraints share the same fast integer backend.
"""

from __future__ import annotations

import math
from typing import Sequence

# Primes p = k * 2^m + 1 with primitive root g and large 2-adic valuation m >= 21.
# Kept 32-bit clean for small counts and potential native u64 backends.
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

# Verified ~256-bit Proth primes p = k * 2^m + 1 (k odd, k < 2^m, m >= 256) with
# primitive roots g. Each is provably prime by Proth's theorem: g^((p-1)//2) == -1 (mod p).
# In pure Python, using fewer ~256-bit primes reduces interpreter loop overhead by ~3-4x
# on large-count (>115-bit) NTT/CRT workloads compared to many 30-bit passes.
# Together these 8 primes cover counts up to ~2^2118 without dynamic prime generation.
WIDE_NTT_PRIMES: tuple[tuple[int, int], ...] = (
    ((51 << 257) + 1, 11),    # 263 bits, v2 = 257
    ((65 << 257) + 1, 6),     # 264 bits, v2 = 257
    ((207 << 256) + 1, 5),    # 264 bits, v2 = 256
    ((291 << 256) + 1, 10),   # 265 bits, v2 = 256
    ((239 << 257) + 1, 3),    # 265 bits, v2 = 257
    ((553 << 256) + 1, 3),    # 266 bits, v2 = 256
    ((565 << 256) + 1, 3),    # 266 bits, v2 = 256
    ((293 << 257) + 1, 3),    # 266 bits, v2 = 257
)

# Switch from 30-bit primes to ~256-bit Proth primes once >4 small primes (~115 bits)
# would be required; 1-4 small primes remain faster for small/medium counts.
_SMALL_NTT_TIER_LIMIT: int = math.prod(p for p, _ in NTT_PRIMES[:4])
_PROTH_SHIFT: int = 256
_EXTRA_WIDE_NTT_PRIMES: list[tuple[int, int]] = []
_NEXT_PROTH_K: int = 587  # WIDE_NTT_PRIMES[-1][0] == (586 << 256) + 1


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
    size = 1 << (out_len - 1).bit_length()
    if (mod - 1) % size:
        raise ValueError(f"NTT length {size} does not divide mod - 1 ({mod - 1})")
    if 1 < mod < (1 << 62) and out_len >= 16:
        from twofoil.native import get_native_module

        native_mod = get_native_module()
        if native_mod is not None and all(
            all(type(x) is int and 0 <= x < (1 << 62) for x in arr) for arr in arrays
        ):
            return native_mod.ntt_convolve_many_u64([list(a) for a in arrays], mod, root % mod)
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
    """Select enough NTT-friendly primes so their product exceeds `max_abs_value`.

    Uses 1-4 30-bit primes from `NTT_PRIMES` for counts up to ~115 bits, then
    switches to ~256-bit Proth primes from `WIDE_NTT_PRIMES` (extending via
    deterministic Proth primality testing beyond ~2,118 bits).
    """
    target = max(2, max_abs_value + 1)
    chosen: list[tuple[int, int]] = []
    prod = 1
    if target <= _SMALL_NTT_TIER_LIMIT:
        for prime, root in NTT_PRIMES[:4]:
            chosen.append((prime, root))
            prod *= prime
            if prod >= target:
                return chosen
        return chosen  # pragma: no cover

    for prime, root in WIDE_NTT_PRIMES:
        chosen.append((prime, root))
        prod *= prime
        if prod >= target:
            return chosen

    for prime, root in _EXTRA_WIDE_NTT_PRIMES:
        chosen.append((prime, root))
        prod *= prime
        if prod >= target:
            return chosen

    global _NEXT_PROTH_K
    while prod < target:
        k = _NEXT_PROTH_K
        _NEXT_PROTH_K += 1
        if k >= (1 << _PROTH_SHIFT):  # pragma: no cover
            raise OverflowError("Exhausted 256-bit Proth prime search space")
        cand = (k << _PROTH_SHIFT) + 1
        if _is_proth_prime(cand):
            root = _find_proth_primitive_root(cand, k)
            pair = (cand, root)
            _EXTRA_WIDE_NTT_PRIMES.append(pair)
            chosen.append(pair)
            prod *= cand
    return chosen


_SMALL_TRIAL_PRIMES: tuple[int, ...] = (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47)
_PROTH_BASES: tuple[int, ...] = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)


def _is_proth_prime(n: int) -> bool:
    """Deterministic primality test for Proth numbers `n = k * 2^m + 1` with `0 < k < 2^m`.

    By Proth's theorem, `n` is prime if (and for half of all bases, only if)
    `a^((n - 1) // 2) == -1 (mod n)` for some base `a`.
    """
    for sp in _SMALL_TRIAL_PRIMES:
        if n % sp == 0:
            return n == sp
    exp = (n - 1) >> 1
    for a in _PROTH_BASES:
        x = pow(a, exp, n)
        if x == n - 1:
            return True
        if x != 1:
            return False
    return False


def _find_proth_primitive_root(p: int, k: int) -> int:
    """Find the smallest primitive root modulo a Proth prime `p = k * 2^m + 1`."""
    phi = p - 1
    factors: list[int] = [2]
    n = k
    while n % 2 == 0:
        n >>= 1
    d = 3
    while d * d <= n:
        if n % d == 0:
            factors.append(d)
            while n % d == 0:
                n //= d
        d += 2
    if n > 1:
        factors.append(n)
    for g in range(2, p):
        if all(pow(g, phi // f, p) != 1 for f in factors):
            return g
    raise RuntimeError(f"No primitive root found for {p}")
