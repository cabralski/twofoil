"""Tests for NTT/WHT transforms, CRT reconstruction, abelian coset elimination, and bypass wires."""

from __future__ import annotations

import math
from fractions import Fraction

import twofoil as tw
from twofoil.abelian import abelian_cut_rank, successive_digits
from twofoil.ntt import (
    NTT_PRIMES,
    WIDE_NTT_PRIMES,
    crt_reconstruct,
    ntt_convolve,
    ntt_convolve_many,
    select_ntt_primes,
    xor_convolve_many,
)


def test_ntt_convolve_and_crt():
    a = [1, 2, 3, 4]
    b = [5, 6, 7]
    assert ntt_convolve(a, b) == [5, 16, 34, 52, 45, 28]
    assert ntt_convolve_many([a, b, [1, 1]]) == [5, 21, 50, 86, 97, 73, 28]

    big = 10**40 + 123456789
    moduli = [p for p, _ in NTT_PRIMES[:5]]
    residues = [big % p for p in moduli]
    assert crt_reconstruct(residues, moduli) == big


def test_wide_proth_ntt_primes_and_tiered_selection():
    seen_moduli: set[int] = set()
    for p, g in WIDE_NTT_PRIMES:
        assert p not in seen_moduli
        seen_moduli.add(p)
        phi = p - 1
        v2 = (phi & -phi).bit_length() - 1
        k_odd = phi >> v2
        assert v2 >= 256
        assert 0 < k_odd < (1 << v2)
        assert pow(g, phi >> 1, p) == p - 1
        assert pow(g, phi, p) == 1
        factors = [2]
        n = k_odd
        d = 3
        while d * d <= n:
            if n % d == 0:
                factors.append(d)
                while n % d == 0:
                    n //= d
            d += 2
        if n > 1:
            factors.append(n)
        assert all(pow(g, phi // f, p) != 1 for f in factors)
        assert ntt_convolve([1, 2, 3], [4, 5], mod=p, root=g) == [4, 13, 22, 15]

    assert select_ntt_primes(0) == [NTT_PRIMES[0]]
    assert select_ntt_primes(1) == [NTT_PRIMES[0]]
    tier_limit = math.prod(p for p, _ in NTT_PRIMES[:4])
    assert select_ntt_primes(tier_limit - 1) == list(NTT_PRIMES[:4])
    assert select_ntt_primes(tier_limit) == [WIDE_NTT_PRIMES[0]]
    small = select_ntt_primes(10**25)
    assert all(pair in NTT_PRIMES[:4] for pair in small)
    assert math.prod(p for p, _ in small) > 10**25

    single_wide = select_ntt_primes(1 << 200)
    assert single_wide == [WIDE_NTT_PRIMES[0]]

    huge = (1 << 600) + 12345678901234567890123456789
    wide_sel = select_ntt_primes(huge)
    assert len(wide_sel) == 3
    assert wide_sel == list(WIDE_NTT_PRIMES[:3])
    moduli = [p for p, _ in wide_sel]
    assert crt_reconstruct([huge % p for p in moduli], moduli) == huge

    massive = (1 << 2400) + 987654321
    dyn_sel = select_ntt_primes(massive)
    assert len(dyn_sel) > len(WIDE_NTT_PRIMES)
    assert math.prod(p for p, _ in dyn_sel) > massive
    for p, g in dyn_sel[len(WIDE_NTT_PRIMES):]:
        phi = p - 1
        assert pow(g, phi >> 1, p) == p - 1
    dyn_moduli = [p for p, _ in dyn_sel]
    assert crt_reconstruct([massive % p for p in dyn_moduli], dyn_moduli) == massive

    def two_hundred_d6():
        total = 0
        for _ in range(200):
            total = total + tw.choose(range(1, 7))
        return total

    d = tw.dist(two_hundred_d6, exact=True)
    assert d[200] == Fraction(1, 6**200)
    assert d[1200] == Fraction(1, 6**200)
    assert d[201] == Fraction(200, 6**200)
    assert sum(d.values()) == Fraction(1)


def test_wht_xor_convolution():
    a = [1, 2, 3, 4]
    b = [5, 6, 7, 8]
    conv = xor_convolve_many([a, b])
    expected = [0] * 4
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            expected[i ^ j] += ai * bj
    assert conv == expected


def test_abelian_cut_rank_and_successive_digits():
    H_par = [[1, 1, 1]]
    assert abelian_cut_rank(H_par, [0], modulus=2) == 2
    assert abelian_cut_rank(H_par, [0, 1], modulus=2) == 2

    spec = successive_digits(H_par, rhs=[0], modulus=2)
    assert spec.code_size == 4
    assert spec.digit_sizes == (2, 2, 1)
    assert 2 in spec.forced_rules

    assert abelian_cut_rank([[2, 2]], [0], modulus=4) == 2
    spec_z4 = successive_digits([[2, 2]], modulus=4)
    assert spec_z4.code_size == 8
    assert spec_z4.digit_sizes == (4, 2)


def test_compiler_abelian_elimination_and_bypass_wires():
    def parity_chain():
        x = tw.bits.bits(8)
        tw.require((x[0] ^ x[1] ^ x[2]) == 0)
        tw.require((x[2] ^ x[3] ^ x[4]) == 1)
        tw.require((x[4] ^ x[5] ^ x[6] ^ x[7]) == 0)
        return x

    p = tw.plan(parity_chain, keep_output=False)
    assert len(p.eliminated_abelian_vars) == 3
    assert tw.count(parity_chain) == 2**5

    def with_bypass():
        secret = tw.choose(range(4), name="secret")
        head = tw.choose((0, 1), name="head")
        tw.require(secret + head >= 0)
        acc = head
        for _ in range(5):
            acc = acc + tw.choose((0, 1))
        return (secret, acc)

    pb = tw.plan(with_bypass, keep_output=True)
    assert any(bw.name == "secret" and bw.skipped_branches >= 4 for bw in pb.bypass_wires)
