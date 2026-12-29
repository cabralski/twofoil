"""Tests for Arithmetic Tensor Geometry passes, bounds, NTT/WHT, and abelian coset compiler."""

from __future__ import annotations

import math
from fractions import Fraction

import twofoil as tw


def test_ntt_convolve_and_crt():
    a = [1, 2, 3, 4]
    b = [5, 6, 7]
    # Exact polynomial product: (1 + 2x + 3x^2 + 4x^3)(5 + 6x + 7x^2)
    # = 5 + 16x + 34x^2 + 52x^3 + 45x^4 + 28x^5
    assert tw.ntt_convolve(a, b) == [5, 16, 34, 52, 45, 28]
    assert tw.ntt_convolve_many([a, b, [1, 1]]) == [5, 21, 50, 86, 97, 73, 28]

    big = 10**40 + 123456789
    moduli = [p for p, _ in tw.NTT_PRIMES[:5]]
    residues = [big % p for p in moduli]
    assert tw.crt_reconstruct(residues, moduli) == big


def test_wide_proth_ntt_primes_and_tiered_selection():
    from twofoil.ntt import select_ntt_primes

    # Every pre-cooked wide prime must be provably prime via Proth's theorem,
    # have 2-adic valuation >= 256, and have a verified primitive root.
    seen_moduli: set[int] = set()
    for p, g in tw.WIDE_NTT_PRIMES:
        assert p not in seen_moduli
        seen_moduli.add(p)
        phi = p - 1
        v2 = (phi & -phi).bit_length() - 1
        k_odd = phi >> v2
        assert v2 >= 256
        assert 0 < k_odd < (1 << v2)
        # Proth's theorem witness: g^((p - 1) // 2) == -1 (mod p) proves p is prime.
        assert pow(g, phi >> 1, p) == p - 1
        assert pow(g, phi, p) == 1
        # Verify g is a true primitive root by checking every prime factor of phi.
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
        # Smoke-test convolution over each wide prime.
        assert tw.ntt_convolve([1, 2, 3], [4, 5], mod=p, root=g) == [4, 13, 22, 15]

    # Small counts (<= 115 bits) stay on 30-bit NTT_PRIMES, including boundaries.
    assert select_ntt_primes(0) == [tw.NTT_PRIMES[0]]
    assert select_ntt_primes(1) == [tw.NTT_PRIMES[0]]
    tier_limit = math.prod(p for p, _ in tw.NTT_PRIMES[:4])
    assert select_ntt_primes(tier_limit - 1) == list(tw.NTT_PRIMES[:4])
    assert select_ntt_primes(tier_limit) == [tw.WIDE_NTT_PRIMES[0]]
    small = select_ntt_primes(10**25)
    assert all(pair in tw.NTT_PRIMES[:4] for pair in small)
    assert math.prod(p for p, _ in small) > 10**25

    # Medium-large counts (e.g. 200 bits) collapse to a single 256-bit Proth prime.
    single_wide = select_ntt_primes(1 << 200)
    assert single_wide == [tw.WIDE_NTT_PRIMES[0]]

    # Multi-wide counts (> 263 bits) use WIDE_NTT_PRIMES and reconstruct exactly.
    huge = (1 << 600) + 12345678901234567890123456789
    wide_sel = select_ntt_primes(huge)
    assert len(wide_sel) == 3
    assert wide_sel == list(tw.WIDE_NTT_PRIMES[:3])
    moduli = [p for p, _ in wide_sel]
    assert tw.crt_reconstruct([huge % p for p in moduli], moduli) == huge

    # Beyond the 8 pre-cooked primes (~2,118 bits), dynamic Proth generation extends cleanly.
    massive = (1 << 2400) + 987654321
    dyn_sel = select_ntt_primes(massive)
    assert len(dyn_sel) > len(tw.WIDE_NTT_PRIMES)
    assert math.prod(p for p, _ in dyn_sel) > massive
    for p, g in dyn_sel[len(tw.WIDE_NTT_PRIMES):]:
        phi = p - 1
        assert pow(g, phi >> 1, p) == p - 1
    dyn_moduli = [p for p, _ in dyn_sel]
    assert tw.crt_reconstruct([massive % p for p in dyn_moduli], dyn_moduli) == massive

    # End-to-end exact NTT fastpath distribution on 200 dice (517-bit counts).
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
    conv = tw.xor_convolve_many([a, b])
    expected = [0] * 4
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            expected[i ^ j] += ai * bj
    assert conv == expected


def test_planar_half_perimeter_and_gaussian_cut_integral():
    # ATG Section 1.1: unit equilateral triangle has half-perimeter 3/2
    tri = {0: (0.0, 0.0), 1: (1.0, 0.0), 2: (0.5, math.sqrt(3) / 2)}
    assert abs(tw.half_perimeter(list(tri.values())) - 1.5) < 1e-12

    cost = tw.shared_index_cost([[0, 1, 2]], [2], tri)
    assert abs(cost - 1.5) < 1e-12

    mc = tw.gaussian_cut_integral([[0, 1, 2]], [2], tri, trials=6000, seed=42)
    assert abs(mc - 1.5) < 0.05


def test_theorem_2_1_two_error_rank_lower_bound():
    # Exact zero error, b=0 -> R >= r
    assert abs(tw.rank_lower_bound(100, eps=0.0, frac_bits=0, mod_bits=64) - 100.0) < 1e-12
    # Increasing fractional bits b shrinks the bound by q / (q + b)
    r_b0 = tw.rank_lower_bound(100, eps=0.0, frac_bits=0, mod_bits=64)
    r_b64 = tw.rank_lower_bound(100, eps=0.0, frac_bits=64, mod_bits=64)
    assert abs(r_b64 - 0.5 * r_b0) < 1e-12
    # Small eps=0.1, b=4, q=64 preserves > 90% of rank
    r_small = tw.rank_lower_bound(1000, eps=0.1, frac_bits=4, mod_bits=64)
    assert 900.0 < r_small < 1000.0


def test_appendix_b_matroid_capacity():
    # ATG Appendix B, p. 97 exact example:
    # Two copies of one nonzero column at unit distance with zero scores:
    # Exact value = ln(2) in nats = 1.0 in base-2 bits!
    est_bits = tw.matroid_capacity(
        vectors=[[1.0], [1.0]],
        points=[[0.0], [1.0]],
        trials=5000,
        seed=0,
        base2=True,
    )
    assert abs(est_bits - 1.0) < 0.06


def test_abelian_cut_rank_and_successive_digits():
    # 3-bit parity code C = {(a,b,c) in F_2^3 : a + b + c = 0}
    H_par = [[1, 1, 1]]
    assert tw.abelian_cut_rank(H_par, [0], modulus=2) == 2
    assert tw.abelian_cut_rank(H_par, [0, 1], modulus=2) == 2

    spec = tw.successive_digits(H_par, rhs=[0], modulus=2)
    assert spec.code_size == 4
    assert spec.digit_sizes == (2, 2, 1)
    assert 2 in spec.forced_rules

    # ATG Appendix A.2, p. 94 example: C = {(c mod 2, c) : c in Z/4} inside Z/4 x Z/4?
    # Equiv. over Z/4: 2*x0 - 2*x1 = 0 (mod 4) with x0 in {0,1} -> test composite Z/4 subgroup:
    # H = [[2, 2]] mod 4 -> solutions have x0 + x1 even -> |C| = 8, pi_{0} = 4, pi_{1} = 4 -> cut rank = 2
    assert tw.abelian_cut_rank([[2, 2]], [0], modulus=4) == 2
    spec_z4 = tw.successive_digits([[2, 2]], modulus=4)
    assert spec_z4.code_size == 8
    assert spec_z4.digit_sizes == (4, 2)


def test_compiler_abelian_elimination_and_bypass_wires():
    # Abelian pass eliminates forced parity variables automatically
    def parity_chain():
        x = tw.bits.bits(8)
        tw.require((x[0] ^ x[1] ^ x[2]) == 0)
        tw.require((x[2] ^ x[3] ^ x[4]) == 1)
        tw.require((x[4] ^ x[5] ^ x[6] ^ x[7]) == 0)
        return x

    p = tw.plan(parity_chain, keep_output=False)
    assert len(p.eliminated_abelian_vars) == 3
    assert tw.count(parity_chain) == 2**5

    # Bypass wire detection (ATG Section 17): `secret` coupled to start and end,
    # untouched while 5 inner coins flip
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
