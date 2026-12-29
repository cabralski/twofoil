"""Example 03: Extended Golay Code [24, 12, 8] Weight Enumerator & 3-Round SPN Cryptanalysis.

Demonstrates ATG Appendix A directly in action:
1. Binary Extended Golay Code [24, 12, 8] (2^24 = 16.7M ambient space):
   - Lemma A.4 Abelian Coset Pass automatically eliminates all 12 parity bits into
     deterministic affine expressions before contraction!
   - `tw.gf(...)` computes the EXACT celebrated weight enumerator polynomial:
         W(z) = 1 + 759*z^8 + 2576*z^12 + 759*z^16 + z^24
   - `tw.abelian_cut_rank(...)` computes the exact Forney-Trott trellis state-space
     profile across every cut of the 24-bit block (Theorem A.1).
2. Exact 3-round 8-bit SPN block cipher differential trail probability + fast mod-2 parity.
"""

from __future__ import annotations

import time

import twofoil as tw


# Standard generator/parity submatrix B (12x12) for the Extended Binary Golay Code [24, 12, 8]
# Parity check matrix H = [B | I_12] (equivalently [I_12 | B] since the code is self-dual!).
_GOLAY_B = [
    [1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1],
    [1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1],
    [0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1],
    [1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 1],
    [1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1],
    [1, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1],
    [0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1],
    [0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1],
    [0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1],
    [1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1],
    [0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
]
GOLAY_H = [row + [1 if i == j else 0 for j in range(12)] for i, row in enumerate(_GOLAY_B)]


def run_golay_24_12_8() -> None:
    def golay_weight_enum():
        x = tw.bits.bits(24)
        tw.bits.require_parity_checks(x, GOLAY_H)
        z = tw.symbol("z")
        for xi in x:
            with tw.when(xi == 1):
                tw.weight(z)
        return x

    t0 = time.perf_counter()
    p = tw.plan(golay_weight_enum, keep_output=False)
    w_poly = tw.gf(golay_weight_enum)
    elapsed = time.perf_counter() - t0

    # Exact Forney-Trott trellis state-space profile across cuts 1..23 (Theorem A.1)
    from twofoil.abelian import abelian_cut_rank

    cut_profile = [abelian_cut_rank(GOLAY_H, range(k), modulus=2) for k in range(1, 24)]

    print("=== 3A. Extended Binary Golay Code [24, 12, 8] (2^24 ambient space) ===")
    print(f"  Abelian eliminated vars (Lemma A.4): {len(p.eliminated_abelian_vars)} / 24")
    print(f"  Exact Weight Enumerator W(z):        {w_poly}")
    print(f"  Total codewords W(1):                {w_poly.eval({'z': 1})}")
    print(f"  Computed in:                         {elapsed * 1000:.1f} ms")
    print(f"  Forney-Trott cut-rank profile:       max={max(cut_profile)} (mid-cut={cut_profile[11]})")
    # Verify exact known Golay weight distribution
    assert w_poly.coeff() == 1
    assert w_poly.coeff(z=8) == 759
    assert w_poly.coeff(z=12) == 2576
    assert w_poly.coeff(z=16) == 759
    assert w_poly.coeff(z=24) == 1


def run_spn_differential_cryptanalysis() -> None:
    """Exact 3-round 8-bit SPN differential probability across two 4-bit PRESENT S-boxes."""
    SBOX = (0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD, 0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2)
    ROUND_KEYS = (0x3A, 0x9F, 0x5C)

    def permute_8(v):
        # Mix bits across the two 4-bit nibbles (bit permutation [0,4,1,5,2,6,3,7])
        def _p(x: int) -> int:
            out = 0
            order = (0, 4, 1, 5, 2, 6, 3, 7)
            for dst_i, src_i in enumerate(order):
                if (x >> src_i) & 1:
                    out |= 1 << dst_i
            return out
        return tw.table(_p, v)

    def encrypt_3r(pt):
        st = pt
        for rk in ROUND_KEYS:
            st = st ^ rk
            hi = tw.bits.sbox((st >> 4) & 0xF, SBOX)
            lo = tw.bits.sbox(st & 0xF, SBOX)
            st = permute_8((hi << 4) | lo)
        return st

    # Search for high-probability output differences for fixed input diff dx = 0x0F
    dx = 0x0F

    def output_diff_dist():
        pt = tw.choose(range(256), name="plaintext")
        c1 = encrypt_3r(pt)
        c2 = encrypt_3r(pt ^ dx)
        return c1 ^ c2

    t0 = time.perf_counter()
    d = tw.dist(output_diff_dist, exact=True)
    elapsed = time.perf_counter() - t0
    top5 = sorted(d.items(), key=lambda kv: kv[1], reverse=True)[:5]

    print("\n=== 3B. Exact 3-Round 8-bit SPN Differential Spectrum (dx = 0x0F) ===")
    print(f"  Computed exact 256-entry spectrum in {elapsed * 1000:.1f} ms")
    print("  Top 5 differential characteristics (dx=0x0F -> dy):")
    for dy, prob in top5:
        print(f"    dy = 0x{dy:02X}: prob = {prob} ({float(prob):.4f})")


if __name__ == "__main__":
    run_golay_24_12_8()
    run_spn_differential_cryptanalysis()
