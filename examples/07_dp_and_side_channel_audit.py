"""Example 07: Exact Differential Privacy Auditing, Side-Channel Leakage & ATG Theorem 2.1 Budgets.

Demonstrates:
1. Catching a real `uint8` wrap-around Differential Privacy bug:
   Compares a clamped discrete Laplace mechanism vs. a naive `& 0xFF` wrapped mechanism
   and computes the EXACT worst-case privacy loss epsilon across neighboring secrets.
2. Exact Hamming-weight power side-channel leakage of an 8-bit secret masked by a
   biased hardware RNG (exact Shannon leakage, min-entropy leakage, and Bayes guess rate).
3. ATG Theorem 2.1 (`tw.rank_lower_bound`) precision-budget table showing how fixed-point
   bits `b`, modular wrap-around bits `q`, and Frobenius error `eps` constrain tensor rank.
"""

from __future__ import annotations

import math
import time
from fractions import Fraction

import twofoil as tw


def _discrete_laplace_weights(radius: int, scale: float) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Exact integer-scaled discrete Laplace weights proportional to exp(-|k| / scale)."""
    dom = tuple(range(-radius, radius + 1))
    # Multiply by 10_000 and round to exact integers for exact rational arithmetic
    wts = tuple(max(1, round(10_000 * math.exp(-abs(k) / scale))) for k in dom)
    return dom, wts


def run_dp_wraparound_audit() -> None:
    # Secret lives in a 3-bit bucket [0, 7]; discrete Laplace noise covers [-7, +7] (scale=2.0).
    # Clamping to [0, 7] gives full support on [0, 7] and exact (eps=0.5, 0)-DP.
    # Naive uint8 wrap-around (`& 0xFF`) spills negative values to 249..255, creating a
    # zero-probability support mismatch between x=0 and x'=1 (eps = inf!).
    noise_dom, noise_wts = _discrete_laplace_weights(radius=7, scale=2.0)

    def mechanism_dist(secret_val: int, *, wrap: bool) -> dict[int, Fraction]:
        def prog():
            n = tw.choose(noise_dom, weights=noise_wts)
            raw = secret_val + n
            if wrap:
                return raw & 0xFF
            return tw.where(raw < 0, 0, tw.where(raw > 7, 7, raw))
        return tw.dist(prog, exact=True)

    t0 = time.perf_counter()
    # Neighboring secrets x=0 and x'=1 (distance 1!)
    d_clamp_0 = mechanism_dist(0, wrap=False)
    d_clamp_1 = mechanism_dist(1, wrap=False)
    d_wrap_0 = mechanism_dist(0, wrap=True)
    d_wrap_1 = mechanism_dist(1, wrap=True)

    def max_privacy_loss(p: dict[int, Fraction], q: dict[int, Fraction]) -> tuple[float, int]:
        worst = 0.0
        worst_out = -1
        for o in set(p) | set(q):
            po = p.get(o, Fraction(0))
            qo = q.get(o, Fraction(0))
            if po == 0 or qo == 0:
                return float("inf"), o
            ratio = max(float(po / qo), float(qo / po))
            loss = math.log(ratio)
            if loss > worst:
                worst = loss
                worst_out = o
        return worst, worst_out

    eps_clamp, o_clamp = max_privacy_loss(d_clamp_0, d_clamp_1)
    eps_wrap, o_wrap = max_privacy_loss(d_wrap_0, d_wrap_1)
    elapsed = time.perf_counter() - t0

    print("=== 7A. Exact Discrete Differential Privacy Audit (x=0 vs x'=1, scale=2.0) ===")
    print(f"  Clamped [0, 7]:  exact eps = {eps_clamp:.4f} (worst output={o_clamp} -> finite DP, catches truncation bump over 0.5!)")
    print(f"  Wrapped & 0xFF:  exact eps = {eps_wrap} (worst output={o_wrap} -> SUPPORT MISMATCH! DP broken!)")
    print(f"  Audited exactly in {elapsed * 1000:.1f} ms")


def run_side_channel_masking_audit() -> None:
    """8-bit secret masked by XOR with an imperfectly biased RNG; attacker sees popcount(s ^ m)."""
    def make_masked_leak(bias_prob: Fraction):
        def prog():
            # Secret byte (uniform 0..255)
            s_bits = [tw.choose((0, 1)) for _ in range(8)]
            # Biased mask bits: P(mask_bit == 1) = bias_prob
            m_bits = [tw.flip(bias_prob) for _ in range(8)]
            masked_hw = tw.grid.sum_expr([sb ^ mb for sb, mb in zip(s_bits, m_bits)])
            secret_int = tw.bits.to_int(s_bits)
            return (secret_int, masked_hw)
        return prog

    print("\n=== 7B. Exact Side-Channel Audit: Hamming-Weight Leakage of Biased Boolean Masking ===")
    for p_one in (Fraction(1, 2), Fraction(3, 5), Fraction(3, 4), Fraction(9, 10)):
        t0 = time.perf_counter()
        rep = tw.leakage(make_masked_leak(p_one))
        dt = (time.perf_counter() - t0) * 1000
        print(
            f"  Mask bias P(1)={str(p_one):>4s}: "
            f"Shannon={rep.shannon_leakage:.4f} bits, "
            f"Min-entropy={rep.min_entropy_leakage:.4f} bits, "
            f"Bayes guess={rep.bayes_vulnerability*100:.2f}% ({dt:.1f} ms)"
        )


def run_atg_precision_budget() -> None:
    """ATG Section 2, Theorem 2.1: guaranteed rank lower bound under two simultaneous errors."""
    print("\n=== 7C. ATG Theorem 2.1: Two-Error Tensor Rank Lower Bound (cut rank r = 1024) ===")
    print(f"  {'eps':>6s} | {'frac b':>6s} | {'mod q':>6s} | {'guaranteed R >= ':>16s} | {'% of r preserved':>16s}")
    print("  " + "-" * 62)
    for eps, b, q in [
        (0.00, 0, 64),
        (0.05, 8, 64),
        (0.10, 16, 64),
        (0.10, 16, 128),
        (0.25, 8, 64),
    ]:
        lb = tw.rank_lower_bound(1024, eps=eps, frac_bits=b, mod_bits=q)
        print(f"  {eps:6.2f} | {b:6d} | {q:6d} | {lb:16.2f} | {100.0 * lb / 1024:15.1f}%")


if __name__ == "__main__":
    run_dp_wraparound_audit()
    run_side_channel_masking_audit()
    run_atg_precision_budget()
