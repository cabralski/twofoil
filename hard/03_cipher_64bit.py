"""Brickwall 03: 64-Bit PRESENT-Style SPN Block Cipher (2^64 Plaintexts / Keys).

Why this breaks current twofoil:
- Contrasts directly with `examples/03_golay_code_and_spn_crypto.py` (which only
  runs an 8-bit cipher with 256 plaintexts).
- Here we implement the full 64-bit PRESENT SPN round function:
    1. 64-bit round-key XOR
    2. 16 parallel 4-bit PRESENT S-boxes
    3. Standard PRESENT 64-bit bit-permutation layer: P(i) = 16*(i % 4) + (i // 4)
- Within 3–4 rounds, nonlinear S-box diffusion couples all 16 nibbles (64 bits).
  Any exact differential probability (`prob` / `count`) or key/plaintext preimage
  (`solve`) over 64 bits requires frontier width approaching 64 bits (2^64 states).

Run safely with `--explain-only` first, or test `--rounds 1` vs `--rounds 4` / `16`.
"""

from __future__ import annotations

import argparse
import time

import twofoil as tw


PRESENT_SBOX = (0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD, 0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2)

# Deterministic 64-bit round keys (16 rounds + post-whitening key)
ROUND_KEYS_64 = (
    0x243F6A8885A308D3,
    0x13198A2E03707344,
    0xA4093822299F31D0,
    0x082EFA98EC4E6C89,
    0x452821E638D01377,
    0xBE5466CF34E90C6C,
    0xC0AC29B7C97C50DD,
    0x3F84D5B5B5470917,
    0x9216D5D98979FB1B,
    0xD1310BA698DFB5AC,
    0x2FFD72DBD01ADFB7,
    0xB8E1AFED6A267E96,
    0xBA7C9045F12C7F99,
    0x24A19947B3916CF7,
    0x0801F2E2858EFC16,
    0x636920D871574E69,
    0xA458FEA3F4933D7E,
)

# Precompute PRESENT 64-bit permutation table: bit i moves to P(i).
_PRESENT_P = tuple(63 if i == 63 else (16 * (i % 4) + (i // 4)) for i in range(64))


def _concrete_encrypt_64(pt: int, rounds: int) -> int:
    state = pt & ((1 << 64) - 1)
    for r in range(rounds):
        state ^= ROUND_KEYS_64[r % len(ROUND_KEYS_64)]
        s_out = 0
        for nib in range(16):
            s_out |= PRESENT_SBOX[(state >> (4 * nib)) & 0xF] << (4 * nib)
        p_out = 0
        for i in range(64):
            if (s_out >> i) & 1:
                p_out |= 1 << _PRESENT_P[i]
        state = p_out
    return state ^ ROUND_KEYS_64[rounds % len(ROUND_KEYS_64)]


def _present_encrypt_nibbles(nibbles: list[tw.Expr], rounds: int) -> list[tw.Expr]:
    """Symbolic PRESENT-64 over 16 4-bit nibble expressions."""
    st = list(nibbles)
    for r in range(rounds):
        rk = ROUND_KEYS_64[r % len(ROUND_KEYS_64)]
        # AddRoundKey + 16 parallel 4-bit S-boxes
        after_s = [
            tw.bits.sbox(st[nib] ^ ((rk >> (4 * nib)) & 0xF), PRESENT_SBOX, name=f"s_r{r}_n{nib}")
            for nib in range(16)
        ]
        # Bit permutation layer P: each destination nibble gathers 4 bits from 4 source nibbles.
        # Specifically, destination bit d = 4*dst_nib + dst_bit comes from source bit s where P(s) = d.
        # Since P(4*q + rem) = 16*rem + q, destination nibble dst_nib = 4*rem + (q // 4) receives
        # bit `rem` from four consecutive source nibbles q in [4*(dst_nib % 4) .. +3].
        next_st: list[tw.Expr] = []
        for dst_nib in range(16):
            rem = dst_nib // 4          # which bit index (0..3) to extract from each source nibble
            base_q = (dst_nib % 4) * 4  # 4 source nibbles feeding this destination nibble
            b0 = (after_s[base_q + 0] >> rem) & 1
            b1 = (after_s[base_q + 1] >> rem) & 1
            b2 = (after_s[base_q + 2] >> rem) & 1
            b3 = (after_s[base_q + 3] >> rem) & 1
            packed = b0 | (b1 << 1) | (b2 << 2) | (b3 << 3)
            next_st.append(packed)
        st = next_st

    rk_last = ROUND_KEYS_64[rounds % len(ROUND_KEYS_64)]
    return [st[nib] ^ ((rk_last >> (4 * nib)) & 0xF) for nib in range(16)]


def build_model(rounds: int = 16, mode: str = "preimage"):
    """Build a 64-bit PRESENT-SPN cryptanalysis model.

    - `mode="preimage"`: count / solve plaintexts encrypting to a known target ciphertext
      (guaranteed unique solution = 1, since PRESENT-64 is a bijection).
    - `mode="differential"`: exact count of plaintexts exhibiting a fixed 64-bit
      differential (dx -> dy) across `rounds` rounds.
    """
    target_pt = 0x0123456789ABCDEF
    target_ct = _concrete_encrypt_64(target_pt, rounds)

    if mode == "preimage":
        def present64_preimage():
            pt = [tw.choose(range(16), name=f"pt_{i}") for i in range(16)]
            ct = _present_encrypt_nibbles(pt, rounds)
            for i in range(16):
                tw.require(ct[i] == ((target_ct >> (4 * i)) & 0xF))
            return pt

        present64_preimage.__name__ = f"present64_r{rounds}_preimage"
        return present64_preimage

    dx = 0x000000000000000F
    dy = target_ct ^ _concrete_encrypt_64(target_pt ^ dx, rounds)

    def present64_differential():
        pt = [tw.choose(range(16), name=f"pt_{i}") for i in range(16)]
        pt_dx = [pt[i] ^ ((dx >> (4 * i)) & 0xF) for i in range(16)]
        c1 = _present_encrypt_nibbles(pt, rounds)
        c2 = _present_encrypt_nibbles(pt_dx, rounds)
        for i in range(16):
            tw.require((c1[i] ^ c2[i]) == ((dy >> (4 * i)) & 0xF))
        return pt

    present64_differential.__name__ = f"present64_r{rounds}_differential"
    return present64_differential


def main() -> None:
    parser = argparse.ArgumentParser(description="Brickwall 03: 64-bit PRESENT-style SPN Cipher")
    parser.add_argument("--rounds", type=int, default=16, help="Number of SPN rounds (default: 16)")
    parser.add_argument(
        "--mode",
        choices=("preimage", "differential"),
        default="preimage",
        help="Cryptanalysis problem (default: preimage)",
    )
    parser.add_argument(
        "--query",
        choices=("count", "solve"),
        default="count",
        help="Query to execute (default: count)",
    )
    parser.add_argument("--explain-only", action="store_true", help="Print tw.explain() and exit")
    args = parser.parse_args()

    model = build_model(args.rounds, args.mode)
    print(tw.explain(model, query=args.query))
    if args.explain_only:
        return

    t0 = time.perf_counter()
    if args.query == "count":
        ans = tw.count(model)
        dt = time.perf_counter() - t0
        print(f"\nExact count: {ans} ({dt:.3f} s)")
    else:
        sol = tw.solve(model)
        dt = time.perf_counter() - t0
        print(f"\nFound solution: {sol is not None} ({dt:.3f} s)")


if __name__ == "__main__":
    main()
