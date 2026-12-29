"""Example 05: Exact Combinatorial DNA Construct Design (4^48 ~= 7.9e28 sequences!).

Designs a 48-bp DNA sequence simultaneously satisfying:
  1. Starts with start codon `ATG` and ends with stop codon (`TAA`, `TAG`, or `TGA`).
  2. Contains NO restriction enzyme sites (`GAATTC` EcoRI, `GGATCC` BamHI, `AAGCTT` HindIII).
  3. Contains NO homopolymer runs of length 4 (`AAAA`, `TTTT`, `CCCC`, `GGGG`).
  4. Has EXACT 50% GC-content (24 G/C bases out of 48).

Uses a single Aho-Corasick multi-motif DFA (`tw.regex.require_forbid_any`) + streaming
GC counter + multi-prime CRT to count all valid constructs EXACTLY (a ~23-digit integer!)
and draw provably uniform independent DNA constructs via forward-backward sampling.
"""

from __future__ import annotations

import math
import time

import twofoil as tw


ALPHABET = ("A", "C", "G", "T")
FORBIDDEN_MOTIFS = (
    "GAATTC",  # EcoRI
    "GGATCC",  # BamHI
    "AAGCTT",  # HindIII
    "AAAA",    # homopolymers
    "TTTT",
    "CCCC",
    "GGGG",
)


def make_dna_program(length: int = 48, target_gc: int = 24):
    def dna_construct():
        seq = [tw.choose(ALPHABET, name=f"nt_{i}") for i in range(length)]
        tw.regex.require_matches(seq, "ATG[ACGT]+(TAA|TAG|TGA)", ALPHABET)
        tw.regex.require_forbid_any(seq, FORBIDDEN_MOTIFS, ALPHABET)
        gc = 0
        for idx, base in enumerate(seq):
            rem = length - 1 - idx
            gc = gc + tw.where((base == "G") | (base == "C"), 1, 0)
            tw.require(gc <= target_gc)
            tw.require(gc + rem >= target_gc)
        tw.require(gc == target_gc)
        return seq
    return dna_construct


def run_dna_design() -> None:
    length = 48
    target_gc = 24
    prog = make_dna_program(length=length, target_gc=target_gc)

    t0 = time.perf_counter()
    total = tw.count(prog, use_crt=True)
    t_cnt = time.perf_counter() - t0

    t1 = time.perf_counter()
    samples = ["".join(s) for s in tw.sample(prog, n=5, seed=2026)]
    t_samp = time.perf_counter() - t1

    print(f"=== 5. Exact Combinatorial DNA Design (length={length}, 4^{length} ~= 10^{length * math.log10(4):.1f}) ===")
    print(f"  Exact valid constructs: {total:,}")
    print(f"  Exact count time (CRT): {t_cnt * 1000:.1f} ms")
    print(f"  5 exact uniform samples ({t_samp * 1000:.1f} ms):")
    for seq in samples:
        gc_pct = 100.0 * sum(c in "GC" for c in seq) / len(seq)
        assert seq.startswith("ATG") and seq.endswith(("TAA", "TAG", "TGA"))
        assert all(m not in seq for m in FORBIDDEN_MOTIFS)
        assert sum(c in "GC" for c in seq) == target_gc
        print(f"    {seq}  (GC={gc_pct:.1f}%)")


if __name__ == "__main__":
    run_dna_design()
