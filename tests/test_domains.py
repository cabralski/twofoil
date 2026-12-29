"""End-to-end tests for domain submodules: grid, bits, regex, graph."""

from __future__ import annotations

from fractions import Fraction

import twofoil as foil


def test_grid_nonogram_and_minesweeper():
    def nonogram():
        g = foil.grid.make_grid(3, 3, (0, 1))
        # Unique cross pattern:
        # 0 1 0
        # 1 1 1
        # 0 1 0
        for r, clue in enumerate([[1], [3], [1]]):
            foil.grid.require_runs(foil.grid.row(g, r), clue)
        for c, clue in enumerate([[1], [3], [1]]):
            foil.grid.require_runs(foil.grid.col(g, c), clue)
        return g

    assert foil.count(nonogram) == 1
    assert foil.sample(nonogram, n=1, seed=0)[0] == [[0, 1, 0], [1, 1, 1], [0, 1, 0]]

    # Exact Minesweeper tile probability on a 2x2 board where (0,0) shows '1' (1 mine in remaining 3 cells)
    def minesweeper_2x2():
        g = foil.grid.make_grid(2, 2, (0, 1))
        foil.require(g[0][0] == 0)
        foil.require(g[0][1] + g[1][0] + g[1][1] == 1)
        return g[1][1]

    d = foil.dist(minesweeper_2x2, exact=True)
    assert d[1] == Fraction(1, 3)
    assert d[0] == Fraction(2, 3)


def test_bits_sbox_differential_and_hamming():
    # 4-bit PRESENT-like S-box differential count
    sbox_lut = [0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD, 0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2]

    def diff_count():
        x = foil.choose(range(16))
        y1 = foil.bits.sbox(x, sbox_lut)
        y2 = foil.bits.sbox(x ^ 0xF, sbox_lut)
        foil.require((y1 ^ y2) == 0xD)

    expected = sum(1 for x in range(16) if (sbox_lut[x] ^ sbox_lut[x ^ 0xF]) == 0xD)
    assert foil.count(diff_count) == expected

    # Hamming(7, 4) linear code has exactly 2^4 = 16 codewords
    H = [
        [1, 0, 1, 0, 1, 0, 1],
        [0, 1, 1, 0, 0, 1, 1],
        [0, 0, 0, 1, 1, 1, 1],
    ]

    def hamming():
        x = foil.bits.bits(7)
        foil.bits.require_parity_checks(x, H)
        return x

    assert foil.count(hamming) == 16
    drawn = foil.sample(hamming, n=10, seed=0)
    for cw in drawn:
        for row in H:
            assert sum(a * b for a, b in zip(row, cw)) % 2 == 0


def test_regex_and_forbid_dna():
    # Binary strings of length 6 with no "11" (Fibonacci F_8 = 21)
    def no_adjacent_ones():
        s = [foil.choose(("0", "1")) for _ in range(6)]
        foil.regex.require_forbid(s, "11")
        return s

    assert foil.count(no_adjacent_ones) == 21
    for sample_str in foil.sample(no_adjacent_ones, n=15, seed=5):
        assert "11" not in "".join(sample_str)

    # Strings over {a, b} of length 5 matching "a(a|b)*b" -> 2^3 = 8
    def start_a_end_b():
        s = [foil.choose(("a", "b")) for _ in range(5)]
        foil.regex.require_matches(s, "a(a|b)*b", ("a", "b"))
        return s

    assert foil.count(start_a_end_b) == 8


def test_graph_wheatstone_bridge_exact_reliability():
    edges = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)]
    p = Fraction(2, 3)

    def bridge():
        active = foil.graph.edge_choices(edges, probs=p)
        foil.graph.require_connected(edges, active, src=0, dst=3)

    # Exact s-t reliability polynomial of Wheatstone bridge:
    # R(p) = 2p^2 + 2p^3 - 5p^4 + 2p^5
    expected_rel = 2 * p**2 + 2 * p**3 - 5 * p**4 + 2 * p**5
    assert foil.prob(bridge, exact=True) == expected_rel
