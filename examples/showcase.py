"""End-to-end showcase of twofoil across all 7 domains."""

from fractions import Fraction

import twofoil as foil


def demo_dice_and_moments() -> None:
    def hundred_d6():
        total = 0
        for _ in range(100):
            total = total + foil.choose(range(1, 7))
        return total

    d = foil.dist(hundred_d6)
    m = foil.moments(hundred_d6, order=4)
    print(f"[1. Dice] 100d6: {len(d)} outcomes, P(sum=350)={d[350]:.5f}, "
          f"mean={float(m.mean):.1f}, var={float(m.variance):.3f}, excess_kurt={m.kurtosis:.5f}")


def demo_nonogram_and_minesweeper() -> None:
    def mini_nonogram():
        g = foil.grid.make_grid(4, 4, (0, 1))
        row_clues = [[2], [1, 1], [4], [2]]
        col_clues = [[2], [1, 2], [1, 2], [2]]
        for r, clue in enumerate(row_clues):
            foil.grid.require_runs(foil.grid.row(g, r), clue)
        for c, clue in enumerate(col_clues):
            foil.grid.require_runs(foil.grid.col(g, c), clue)
        return g

    n_sols = foil.count(mini_nonogram)
    board = foil.sample(mini_nonogram, n=1, seed=7)[0]
    print(f"[2. Grid] 4x4 Nonogram solutions={n_sols}, sample row0={board[0]}")


def demo_hamming_and_xor() -> None:
    H = [
        [1, 0, 1, 0, 1, 0, 1],
        [0, 1, 1, 0, 0, 1, 1],
        [0, 0, 0, 1, 1, 1, 1],
    ]

    def hamming_code():
        x = foil.bits.bits(7)
        foil.bits.require_parity_checks(x, H)
        return x

    p = foil.plan(hamming_code, keep_output=False)
    print(f"[3. XOR/Code] Hamming(7,4) codewords={foil.count(hamming_code)}, "
          f"eliminated_vars={len(p.eliminated_abelian_vars)}, "
          f"cut_rank({{0,1,2}})={foil.abelian_cut_rank(H, [0, 1, 2], modulus=2)}")


def demo_dyck_gf() -> None:
    def dyck_10():
        u = foil.symbol("u")
        h = 0
        for _ in range(10):
            step = foil.choose((-1, 1))
            h = h + step
            foil.require(h >= 0)
            with foil.when(step == 1):
                foil.weight(u)
        foil.require(h == 0)

    poly = foil.gf(dyck_10)
    print(f"[4. GF] Dyck paths of length 10: {poly} (Catalan C_5 = 42)")


def demo_constrained_dna() -> None:
    def dna_motif():
        seq = [foil.choose(("A", "C", "G", "T"), name=f"nt_{i}") for i in range(12)]
        foil.regex.require_matches(seq, "ATG[ACGT]+TAA", ("A", "C", "G", "T"))
        foil.regex.require_forbid(seq, "GAATTC")
        gc = foil.grid.sum_expr([foil.where((c == "G") | (c == "C"), 1, 0) for c in seq])
        foil.require(gc == 6)
        return seq

    total = foil.count(dna_motif)
    drawn = "".join(foil.sample(dna_motif, n=1, seed=1)[0])
    print(f"[5. DNA/Regex] Valid 12-mers={total}, exact uniform sample={drawn}")


def demo_network_reliability() -> None:
    # Classic 5-edge Wheatstone bridge between s=0 and t=3
    edges = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)]

    def bridge():
        active = foil.graph.edge_choices(edges, probs=Fraction(2, 3))
        foil.graph.require_connected(edges, active, src=0, dst=3)

    rel = foil.prob(bridge, exact=True)
    print(f"[6. Graph] Wheatstone bridge s-t reliability (p=2/3) = {rel} ({float(rel):.5f})")


def demo_privacy_and_expectimax() -> None:
    def wrapped_noise():
        s = foil.choose(range(16), name="secret")
        n = foil.choose((-1, 0, 1), weights=(1, 2, 1), name="noise")
        return (s, (s + n) & 0xF)

    rep = foil.leakage(wrapped_noise)
    print(f"[7. Leakage] 4-bit wrapped noise: Shannon={rep.shannon_leakage:.3f} bits, "
          f"min-entropy={rep.min_entropy_leakage:.3f} bits, Bayes guess={rep.bayes_vulnerability:.3f}")

    def reroll_die():
        first = foil.choose(range(1, 7), name="first_roll")
        reroll = foil.decide((0, 1), mode="max", name="reroll")
        second = foil.choose(range(1, 7), name="second_roll")
        return foil.where(reroll == 1, second, first)

    opt = foil.best(reroll_die)
    print(f"[8. Expectimax] Optimal 1-reroll d6 EV = {opt.value} ({float(opt.value):.4f})")


if __name__ == "__main__":
    demo_dice_and_moments()
    demo_nonogram_and_minesweeper()
    demo_hamming_and_xor()
    demo_dyck_gf()
    demo_constrained_dna()
    demo_network_reliability()
    demo_privacy_and_expectimax()
