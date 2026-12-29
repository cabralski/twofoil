"""Example 02: Hard 2D Puzzles — 10x6 Nonogram (2^60 ~= 10^18 boards) & Exact Minesweeper Oracle.

Demonstrates:
1. Solving and counting a 10x6 Nonogram (1,152,921,504,606,846,976 raw binary grids!)
   EXACTLY in milliseconds, verifying uniqueness, and drawing exact uniform samples.
2. Exact Minesweeper Endgame Solver on an ambiguous 4x5 board with overlapping clues
   and a global mine-count constraint — computing exact rational mine probabilities
   for every unknown cell to pick the mathematically safest click.
"""

from __future__ import annotations

import time
from fractions import Fraction

import twofoil as tw


def run_hard_nonogram() -> None:
    # A 10x6 pixel-art rocket (60 binary cells -> 2^60 ~= 1.15e18 raw grids!)
    # Target art:
    #   ..##..   [2]
    #   .####.   [4]
    #   .####.   [4]
    #   ##..##   [2, 2]
    #   ######   [6]
    #   ######   [6]
    #   .####.   [4]
    #   .#..#.   [1, 1]
    #   ##..##   [2, 2]
    #   #....#   [1, 1]
    row_clues = [
        [2],
        [4],
        [4],
        [2, 2],
        [6],
        [6],
        [4],
        [1, 1],
        [2, 2],
        [1, 1],
    ]
    col_clues = [
        [3, 2],
        [8],
        [3, 3],
        [3, 3],
        [8],
        [3, 2],
    ]

    def rocket_nonogram():
        g = tw.grid.make_grid(10, 6, (0, 1))
        for r, clue in enumerate(row_clues):
            tw.grid.require_runs(tw.grid.row(g, r), clue)
        for c, clue in enumerate(col_clues):
            tw.grid.require_runs(tw.grid.col(g, c), clue)
        return g

    t0 = time.perf_counter()
    n_sols = tw.count(rocket_nonogram)
    t_cnt = time.perf_counter() - t0

    t1 = time.perf_counter()
    board = tw.sample(rocket_nonogram, n=1, seed=42)[0]
    t_samp = time.perf_counter() - t1

    print("=== 2A. 10x6 Nonogram (2^60 ~= 1.15e18 raw boards) ===")
    print(f"  Exact solution count: {n_sols} (computed in {t_cnt * 1000:.1f} ms)")
    print(f"  Exact sample drawn in {t_samp * 1000:.1f} ms:")
    for r in board:
        print("    " + "".join("██" if c else "··" for c in r))


def run_minesweeper_oracle() -> None:
    """Partially revealed 4x5 Minesweeper board with 5 total mines.

    Clues are generated from a real mine layout; some hidden frontier tiles are
    forced safe/mine while others are genuinely ambiguous with exact rational odds.
    """
    rows, cols = 4, 5
    # Ground-truth hidden mine positions (5 mines)
    true_mines = {(0, 2), (1, 4), (2, 2), (3, 0), (3, 4)}
    revealed = {
        (0, 0), (0, 1),
        (1, 0), (1, 1), (1, 2), (1, 3),
        (2, 0), (2, 1),
        (3, 2),
    }
    clues: dict[tuple[int, int], int] = {
        (r, c): sum((nr, nc) in true_mines for nr, nc in tw.grid.neighbors8(rows, cols, r, c))
        for (r, c) in revealed
    }
    total_mines = len(true_mines)

    def build_board():
        g = tw.grid.make_grid(rows, cols, (0, 1))
        # Revealed clue cells are guaranteed safe (0)
        for (r, c), num in clues.items():
            tw.require(g[r][c] == 0)
            nbrs = [g[nr][nc] for nr, nc in tw.grid.neighbors8(rows, cols, r, c)]
            tw.require(tw.grid.sum_expr(nbrs) == num)
        all_cells = [g[r][c] for r in range(rows) for c in range(cols)]
        tw.require(tw.grid.sum_expr(all_cells) == total_mines)
        return g

    t0 = time.perf_counter()
    n_configs = tw.count(build_board)
    hidden = [(r, c) for r in range(rows) for c in range(cols) if (r, c) not in clues]

    # Compute exact rational mine probability for every hidden tile
    probs: dict[tuple[int, int], Fraction] = {}
    for target in hidden:
        def query_cell(rc=target):
            g = build_board()
            return g[rc[0]][rc[1]]
        d = tw.dist(query_cell, exact=True)
        probs[target] = d.get(1, Fraction(0))

    elapsed = time.perf_counter() - t0
    safest = min(probs.items(), key=lambda kv: kv[1])

    print(f"\n=== 2B. Exact Minesweeper Endgame Oracle (4x5, {total_mines} mines) ===")
    print(f"  Valid mine configurations: {n_configs} (all {len(hidden)} exact marginals in {elapsed * 1000:.1f} ms)")
    for r in range(rows):
        cells_str = []
        for c in range(cols):
            if (r, c) in clues:
                cells_str.append(f"  [{clues[(r, c)]}] ")
            else:
                p = probs[(r, c)]
                cells_str.append(f"{float(p)*100:5.1f}%")
        print("    " + " ".join(cells_str))
    print(f"  Safest click: cell {safest[0]} with exact mine probability {safest[1]} ({float(safest[1])*100:.2f}%)")


if __name__ == "__main__":
    run_hard_nonogram()
    run_minesweeper_oracle()
