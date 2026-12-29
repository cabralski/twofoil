"""Brickwall 01: 25x25 Multi-Run Nonogram (2^625 ~= 1.4e188 raw boards).

Why this breaks current twofoil:
- 625 binary choice variables (>120 hard cap, so the 2D geometric planner shuts off).
- Every row cut must carry all 25 column-automaton states simultaneously, plus
  the active row automaton.
- Without constraint propagation (AC-3 / line-solver deduction), treewidth/slicing,
  or a native compiled backend, the frontier explodes exponentially in RAM.

Run safely with `--explain-only` first, or scale down with `--size 10`.
"""

from __future__ import annotations

import argparse
import time

import twofoil as tw


def _runs_of(bits: list[int]) -> list[int]:
    runs: list[int] = []
    cur = 0
    for b in bits:
        if b:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    return runs


def make_nonogram_clues(size: int = 25) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
    """Generate a deterministic, guaranteed-satisfiable NxN nonogram with rich multi-run clues.

    Combines concentric rings, diagonal spokes, and a deterministic bit-mask so
    rows and columns have multiple short-to-medium runs (genuinely ambiguous
    locally, unlike trivial all-filled or single-block boards).
    """
    board: list[list[int]] = []
    c = (size - 1) / 2.0
    for r in range(size):
        row: list[int] = []
        for col in range(size):
            dr = abs(r - c)
            dc = abs(col - c)
            ring = int(max(dr, dc)) % 3 == 0
            diag = (r + col) % 5 == 0 or (r - col) % 7 == 0
            noise = ((r * 37 + col * 17 + r * col * 13) ^ (r * 7)) % 5 == 0
            cell = 1 if ((ring ^ diag) or noise) else 0
            row.append(cell)
        board.append(row)

    row_clues = [_runs_of(row) for row in board]
    col_clues = [_runs_of([board[r][col] for r in range(size)]) for col in range(size)]
    return row_clues, col_clues, board


def build_model(size: int = 25):
    row_clues, col_clues, _ = make_nonogram_clues(size)

    def nonogram_nxn():
        g = tw.grid.make_grid(size, size, (0, 1))
        for r, clue in enumerate(row_clues):
            tw.grid.require_runs(tw.grid.row(g, r), clue)
        for col, clue in enumerate(col_clues):
            tw.grid.require_runs(tw.grid.col(g, col), clue)
        return g

    nonogram_nxn.__name__ = f"nonogram_{size}x{size}"
    return nonogram_nxn


def main() -> None:
    parser = argparse.ArgumentParser(description="Brickwall 01: NxN Nonogram")
    parser.add_argument("--size", type=int, default=25, help="Grid side length N (default: 25)")
    parser.add_argument(
        "--query",
        choices=("count", "solve"),
        default="count",
        help="Query to execute (default: count)",
    )
    parser.add_argument("--explain-only", action="store_true", help="Print tw.explain() and exit")
    args = parser.parse_args()

    model = build_model(args.size)
    print(tw.explain(model, query=args.query))
    if args.explain_only:
        return

    t0 = time.perf_counter()
    if args.query == "count":
        ans = tw.count(model)
        dt = time.perf_counter() - t0
        print(f"\nExact solution count: {ans} ({dt:.3f} s)")
    else:
        sol = tw.solve(model)
        dt = time.perf_counter() - t0
        print(f"\nFound solution: {sol is not None} ({dt:.3f} s)")


if __name__ == "__main__":
    main()
