"""Grid & 2D puzzle helpers (Minesweeper, Nonograms, Sudoku, Lights Out)."""

from __future__ import annotations

from typing import Any, Iterable, Sequence

from twofoil.ir import Expr, choose, require, table


def make_grid(
    rows: int,
    cols: int,
    domain: Iterable[Any] = (0, 1),
    *,
    prefix: str = "c",
) -> list[list[Expr]]:
    """Create a `rows x cols` grid of `choose(domain)` cells."""
    dom = tuple(domain)
    return [
        [choose(dom, name=f"{prefix}_{r}_{c}") for c in range(cols)]
        for r in range(rows)
    ]


def row(grid: Sequence[Sequence[Expr]], r: int) -> list[Expr]:
    return list(grid[r])


def col(grid: Sequence[Sequence[Expr]], c: int) -> list[Expr]:
    return [grid[r][c] for r in range(len(grid))]


def neighbors4(rows: int, cols: int, r: int, c: int) -> list[tuple[int, int]]:
    out = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols:
            out.append((nr, nc))
    return out


def neighbors8(rows: int, cols: int, r: int, c: int) -> list[tuple[int, int]]:
    out = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                out.append((nr, nc))
    return out


def sum_expr(cells: Sequence[Expr]) -> Expr:
    """Left-associative sum of cell expressions (friendly to frontier liveness)."""
    if not cells:
        raise ValueError("sum_expr requires at least one cell")
    acc = cells[0]
    for c in cells[1:]:
        acc = acc + c
    return acc


def all_different(cells: Sequence[Expr]) -> None:
    """Require all expressions in `cells` to take distinct values."""
    for i in range(len(cells)):
        for j in range(i + 1, len(cells)):
            require(cells[i] != cells[j])


def require_runs(line: Sequence[Expr], clues: Sequence[int]) -> None:
    """Constrain a binary {0, 1} line to match Nonogram run-length `clues`.

    Compiled as a minimal streaming finite automaton so frontier width stays tiny
    (never materializes the entire line at once!).
    """
    clues_t = tuple(clues)
    n = len(line)

    # Automaton state: (clue_idx, current_run_len) or None if dead.
    # For each cell, transition deterministically and prune immediately on None.
    def step_fn(state: tuple[int, int] | None, bit: int) -> tuple[int, int] | None:
        if state is None:
            return None
        ci, run = state
        if bit == 1:
            if ci >= len(clues_t):
                return None
            nrun = run + 1
            if nrun > clues_t[ci]:
                return None
            return (ci, nrun)
        else:
            if run == 0:
                return (ci, 0)
            if run != clues_t[ci]:
                return None
            return (ci + 1, 0)

    def accept_fn(state: tuple[int, int] | None) -> bool:
        if state is None:
            return False
        ci, run = state
        if run == 0:
            return ci == len(clues_t)
        return ci == len(clues_t) - 1 and run == clues_t[ci]

    state_bound = sum(c + 1 for c in clues_t) + 2
    st: Any = (0, 0)
    for idx, cell in enumerate(line):
        rem_cells = n - 1 - idx
        st = table(step_fn, st, cell, name=f"runs_step_{idx}", domain_size=state_bound)
        require(table(lambda s: s is not None, st, domain_size=2))
        # Early feasibility check: remaining required ones + gaps must fit
        if clues_t:
            def feasible_fn(s: tuple[int, int] | None, rem: int = rem_cells) -> bool:
                if s is None:
                    return False
                ci, run = s
                if ci >= len(clues_t):
                    return True
                need = (clues_t[ci] - run)
                for k in range(ci + 1, len(clues_t)):
                    need += 1 + clues_t[k]
                return need <= rem
            require(table(feasible_fn, st, domain_size=2))
    require(table(accept_fn, st, domain_size=2))
