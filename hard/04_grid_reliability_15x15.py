"""Brickwall 04: 15x15 Grid Network Exact s-t Reliability (2^420 ~= 2.7e126 states).

Why this breaks current twofoil:
- Contrasts directly with `examples/06_grid_network_reliability.py` (4x6 grid,
  38 edges, frontier width 4 -> <= 15 partition states).
- A 15x15 grid has 225 routers and 420 links (420 choice variables > 120 planner
  cap). Even along an optimal column sweep, the active boundary has 15 vertices.
- The number of non-crossing planar partitions of 15 boundary vertices is the
  Catalan number C_15 = 9,694,845 (plus src/dst tracking). Storing millions of
  Python tuples + arbitrary-precision `Fraction` objects in a Python `dict` blows
  past gigabytes of RAM and stalls in minutes/hours.

Run safely with `--explain-only` first, or scale down with `--rows 6 --cols 6`.
"""

from __future__ import annotations

import argparse
import time
from fractions import Fraction

import twofoil as tw


def build_grid_edges(rows: int, cols: int) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Emit edges in column-sweep order so the active vertex frontier has width <= rows."""
    edges: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for c in range(cols):
        for r in range(rows - 1):
            edges.append(((r, c), (r + 1, c)))
        if c + 1 < cols:
            for r in range(rows):
                edges.append(((r, c), (r, c + 1)))
    return edges


def build_model(rows: int = 15, cols: int = 15):
    edges = build_grid_edges(rows, cols)
    src, dst = (0, 0), (rows - 1, cols - 1)
    probs: dict[tuple[tuple[int, int], tuple[int, int]], Fraction] = {}
    for e in edges:
        (r1, c1), (r2, c2) = e
        is_border = (
            (r1 == r2 and r1 in (0, rows - 1))
            or (c1 == c2 and c1 in (0, cols - 1))
        )
        probs[e] = Fraction(9, 10) if is_border else Fraction(4, 5)

    def grid_reliability():
        active = tw.graph.edge_choices(edges, probs=probs)
        tw.graph.require_connected(edges, active, src=src, dst=dst)

    grid_reliability.__name__ = f"grid_reliability_{rows}x{cols}_{len(edges)}e"
    return grid_reliability


def main() -> None:
    parser = argparse.ArgumentParser(description="Brickwall 04: RxC Grid Exact s-t Reliability")
    parser.add_argument("--rows", type=int, default=15, help="Grid rows (frontier width; default: 15)")
    parser.add_argument("--cols", type=int, default=15, help="Grid columns (default: 15)")
    parser.add_argument(
        "--query",
        choices=("prob", "count"),
        default="prob",
        help="Query to execute: exact s-t probability or connected-subgraph count (default: prob)",
    )
    parser.add_argument("--explain-only", action="store_true", help="Print tw.explain() and exit")
    args = parser.parse_args()

    model = build_model(args.rows, args.cols)
    explain_query = "count" if args.query == "prob" else args.query
    print(tw.explain(model, query=explain_query))
    if args.explain_only:
        return

    t0 = time.perf_counter()
    if args.query == "prob":
        ans = tw.prob(model, exact=True)
        dt = time.perf_counter() - t0
        print(f"\nExact s-t reliability: {float(ans):.10f} ({dt:.3f} s)")
    else:
        ans = tw.count(model)
        dt = time.perf_counter() - t0
        print(f"\nExact connected-subgraph count: {ans} ({dt:.3f} s)")


if __name__ == "__main__":
    main()
