"""Example 06: Hard Graph Reliability — Exact 4x6 Grid Network (2^38 ~= 275 billion states!).

Demonstrates:
1. Exact s-t connectivity probability across a 4x6 grid network (24 routers, 38 links ->
   2^38 = 274,877,906,944 failure states!) using streaming frontier component partitions.
2. Exact sensitivity analysis: how much does hardening a single core link (from 0.80 -> 0.99)
   improve end-to-end reliability?
3. ATG Appendix B (Theorem B.1) logistic-matroid Monte Carlo capacity bound on the graph's
   incidence matrix (spanning-tree / Kirchhoff matroid).
"""

from __future__ import annotations

import random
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


def run_grid_reliability() -> None:
    rows, cols = 4, 6
    edges = build_grid_edges(rows, cols)
    src, dst = (0, 0), (rows - 1, cols - 1)
    assert len(edges) == 38  # 2^38 = 274,877,906,944 failure configurations!

    # Heterogeneous link reliabilities: outer ring = 9/10, inner core links = 4/5
    base_probs: dict[tuple[tuple[int, int], tuple[int, int]], Fraction] = {}
    for e in edges:
        (r1, c1), (r2, c2) = e
        is_border = (
            (r1 == r2 and r1 in (0, rows - 1))
            or (c1 == c2 and c1 in (0, cols - 1))
        )
        base_probs[e] = Fraction(9, 10) if is_border else Fraction(4, 5)

    def reliability_prog(edge_list, probs_map):
        def prog():
            active = tw.graph.edge_choices(edge_list, probs=probs_map)
            tw.graph.require_connected(edge_list, active, src=src, dst=dst)
        return prog

    # Automatic pre-trace edge ordering from a scrambled edge list!
    scrambled = list(edges)
    random.Random(42).shuffle(scrambled)
    t_ord0 = time.perf_counter()
    auto_edges = tw.graph.order_edges(scrambled, terminals=(src, dst), planner="auto", trials=64, seed=0)
    t_ord = time.perf_counter() - t_ord0
    sc_shuf = tw.graph.score_edge_order(scrambled, terminals=(src, dst))
    sc_auto = tw.graph.score_edge_order(auto_edges, terminals=(src, dst))

    t0 = time.perf_counter()
    p_base, stats = tw.prob(reliability_prog(auto_edges, base_probs), exact=True, return_stats=True)
    t_base = time.perf_counter() - t0

    # What if we upgrade one critical corner-exit link ((0,0) -> (0,1)) from 9/10 to 99/100?
    upgraded_corner = dict(base_probs)
    upgraded_corner[((0, 0), (0, 1))] = Fraction(99, 100)
    p_up_corner = tw.prob(reliability_prog(auto_edges, upgraded_corner), exact=True)

    # Versus upgrading one interior bridge ((1,2) -> (1,3)) from 4/5 to 99/100?
    upgraded_mid = dict(base_probs)
    upgraded_mid[((1, 2), (1, 3))] = Fraction(99, 100)
    p_up_mid = tw.prob(reliability_prog(auto_edges, upgraded_mid), exact=True)

    print(f"=== 6A. Exact {rows}x{cols} Grid Network Reliability (2^{len(edges)} = {2**len(edges):,} states!) ===")
    print(f"  Scrambled frontier width:        {sc_shuf.peak_active_vertices} vertices (Bell bound {sc_shuf.peak_bell_bits:.1f} bits)")
    print(f"  Auto-ordered frontier width:     {sc_auto.peak_active_vertices} vertices (Bell bound {sc_auto.peak_bell_bits:.2f} bits, ordered in {t_ord * 1000:.1f} ms)")
    print(f"  Baseline exact s-t reliability:  {float(p_base):.8f}  (computed in {t_base * 1000:.1f} ms, peak {stats.peak_frontier_states} actual states)")
    print(f"  Exact rational denominator bits: {p_base.denominator.bit_length()} bits")
    print(f"  Upgrade corner link (0,0)-(0,1): +{float(p_up_corner - p_base)*100:.4f}%  (-> {float(p_up_corner):.8f})")
    print(f"  Upgrade interior    (1,2)-(1,3): +{float(p_up_mid - p_base)*100:.4f}%  (-> {float(p_up_mid):.8f})")


def run_spanning_tree_matroid_capacity() -> None:
    """ATG Appendix B (Theorem B.1): estimate spanning-tree matroid capacity of a 3x4 grid."""
    rows, cols = 3, 4
    edges = build_grid_edges(rows, cols)
    verts = [(r, c) for r in range(rows) for c in range(cols)]
    v2i = {v: i for i, v in enumerate(verts)}
    # Reduced oriented incidence matrix (drop last vertex so column bases == spanning trees!)
    n_rows = len(verts) - 1
    vectors: list[list[float]] = []
    points: list[tuple[float, float]] = []
    for (u, v) in edges:
        col = [0.0] * n_rows
        if v2i[u] < n_rows:
            col[v2i[u]] = 1.0
        if v2i[v] < n_rows:
            col[v2i[v]] = -1.0
        vectors.append(col)
        # Place each edge at its geometric midpoint in R^2
        points.append((0.5 * (u[1] + v[1]), 0.5 * (u[0] + v[0])))

    t0 = time.perf_counter()
    cap_bits = tw.matroid_capacity(vectors, points, trials=1500, seed=0, base2=True)
    elapsed = time.perf_counter() - t0
    print("\n=== 6B. ATG Appendix B: Logistic-Matroid Capacity of 3x4 Grid Spanning Trees ===")
    print(f"  Estimated planar capacity F:     {cap_bits:.3f} bits ({elapsed * 1000:.1f} ms)")


if __name__ == "__main__":
    run_grid_reliability()
    run_spanning_tree_matroid_capacity()
