"""Tests for exact Kirchhoff Matrix-Tree spanning-tree fastpath and graph diagnostics."""

from __future__ import annotations

import math
from collections import deque
from fractions import Fraction
from itertools import product

import twofoil as tw
from twofoil.compiler import compile_program
from twofoil.engine import run_forward
from twofoil.semirings import ExactIntSemiring


def test_matrix_tree_fastpath_matches_frontier_dp_and_cayley():
    edges = [(i, j) for i in range(4) for j in range(i + 1, 4)]

    def k4_uniform():
        active = {e: tw.choose((0, 1), name=f"e_{e[0]}_{e[1]}") for e in edges}
        tw.graph.require_spanning_tree(edges, active)

    cnt, stats = tw.count(k4_uniform, return_stats=True)
    assert cnt == 16
    assert stats.backend == "matrix_tree"
    assert tw.count(k4_uniform, mod=7) == 16 % 7
    assert tw.prob(k4_uniform, exact=True) == Fraction(16, 2**6)

    # Foster's theorem: every edge of K_4 appears in (4-1)/6 = 1/2 of spanning trees
    margs, m_stats = tw.marginals(k4_uniform, exact=True, return_stats=True)
    assert m_stats.backend == "matrix_tree"
    assert sum(m[1] for m in margs.values()) == Fraction(3)
    for m in margs.values():
        assert m == {0: Fraction(1, 2), 1: Fraction(1, 2)}

    plan_dp = compile_program(tw.trace(k4_uniform), keep_output=False)
    assert run_forward(plan_dp, ExactIntSemiring()).get((), 0) == 16

    rep = tw.explain(k4_uniform, query="count")
    assert "Kirchhoff Matrix-Tree" in rep


def test_matrix_tree_weighted_forced_and_edge_cases():
    edges = [
        (0, 1), (1, 2),
        (3, 4), (4, 5),
        (0, 3), (1, 4), (2, 5),
        (0, 0),  # self-loop (must be OFF)
    ]
    probs = {
        (0, 1): Fraction(1, 1),
        (1, 2): Fraction(2, 3),
        (3, 4): Fraction(0, 1),
        (4, 5): Fraction(3, 5),
        (0, 3): Fraction(1, 2),
        (1, 4): Fraction(4, 7),
        (2, 5): Fraction(3, 4),
        (0, 0): Fraction(1, 5),
    }

    def weighted_grid():
        active = tw.graph.edge_choices(edges, probs=probs)
        tw.graph.require_spanning_tree(edges, active)
        tw.choose((10, 20, 30), name="unused_free")

    verts = sorted({v for e in edges for v in e})
    edge_names = [f"edge_{idx}_{e[0]}_{e[1]}" for idx, e in enumerate(edges)]
    exact_sum = Fraction(0)
    prior = Fraction(3)
    marg_num = {name: {0: Fraction(0), 1: Fraction(0)} for name in edge_names}
    for bits in product((0, 1), repeat=len(edges)):
        w = Fraction(3)
        on_edges = []
        for b, e in zip(bits, edges):
            p = probs[e]
            w *= p if b else (Fraction(1) - p)
            if b:
                on_edges.append(e)
        if w == 0:
            continue
        if len(on_edges) != len(verts) - 1 or any(u == v for u, v in on_edges):
            continue
        adj = {v: [] for v in verts}
        for u, v in on_edges:
            adj[u].append(v)
            adj[v].append(u)
        seen = {verts[0]}
        q = deque([verts[0]])
        while q:
            cur = q.popleft()
            for nb in adj[cur]:
                if nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        if len(seen) == len(verts):
            exact_sum += w
            for b, name in zip(bits, edge_names):
                marg_num[name][b] += w

    prog = tw.trace(weighted_grid)
    mt_cnt, c_stats = tw.count(prog, return_stats=True)
    mt_prob, p_stats = tw.prob(prog, exact=True, return_stats=True)
    mt_margs, m_stats = tw.marginals(prog, exact=True, return_stats=True)
    assert c_stats.backend == p_stats.backend == m_stats.backend == "matrix_tree"
    assert mt_cnt == exact_sum
    assert mt_prob == Fraction(exact_sum, prior)

    for name in edge_names:
        ref_m = {b: m / exact_sum for b, m in marg_num[name].items() if m != 0}
        assert mt_margs[name] == ref_m
    assert mt_margs["unused_free"] == {10: Fraction(1, 3), 20: Fraction(1, 3), 30: Fraction(1, 3)}

    def constrained_spanning_tree():
        active = tw.graph.edge_choices([(0, 1), (1, 2), (0, 2)], probs=Fraction(1, 2))
        tw.graph.require_spanning_tree([(0, 1), (1, 2), (0, 2)], active)
        tw.require(active[(0, 1)] == 1)

    c2, s2 = tw.count(constrained_spanning_tree, return_stats=True)
    assert s2.backend != "matrix_tree"
    assert c2 == Fraction(2, 8)

    def disconnected():
        es = [(0, 1), (2, 3)]
        active = {e: tw.choose((0, 1), name=f"e{i}") for i, e in enumerate(es)}
        tw.graph.require_spanning_tree(es, active)

    assert tw.count(disconnected) == 0
    assert tw.prob(disconnected, exact=True) == 0
    assert tw.marginals(disconnected) == {}

    def forced_cycle():
        es = [(0, 1), (1, 2), (0, 2)]
        active = tw.graph.edge_choices(es, probs=Fraction(1, 1))
        tw.graph.require_spanning_tree(es, active)

    assert tw.count(forced_cycle) == 0
    assert tw.prob(forced_cycle, exact=True) == 0
    assert tw.marginals(forced_cycle) == {}


def test_matrix_tree_large_grid_exact_count():
    def grid_trees(rows: int, cols: int):
        edges = [
            ((r, c), (r, c + 1)) for r in range(rows) for c in range(cols - 1)
        ] + [
            ((r, c), (r + 1, c)) for r in range(rows - 1) for c in range(cols)
        ]

        def model():
            active = {e: tw.choose((0, 1)) for e in edges}
            tw.graph.require_spanning_tree(edges, active)

        return model

    assert tw.count(grid_trees(3, 3)) == 192
    assert tw.count(grid_trees(4, 4)) == 100_352
    assert tw.count(grid_trees(5, 5)) == 557_568_000
    c10, st10 = tw.count(grid_trees(10, 10), return_stats=True)
    assert st10.backend == "matrix_tree"
    log_expected = -math.log(100) + sum(
        math.log(4 * math.sin(math.pi * j / 20) ** 2 + 4 * math.sin(math.pi * k / 20) ** 2)
        for j in range(10)
        for k in range(10)
        if not (j == 0 and k == 0)
    )
    assert math.isclose(math.log(c10), log_expected, rel_tol=1e-12)
    assert len(str(c10)) == 43
    assert c10 % 1000 == 0


def test_explain_reports_graph_frontier_on_st_connected_grid():
    edges = [
        ((r, c), (r, c + 1)) for r in range(4) for c in range(3)
    ] + [
        ((r, c), (r + 1, c)) for r in range(3) for c in range(4)
    ]

    def st_grid():
        active = tw.graph.edge_choices(edges, probs=Fraction(4, 5))
        tw.graph.require_connected(edges, active, src=(0, 0), dst=(3, 3))

    rep = tw.explain(st_grid, query="prob")
    assert "Graph constraint (st_connected):" in rep
