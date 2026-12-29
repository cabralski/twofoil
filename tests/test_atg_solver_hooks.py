"""Tests for hooking ATG primitives into the compiler, engine, graph, and query layers."""

from __future__ import annotations

import math
import random
from fractions import Fraction

import pytest

import twofoil as tw
from tests.test_reference import _enumerate, _normalize
from twofoil.compiler import compile_program
from twofoil.engine import run_forward
from twofoil.semirings import ExactIntSemiring


# ---------------------------------------------------------------------------
# 1. Abelian Theorem A.1 (`abelian_cut_rank`) trellis ordering & block splitting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("modulus,H", [
    (2, [[1, 1, 1, 0, 0], [0, 0, 1, 1, 1]]),
    (3, [[1, 2, 1, 0], [0, 1, 1, 2]]),
    (5, [[1, 1, 0, 0], [0, 1, 2, 3]]),
    (4, [[2, 2, 0, 0], [0, 1, 1, 2]]),
    (6, [[3, 2, 1, 0], [0, 3, 2, 1]]),
    (12, [[4, 4, 0], [0, 3, 9]]),
])
def test_abelian_cut_profile_matches_abelian_cut_rank(modulus, H):
    n = len(H[0])
    order = tuple(reversed(range(n)))
    prof = tw.abelian_cut_profile(H, order=order, modulus=modulus)
    assert len(prof) == n - 1
    for k in range(1, n):
        expected = tw.abelian_cut_rank(H, order[:k], modulus=modulus)
        assert prof[k - 1] == expected


def test_abelian_decoupled_blocks_detects_algebraically_hidden_splits():
    # Syntactically all 6 variables are coupled via row 0, but over F_2 RREF
    # decouples into three independent 2-variable blocks: {0,1}, {2,3}, {4,5}!
    H = [
        [1, 1, 1, 1, 1, 1],
        [1, 1, 0, 0, 0, 0],
        [0, 0, 1, 1, 0, 0],
    ]
    blocks = tw.abelian_decoupled_blocks(H, modulus=2)
    assert blocks == ((0, 1), (2, 3), (4, 5))
    for blk in blocks:
        assert tw.abelian_cut_rank(H, blk, modulus=2) == 1

    res = tw.abelian_trellis_order(H, modulus=2)
    assert len(res.blocks) == 3
    assert res.peak_cut_rank == 2
    # Across every block boundary, exact cut rank must be 1 (zero cut-rank bits)
    assert res.cut_ranks[1] == 1
    assert res.cut_ranks[3] == 1


def test_abelian_trellis_order_beats_scrambled_chain_order():
    # 1D parity chain over 14 bits created in a maximally scrambled interleaving order
    chain_len = 14
    perm = [0, 7, 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13]
    inv = {v: i for i, v in enumerate(perm)}
    # Equations: x[0]^x[1]^x[2] = 0, x[2]^x[3]^x[4] = 0, ...
    rows = []
    for start in range(0, chain_len - 2, 2):
        row = [0] * chain_len
        row[inv[start]] = 1
        row[inv[start + 1]] = 1
        row[inv[start + 2]] = 1
        rows.append(row)

    naive_prof = tw.abelian_cut_profile(rows, order=range(chain_len), modulus=2)
    trellis = tw.abelian_trellis_order(rows, modulus=2)
    assert trellis.peak_cut_rank == 2
    assert max(naive_prof) >= 8
    assert trellis.peak_cut_rank < max(naive_prof)
    assert tw.abelian_cut_profile(rows, order=trellis.order, modulus=2) == trellis.cut_ranks

    # End-to-end compiler hook on scrambled parity chain + weights
    def scrambled_parity():
        xs = [tw.choose((0, 1), weights=(1, 2), name=f"b{i}") for i in range(chain_len)]
        for start in range(0, chain_len - 2, 2):
            tw.require((xs[inv[start]] ^ xs[inv[start + 1]] ^ xs[inv[start + 2]]) == 0)
        return xs[inv[0]] + xs[inv[chain_len - 1]]

    plan = tw.plan(scrambled_parity, keep_output=False)
    assert plan.abelian_blocks >= 1
    assert plan.abelian_peak_cut_rank == 2
    assert len(plan.eliminated_abelian_vars) == len(rows)
    assert "Abelian trellis (Thm A.1):" in tw.explain(scrambled_parity, query="count")
    assert tw.prob(scrambled_parity, exact=True) > 0


def test_abelian_component_split_composite_modulus():
    # Two independent mod-4 components: one unit-pivot (a+b=1), one partial-digit (2*c=0).
    def mixed_mod4():
        a = tw.choose(range(4), name="a")
        b = tw.choose(range(4), name="b")
        c = tw.choose(range(4), name="c")
        tw.require((a + b) % 4 == 1)
        tw.require((2 * c) % 4 == 0)
        return (a, b, c)

    plan = tw.plan(mixed_mod4, keep_output=False)
    assert plan.abelian_blocks == 2
    assert len(plan.eliminated_abelian_vars) == 1
    # Count: 4 choices for (a,b) with a+b=1 mod 4, times 2 choices for c in {0,2} = 8
    assert tw.count(mixed_mod4) == 8
    assert tw.prob(mixed_mod4, exact=True) == Fraction(8, 64)
    d = tw.dist(mixed_mod4, exact=True)
    assert len(d) == 8
    assert all((a + b) % 4 == 1 and (2 * c) % 4 == 0 for a, b, c in d)


@pytest.mark.parametrize("seed", range(20))
def test_abelian_trellis_pass_matches_exhaustive_reference(seed):
    rng = random.Random(seed + 1000)

    def build():
        q = rng.choice([2, 3, 4])
        n = rng.randint(4, 6)
        xs = [
            tw.choose(
                range(q),
                weights=[rng.randint(1, 3) for _ in range(q)] if rng.randrange(3) == 0 else None,
                name=f"x{i}",
            )
            for i in range(n)
        ]
        n_eqs = rng.randint(2, 4)
        for _ in range(n_eqs):
            k = rng.randint(2, min(3, n))
            vs = rng.sample(range(n), k)
            expr = sum(rng.randint(1, q - 1) * xs[v] for v in vs)
            tw.require((expr % q) == rng.randrange(q))
        return xs[0] + xs[-1]

    prog = tw.trace(build)
    _, prior, joint, outputs, _ = _enumerate(prog)
    total = sum(joint.values())
    assert tw.count(prog) == total
    assert tw.prob(prog, exact=True) == Fraction(total, prior)
    assert tw.dist(prog, exact=True) == _normalize(outputs)


# ---------------------------------------------------------------------------
# 2. Half-perimeter & shared_index_cost: placement refinement, slicing, pre-flight
# ---------------------------------------------------------------------------


def test_perimeter_refinement_and_scale_invariant_geometric_cut():
    # Scrambled 2x4 grid positions: swapping pairs should strictly reduce shared_index_cost
    nodes = list(range(8))
    edges = [
        ((0, 1), 1.0), ((1, 2), 1.0), ((2, 3), 1.0),
        ((4, 5), 1.0), ((5, 6), 1.0), ((6, 7), 1.0),
        ((0, 4), 1.0), ((1, 5), 1.0), ((2, 6), 1.0), ((3, 7), 1.0),
    ]
    # Deliberately bad placement putting grid neighbors far apart
    bad_pos = {
        0: (0.0, 0.0), 7: (1.0, 0.0), 2: (2.0, 0.0), 5: (3.0, 0.0),
        6: (0.0, 1.0), 1: (1.0, 1.0), 4: (2.0, 1.0), 3: (3.0, 1.0),
    }
    before = tw.shared_index_cost([e for e, _ in edges], [2] * len(edges), bad_pos)
    refined_pos, refined_cost = tw.refine_embedding_perimeter(nodes, edges, bad_pos)
    recomputed = tw.shared_index_cost([e for e, _ in edges], [2] * len(edges), refined_pos)
    assert abs(refined_cost - recomputed) < 1e-9
    assert refined_cost < before

    # Scale invariance of geometric_cut_lower_bound
    base_cut = tw.geometric_cut_lower_bound(refined_pos, refined_cost)
    scaled_pos = {u: (7.5 * x, 7.5 * y) for u, (x, y) in refined_pos.items()}
    scaled_cost = tw.shared_index_cost([e for e, _ in edges], [2] * len(edges), scaled_pos)
    scaled_cut = tw.geometric_cut_lower_bound(scaled_pos, scaled_cost)
    assert base_cut > 0.0
    assert abs(base_cut - scaled_cut) < 1e-12


def test_select_slicing_variables_picks_highest_perimeter_drop():
    # Two clusters connected by a single bridge variable `hub` (node 0) at (0, 0)
    # with long hyperedges stretching to (-10, 0) and (+10, 0).
    positions = {
        0: (0.0, 0.0),
        1: (-10.0, 0.0),
        2: (-10.0, 1.0),
        3: (10.0, 0.0),
        4: (10.0, 1.0),
    }
    hyperedges = [
        ((0, 1), 1.0),
        ((0, 2), 1.0),
        ((0, 3), 1.0),
        ((0, 4), 1.0),
        ((1, 2), 1.0),
        ((3, 4), 1.0),
    ]
    cands = tw.select_slicing_variables(
        [0, 1, 2, 3, 4],
        hyperedges,
        positions,
        node_bits={i: 1.0 for i in range(5)},
        node_names={0: "hub", 1: "l1", 2: "l2", 3: "r1", 4: "r2"},
    )
    assert cands[0].nid == 0
    assert cands[0].name == "hub"
    assert cands[0].perimeter_drop > 35.0


def test_exact_perimeter_guided_slicing_bypasses_tight_frontier_cap():
    def clique_4():
        xs = [tw.choose(range(5), name=f"x{i}") for i in range(4)]
        for i in range(4):
            for j in range(i + 1, 4):
                tw.require(xs[i] != xs[j])
        return sum(xs[i] * (i + 1) for i in range(4))

    # Without slicing, cap=30 raises FrontierTooWideError
    with pytest.raises(tw.FrontierTooWideError):
        tw.count(clique_4, max_frontier_states=30)
    with pytest.raises(tw.FrontierTooWideError):
        tw.prob(clique_4, max_frontier_states=30)
    with pytest.raises(tw.FrontierTooWideError):
        tw.dist(clique_4, max_frontier_states=30)

    # With ATG perimeter-guided slicing="auto" (or explicit slice_vars), exact results succeed!
    expected_count = tw.count(clique_4)
    expected_prob = tw.prob(clique_4, exact=True)
    expected_dist = tw.dist(clique_4, exact=True)

    assert tw.count(clique_4, max_frontier_states=30, slicing="auto") == expected_count
    assert tw.count(clique_4, mod=17, max_frontier_states=30, slicing="auto") == expected_count % 17
    assert tw.prob(clique_4, exact=True, max_frontier_states=30, slicing="auto") == expected_prob
    assert tw.dist(clique_4, exact=True, max_frontier_states=30, slicing="auto") == expected_dist
    assert tw.count(clique_4, max_frontier_states=30, slice_vars=("x0",)) == expected_count

    # explain() surfaces geometric cut estimate and slicing suggestions on tight budget
    rep = tw.explain(clique_4, max_frontier_states=10)
    assert "Suggested ATG perimeter slicing variables:" in rep
    assert "Cauchy-Crofton geometric cut" in rep


@pytest.mark.parametrize("seed", range(20))
def test_slicing_matches_exhaustive_reference(seed):
    rng = random.Random(seed + 2000)

    def build():
        dom0 = [0, 0, 1, 2] if rng.randrange(2) else [0, 1, 2]
        w0 = [rng.randint(0, 3) for _ in dom0]
        if sum(w0) == 0:
            w0[0] = 1
        a = tw.choose(dom0, weights=w0 if rng.randrange(2) else None, name="a")
        b = tw.choose(range(3), weights=(1, 2, 1) if rng.randrange(2) else None, name="b")
        c = tw.choose((0, 1), name="c")
        d = tw.choose((0, 1, 2), name="d")
        tw.require(a + b + d <= rng.randint(2, 5))
        if rng.randrange(2):
            tw.require((a + c) % 2 == rng.randrange(2))
        if rng.randrange(2):
            with tw.when(c == 1):
                tw.weight(Fraction(1, 2))
        return a + 2 * b - d

    prog = tw.trace(build)
    _, prior, joint, outputs, _ = _enumerate(prog)
    total = sum(joint.values())

    assert tw.count(prog, slice_vars=("a",)) == total
    assert tw.count(prog, max_frontier_states=4, slicing="auto") == total
    assert tw.prob(prog, exact=True, slice_vars=("a",)) == Fraction(total, prior)
    assert tw.prob(prog, exact=True, max_frontier_states=4, slicing="auto") == Fraction(total, prior)
    assert tw.dist(prog, exact=True, slice_vars=("a",)) == _normalize(outputs)
    assert tw.dist(prog, exact=True, max_frontier_states=4, slicing="auto") == _normalize(outputs)


# ---------------------------------------------------------------------------
# 3. Theorem 2.1 (`rank_lower_bound`) pre-SVD gating, precision budgeting & approx mode
# ---------------------------------------------------------------------------


def test_theorem_2_1_compression_assessment_and_precision_budget():
    # Tight tolerance & integer precision: Theorem 2.1 proves incompressibility -> skip SVD
    tight = tw.assess_cut_compression(100, eps=0.01, frac_bits=0, mod_bits=64)
    assert not tight.compressible
    assert tight.recommendation == "keep_exact"
    assert abs(tight.min_rank - tw.rank_lower_bound(100, 0.01, frac_bits=0, mod_bits=64)) < 1e-12

    # Unattainable max_rank -> recommends slice_or_mc
    impossible = tw.assess_cut_compression(100, eps=0.05, frac_bits=0, mod_bits=64, max_rank=50)
    assert not impossible.compressible
    assert impossible.recommendation == "slice_or_mc"

    # Looser tolerance / high frac_bits -> permits SVD truncation
    loose = tw.assess_cut_compression(100, eps=0.5, frac_bits=16, mod_bits=32)
    assert loose.compressible
    assert loose.recommendation == "svd_truncate"

    # Precision budgeting guarantees rank_lower_bound >= min_retention * cut_rank
    budget = tw.budget_precision(100, eps=0.1, frac_bits=8, min_retention=0.85)
    assert budget.guaranteed_rank >= 85.0 - 1e-9
    assert budget.achieved_retention >= 0.85 - 1e-9
    assert tw.rank_lower_bound(100, 0.1, frac_bits=8, mod_bits=budget.mod_bits - 1) < 85.0

    # Impossible retention >= 1 - eps^2 raises ValueError
    with pytest.raises(ValueError, match="unattainable"):
        tw.budget_precision(100, eps=0.5, frac_bits=0, min_retention=0.8)


def test_approx_solver_theorem_2_1_gating_svd_and_quantization():
    # Coupled 4-variable model with rank-1 + small perturbation weights across cut
    def coupled_low_rank():
        a = tw.choose(range(4), name="a")
        b = tw.choose(range(4), name="b")
        c = tw.choose(range(4), name="c")
        d = tw.choose(range(4), name="d")
        # Dominant separable factor + weak coupling between (a,b) and (c,d)
        tw.weight(100 + (a + b) * (c + d))
        tw.require(a + b + c + d >= 2)
        return (a + c) % 3

    exact_c = float(tw.count(coupled_low_rank))
    exact_p = float(tw.prob(coupled_low_rank))
    exact_d = tw.dist(coupled_low_rank)

    # Case A: Tight eps=1e-4 -> Theorem 2.1 proves incompressibility and SKIPS SVD!
    res_tight = tw.approx_count(
        coupled_low_rank,
        eps=1e-4,
        frac_bits=0,
        mod_bits=64,
        svd_threshold=8,
    )
    assert res_tight.svd_skipped_by_theorem_2_1 >= 1
    assert res_tight.svd_attempted == 0
    assert res_tight.value == pytest.approx(exact_c, rel=1e-9)

    # Case B: Loose eps=0.45 -> Theorem 2.1 permits SVD and SVD actually compresses the cut!
    res_svd = tw.approx_prob(
        coupled_low_rank,
        eps=0.45,
        frac_bits=0,
        mod_bits=16,
        svd_threshold=8,
    )
    assert res_svd.svd_attempted >= 1
    assert res_svd.svd_applied >= 1
    assert res_svd.max_relative_frobenius_error <= 0.45 + 1e-9
    assert res_svd.value == pytest.approx(exact_p, rel=0.25)

    # Case C: approx_dist with auto precision budgeting & fixed-point quantization
    res_dist = tw.approx_dist(coupled_low_rank, eps=0.05, frac_bits=8, svd_threshold=8)
    assert res_dist.precision_budget is not None
    assert set(res_dist.value) == set(exact_d)
    for k, p_exact in exact_d.items():
        assert res_dist.value[k] == pytest.approx(p_exact, abs=0.02)

    # Case D: Modular wraparound detection when mod_bits is deliberately tiny
    res_wrap = tw.approx_count(coupled_low_rank, eps=0.05, mod_bits=4, svd_threshold=8)
    assert res_wrap.modular_wrap_detected

    # explain(..., eps=...) surfaces Theorem 2.1 compressibility analysis
    rep = tw.explain(coupled_low_rank, query="count", eps=0.05, frac_bits=4, mod_bits=64)
    assert "ATG Theorem 2.1 compressibility" in rep


# ---------------------------------------------------------------------------
# 4. Matroid capacity (Theorem B.1) & Kirchhoff Matrix-Tree determinant fastpath
# ---------------------------------------------------------------------------


def test_graphic_matroid_capacity_matches_explicit_matroid_capacity():
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]
    positions = {0: (0.0, 0.0), 1: (1.0, 0.0), 2: (1.0, 1.0), 3: (0.0, 1.0)}
    scores = [0.2, -0.1, 0.5, 0.0, -0.3]

    # Small graph delegates directly to matroid_capacity on signed incidence vectors
    g_cap = tw.graphic_matroid_capacity(edges, positions, scores=scores, trials=400, seed=7)
    vectors = []
    points = []
    for u, v in edges:
        vec = [0.0] * 4
        vec[u] = 1.0
        vec[v] = -1.0
        vectors.append(vec)
        points.append((0.5 * (positions[u][0] + positions[v][0]), 0.5 * (positions[u][1] + positions[v][1])))
    m_cap = tw.matroid_capacity(vectors, points, scores=scores, trials=400, seed=7)
    assert abs(g_cap - m_cap) < 1e-12

    # Larger graph (5x5 grid, 25 vertices, 40 edges) uses Kruskal fastpath cleanly
    grid_edges = [
        ((r, c), (r, c + 1)) for r in range(5) for c in range(4)
    ] + [
        ((r, c), (r + 1, c)) for r in range(4) for c in range(5)
    ]
    grid_cap = tw.graphic_matroid_capacity(grid_edges, trials=200, seed=0)
    assert grid_cap > 0.0


def test_matrix_tree_fastpath_matches_frontier_dp_and_cayley():
    # Complete graph K_4 has 4^(4-2) = 16 spanning trees
    k4_edges = [(i, j) for i in range(4) for j in range(i + 1, 4)]

    def k4_uniform():
        active = {e: tw.choose((0, 1), name=f"e_{e[0]}_{e[1]}") for e in k4_edges}
        tw.graph.require_spanning_tree(k4_edges, active)

    cnt, stats = tw.count(k4_uniform, return_stats=True)
    assert cnt == 16
    assert stats.backend == "matrix_tree"
    assert tw.count(k4_uniform, mod=7) == 16 % 7
    assert tw.prob(k4_uniform, exact=True) == Fraction(16, 2**6)

    # Every edge of K_4 appears in exactly (4-1)/6 = 1/2 of spanning trees (Foster's theorem)
    margs, m_stats = tw.marginals(k4_uniform, exact=True, return_stats=True)
    assert m_stats.backend == "matrix_tree"
    assert sum(m[1] for m in margs.values()) == Fraction(3)
    for m in margs.values():
        assert m == {0: Fraction(1, 2), 1: Fraction(1, 2)}

    # Compare against frontier DP directly (compiled without Matrix-Tree)
    plan_dp = compile_program(tw.trace(k4_uniform), keep_output=False)
    assert run_forward(plan_dp, ExactIntSemiring()).get((), 0) == 16

    # explain() reports Matrix-Tree fastpath & ATG Theorem B.1 matroid capacity
    rep = tw.explain(k4_uniform, query="count")
    assert "Kirchhoff Matrix-Tree" in rep
    assert "ATG graphic matroid capacity (Thm B.1)" in rep


def test_matrix_tree_weighted_forced_and_edge_cases():
    # Weighted 2x3 grid + forced-ON edge + forced-OFF edge + self-loop + unused free choice!
    edges = [
        (0, 1), (1, 2),
        (3, 4), (4, 5),
        (0, 3), (1, 4), (2, 5),
        (0, 0),  # self-loop (must be OFF)
    ]
    probs = {
        (0, 1): Fraction(1, 1),   # forced ON
        (1, 2): Fraction(2, 3),
        (3, 4): Fraction(0, 1),   # forced OFF
        (4, 5): Fraction(3, 5),
        (0, 3): Fraction(1, 2),
        (1, 4): Fraction(4, 7),
        (2, 5): Fraction(3, 4),
        (0, 0): Fraction(1, 5),   # self-loop with p=1/5 -> must be 0 (factor 4/5)
    }

    def weighted_grid():
        active = tw.graph.edge_choices(edges, probs=probs)
        tw.graph.require_spanning_tree(edges, active)
        tw.choose((10, 20, 30), name="unused_free")

    # Independent exhaustive spanning-tree enumeration (zero compiler/engine code shared)
    from collections import deque
    from itertools import product

    verts = sorted({v for e in edges for v in e})
    edge_names = [f"edge_{idx}_{e[0]}_{e[1]}" for idx, e in enumerate(edges)]
    exact_sum = Fraction(0)
    prior = Fraction(3)  # unused_free has 3 uniform values
    marg_num = {name: {0: Fraction(0), 1: Fraction(0)} for name in edge_names}
    for bits in product((0, 1), repeat=len(edges)):
        w = Fraction(3)  # multiplicity from unused_free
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
        # Check connectivity via BFS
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

    # Compare every single marginal against exact exhaustive enumeration!
    for name in edge_names:
        ref_m = {b: m / exact_sum for b, m in marg_num[name].items() if m != 0}
        assert mt_margs[name] == ref_m
    assert mt_margs["unused_free"] == {10: Fraction(1, 3), 20: Fraction(1, 3), 30: Fraction(1, 3)}

    # Verify fallback to frontier DP when an extra constraint is added
    def constrained_spanning_tree():
        active = tw.graph.edge_choices([(0, 1), (1, 2), (0, 2)], probs=Fraction(1, 2))
        tw.graph.require_spanning_tree([(0, 1), (1, 2), (0, 2)], active)
        tw.require(active[(0, 1)] == 1)

    c2, s2 = tw.count(constrained_spanning_tree, return_stats=True)
    assert s2.backend != "matrix_tree"
    assert c2 == Fraction(2, 8)  # 2 of 3 spanning trees contain edge (0,1), each prob 1/8

    # Impossible cases: disconnected graph & forced-ON cycle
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
    # 3x3 grid has exactly 192 spanning trees (well-known exact combinatorial value)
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
    # 4x4 grid has 100,352 spanning trees; 5x5 grid has 557,568,000 (OEIS A007341)
    assert tw.count(grid_trees(4, 4)) == 100_352
    assert tw.count(grid_trees(5, 5)) == 557_568_000
    # 10x10 grid (100 vertices, 180 edges, 2^180 subgraphs) solved instantaneously via Matrix-Tree!
    c10, st10 = tw.count(grid_trees(10, 10), return_stats=True)
    assert st10.backend == "matrix_tree"
    # Verify exact 43-digit value against the closed-form eigenvalue product formula
    log_expected = -math.log(100) + sum(
        math.log(4 * math.sin(math.pi * j / 20) ** 2 + 4 * math.sin(math.pi * k / 20) ** 2)
        for j in range(10)
        for k in range(10)
        if not (j == 0 and k == 0)
    )
    assert math.isclose(math.log(c10), log_expected, rel_tol=1e-12)
    # 10x10 grid spanning trees has 43 decimal digits (OEIS A007341 a(10))
    assert len(str(c10)) == 43
    assert c10 % 1000 == 0


def test_explain_flags_matroid_capacity_on_st_connected_grid():
    edges = [
        ((r, c), (r, c + 1)) for r in range(4) for c in range(3)
    ] + [
        ((r, c), (r + 1, c)) for r in range(3) for c in range(4)
    ]

    def st_grid():
        active = tw.graph.edge_choices(edges, probs=Fraction(4, 5))
        tw.graph.require_connected(edges, active, src=(0, 0), dst=(3, 3))

    rep = tw.explain(st_grid, query="prob")
    assert "ATG graphic matroid capacity (Thm B.1, st_connected):" in rep
