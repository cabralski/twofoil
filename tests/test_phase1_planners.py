"""Tests for Phase 1 (v0.3–v0.4): Gaussian Sweep planner & ArcTN linear-order optimizer."""

from __future__ import annotations

import itertools
import random
import time
from fractions import Fraction

import pytest

import twofoil as tw
from twofoil.compiler import compile_program
from twofoil.gaussian import (
    GaussianSweepResult,
    build_primal_adjacency,
    critical_decay_shell_weights,
    gaussian_sweep_order,
    gaussian_sweep_orders,
)
from twofoil.geometry import _cut_profile, gaussian_sweep_orders as geom_gaussian_sweep_orders
from twofoil.optimizer import (
    OptimizationResult,
    _adjacent_swap_delta,
    _prepare_indexed,
    _score_and_cuts,
    _score_vertex_and_cuts,
    exact_window_optimize,
    local_refine_order,
    optimize_linear_order,
    parallel_tempering_order,
    randomized_greedy_order,
    simulated_annealing_order,
)


def _make_sparse_graph(n: int, max_deg: int, seed: int) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    edges: set[tuple[int, int]] = set()
    deg = [0] * n
    for _ in range(n * 200):
        u, v = rng.randrange(n), rng.randrange(n)
        if u == v:
            continue
        if u > v:
            u, v = v, u
        if deg[u] < max_deg and deg[v] < max_deg and (u, v) not in edges:
            edges.add((u, v))
            deg[u] += 1
            deg[v] += 1
    return sorted(edges)


# ---------------------------------------------------------------------------
# v0.3: Gaussian Sweep Planner (`src/twofoil/gaussian.py`)
# ---------------------------------------------------------------------------


def test_gaussian_sweep_primal_shells_and_reexports():
    assert geom_gaussian_sweep_orders is gaussian_sweep_orders
    assert tw.gaussian_sweep_orders is gaussian_sweep_orders
    assert tw.gaussian_sweep_order is gaussian_sweep_order

    # Primal adjacency expands small hyperedges to weighted cliques and wide ones to paths
    small_edges = [((0, 1, 2), 2.0)]
    adj_small = build_primal_adjacency(3, small_edges)
    assert adj_small[0] == [(1, 1.0), (2, 1.0)]
    wide_edges = [(tuple(range(20)), 3.0)]
    adj_wide = build_primal_adjacency(20, wide_edges, max_clique_size=16)
    assert adj_wide[0] == [(1, 3.0)]
    assert len(adj_wide[10]) == 2  # path neighbors 9 and 11

    # Scrambled 24-node chain: Gaussian sweep recovers narrow cut width
    n = 24
    rng = random.Random(5)
    perm = list(range(n))
    rng.shuffle(perm)
    chain_edges = [((perm[i], perm[i + 1]), 1.0) for i in range(n - 1)]

    res = gaussian_sweep_order(list(range(n)), chain_edges, trials=32, radius=3, seed=0, top_k=3)
    assert isinstance(res, GaussianSweepResult)
    assert sorted(res.order) == list(range(n))
    assert 1 <= len(res.candidates) <= 3
    assert res.peak_cut_bits <= 3.0 + 1e-9
    assert res.peak_cut_bits < _cut_profile(list(range(n)), chain_edges)[0]
    assert res.peak_cut_bits == pytest.approx(_cut_profile(res.order, chain_edges)[0])

    # Deterministic given seed
    res2 = gaussian_sweep_order(list(range(n)), chain_edges, trials=32, radius=3, seed=0, top_k=3)
    assert res == res2

    # Custom shell_weights support (explicit distance-shell coefficients)
    custom = gaussian_sweep_orders(
        list(range(n)),
        chain_edges,
        trials=16,
        radius=3,
        seed=1,
        shell_weights=(1.0, 0.8, 0.5, 0.25),
    )
    assert custom
    assert all(sorted(o) == list(range(n)) for o in custom)
    assert min(_cut_profile(o, chain_edges)[0] for o in custom) <= 4.0 + 1e-9


def test_gaussian_sweep_isolates_disconnected_components_and_scales():
    # Two disjoint 12-node chains: must NEVER interleave on the frontier
    edges = [((i, i + 1), 1.0) for i in range(11)] + [((12 + i, 13 + i), 1.0) for i in range(11)]
    orders = gaussian_sweep_orders(list(range(24)), edges, trials=16, radius=3, seed=4)
    comp_a = set(range(12))
    for ord_v in orders:
        first_half = set(ord_v[:12])
        assert first_half == comp_a or first_half.isdisjoint(comp_a)

    # Large graph (> 400 vertices) triggers sparse diffusion fallback cleanly
    big_n = 450
    big_rng = random.Random(19)
    big_perm = list(range(big_n))
    big_rng.shuffle(big_perm)
    big_edges = [((big_perm[i], big_perm[i + 1]), 1.0) for i in range(big_n - 1)]
    res_big = gaussian_sweep_order(list(range(big_n)), big_edges, trials=8, radius=3, seed=0)
    assert sorted(res_big.order) == list(range(big_n))
    assert res_big.peak_cut_bits < _cut_profile(list(range(big_n)), big_edges)[0] * 0.5

    # Edge cases & validation
    assert gaussian_sweep_orders([], [], trials=4) == [()]
    assert gaussian_sweep_orders([7], [], trials=4) == [(7,)]
    assert gaussian_sweep_order([1, 2, 3], [], trials=4).peak_cut_bits == 0.0

    with pytest.raises(ValueError, match="trials"):
        gaussian_sweep_orders([0, 1], [((0, 1), 1.0)], trials=0)
    with pytest.raises(ValueError, match="radius"):
        gaussian_sweep_orders([0, 1], [((0, 1), 1.0)], radius=0)
    with pytest.raises(ValueError, match="shell_weights"):
        gaussian_sweep_orders([0, 1], [((0, 1), 1.0)], shell_weights=())
    with pytest.raises(ValueError, match="shell_weights"):
        gaussian_sweep_orders([0, 1], [((0, 1), 1.0)], shell_weights=(1.0, float("nan")))
    with pytest.raises(ValueError, match="top_k"):
        gaussian_sweep_order([0, 1], [((0, 1), 1.0)], top_k=0)
    with pytest.raises(ValueError, match="Unknown mode"):
        gaussian_sweep_orders([0, 1], [((0, 1), 1.0)], mode="bogus")  # type: ignore[arg-type]


def test_gaspers_critical_decay_padded_and_mixed_labels():
    # Exact Definition 5.2(a) shell weights: (max(2, p - 1))^{-d/2}
    w3 = critical_decay_shell_weights(3, 4)
    assert w3 == pytest.approx(tuple(2.0 ** (-0.5 * d) for d in range(5)))
    w4 = critical_decay_shell_weights(4, 3)
    assert w4 == pytest.approx(tuple(3.0 ** (-0.5 * d) for d in range(4)))
    w5 = critical_decay_shell_weights(5, 3)
    assert w5 == pytest.approx((1.0, 0.5, 0.25, 0.125))
    # Degrees <= 2 clamp to base 2 (matching p = 3 critical decay)
    assert critical_decay_shell_weights(2, 3) == w3[:4]
    assert tw.critical_decay_shell_weights is critical_decay_shell_weights

    with pytest.raises(ValueError, match="max_degree"):
        critical_decay_shell_weights(-1, 3)
    with pytest.raises(ValueError, match="radius"):
        critical_decay_shell_weights(3, 0)

    # Mathematical identity: on a 3-regular graph (prism graph C_8 x K_2, 16 vertices),
    # Definition 5.2(a) padded labels and Definition 5.2(b) mixed path-product labels
    # define IDENTICAL unit kernel rows and therefore identical vertex orders!
    m_ring = 8
    prism_edges = []
    for i in range(m_ring):
        prism_edges.append(((i, (i + 1) % m_ring), 1.0))
        prism_edges.append(((m_ring + i, m_ring + (i + 1) % m_ring), 1.0))
        prism_edges.append(((i, m_ring + i), 1.0))
    nodes = list(range(2 * m_ring))

    ord_padded = gaussian_sweep_orders(nodes, prism_edges, trials=12, radius=3, seed=7, mode="padded")
    ord_mixed = gaussian_sweep_orders(nodes, prism_edges, trials=12, radius=3, seed=7, mode="mixed")
    assert ord_padded == ord_mixed

    # All four modes run cleanly on irregular mixed-degree graphs
    rng = random.Random(17)
    irr_n = 30
    caps = [rng.choice([3, 3, 4, 5, 6]) for _ in range(irr_n)]
    irr_edges = set()
    deg = [0] * irr_n
    for _ in range(5000):
        u, v = rng.randrange(irr_n), rng.randrange(irr_n)
        if u != v:
            if u > v:
                u, v = v, u
            if deg[u] < caps[u] and deg[v] < caps[v] and (u, v) not in irr_edges:
                irr_edges.add((u, v))
                deg[u] += 1
                deg[v] += 1
    irr_hedges = [(e, 1.0) for e in sorted(irr_edges)]
    irr_nodes = list(range(irr_n))
    for m in ("padded", "mixed", "diffusion", "auto"):
        res = gaussian_sweep_order(irr_nodes, irr_hedges, trials=16, radius=3, seed=0, mode=m)  # type: ignore[arg-type]
        assert sorted(res.order) == irr_nodes
        assert res.peak_cut_bits < _cut_profile(irr_nodes, irr_hedges)[0]


# ---------------------------------------------------------------------------
# v0.4: ArcTN-inspired Linear-Order Optimizer (`src/twofoil/optimizer.py`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(10))
def test_incremental_adjacent_swap_delta_is_exact(seed):
    rng = random.Random(seed)
    n = 12
    hyperedges = []
    for _ in range(18):
        k = rng.randint(2, 5)
        verts = tuple(sorted(rng.sample(range(n), k)))
        w = rng.choice([0.5, 1.0, 1.5, 2.25, 3.0])
        hyperedges.append((verts, w))

    nodes = list(range(n))
    _, edges_idx, inc = _prepare_indexed(nodes, hyperedges)
    order = list(range(n))
    rng.shuffle(order)
    _, cuts = _score_and_cuts(order, edges_idx, n)
    pos = [0] * n
    for r, u in enumerate(order):
        pos[u] = r

    for i in range(n - 1):
        delta = _adjacent_swap_delta(i, order[i], order[i + 1], pos, edges_idx, inc)
        swapped = list(order)
        swapped[i], swapped[i + 1] = swapped[i + 1], swapped[i]
        _, swapped_cuts = _score_and_cuts(swapped, edges_idx, n)
        # Every cut other than i is invariant
        for t in range(n - 1):
            if t == i:
                assert cuts[i] + delta == pytest.approx(swapped_cuts[i], abs=1e-9)
            else:
                assert cuts[t] == pytest.approx(swapped_cuts[t], abs=1e-9)


@pytest.mark.parametrize("seed", range(8))
def test_exact_window_held_karp_matches_bruteforce_permutations(seed):
    rng = random.Random(seed + 100)
    n = 11
    start = 3
    k = 5  # 5! = 120 permutations to check exhaustively
    hyperedges = []
    for _ in range(16):
        arity = rng.randint(2, 4)
        verts = tuple(sorted(rng.sample(range(n), arity)))
        w = rng.choice([0.5, 1.0, 1.5, 2.0])
        hyperedges.append((verts, w))
    # Guarantee a spanning edge crossing the entire window [3..7]
    hyperedges.append(((0, n - 1), 1.25))

    order = list(range(n))
    rng.shuffle(order)
    _, edges_idx, inc = _prepare_indexed(order, hyperedges)

    # Brute-force globally optimal permutation of positions [start : start + k]
    base_idx = list(range(n))
    best_bf = _score_and_cuts(base_idx, edges_idx, n)[0]
    for perm_w in itertools.permutations(range(start, start + k)):
        cand = base_idx[:start] + list(perm_w) + base_idx[start + k:]
        c = _score_and_cuts(cand, edges_idx, n)[0]
        if c < best_bf:
            best_bf = c

    # Run our two-pass Held-Karp DP on the exact same single window
    from twofoil.optimizer import _optimize_window_held_karp

    cur = list(range(n))
    _, cuts = _score_and_cuts(cur, edges_idx, n)
    pos = list(range(n))
    _optimize_window_held_karp(cur, pos, cuts, edges_idx, inc, start, k)
    hk_cost, hk_cuts_ref = _score_and_cuts(cur, edges_idx, n)

    # In-place maintained cuts match full recomputation
    assert cuts == pytest.approx(hk_cuts_ref, abs=1e-9)
    # Held-Karp matches exact brute-force global optimum on (peak, work, rent)!
    assert hk_cost[0] == pytest.approx(best_bf[0], abs=1e-7)
    assert hk_cost[1] == pytest.approx(best_bf[1], abs=1e-7)
    assert hk_cost[2] == pytest.approx(best_bf[2], abs=1e-7)


def test_optimizer_passes_improve_scrambled_graphs_and_respect_budget():
    # Scrambled 4x6 grid (24 vertices): true pathwidth is ~4 bits
    rows, cols = 4, 6
    n = rows * cols
    rng = random.Random(21)
    perm = list(range(n))
    rng.shuffle(perm)
    grid_edges = []
    for r in range(rows):
        for c in range(cols):
            u = perm[r * cols + c]
            if c + 1 < cols:
                grid_edges.append(((u, perm[r * cols + c + 1]), 1.0))
            if r + 1 < rows:
                grid_edges.append(((u, perm[(r + 1) * cols + c]), 1.0))

    nodes = list(range(n))
    base_cost = _cut_profile(nodes, grid_edges)
    assert base_cost[0] >= 12.0

    # Randomized greedy produces diverse, strong starts
    g1 = randomized_greedy_order(nodes, grid_edges, seed=0)
    g2 = randomized_greedy_order(nodes, grid_edges, seed=7)
    assert sorted(g1) == nodes and sorted(g2) == nodes
    assert _cut_profile(g1, grid_edges)[0] < base_cost[0]
    assert g1 != g2

    # Local refinement strictly improves scrambled order
    ref = local_refine_order(nodes, grid_edges, max_passes=4, max_evals=250, window_size=6)
    assert sorted(ref) == nodes
    assert _cut_profile(ref, grid_edges) < base_cost

    # Exact window optimization never worsens order
    win = exact_window_optimize(ref, grid_edges, window_size=6, stride=2)
    assert sorted(win) == nodes
    assert _cut_profile(win, grid_edges) <= _cut_profile(ref, grid_edges)

    # Simulated annealing & parallel tempering strictly improve scrambled order
    sa = simulated_annealing_order(nodes, grid_edges, max_steps=400, seed=0, planning_budget_ms=60.0)
    assert sorted(sa) == nodes
    assert _cut_profile(sa, grid_edges) < base_cost

    pt = parallel_tempering_order(nodes, grid_edges, num_replicas=4, sweeps=40, seed=0, planning_budget_ms=80.0)
    assert sorted(pt) == nodes
    assert _cut_profile(pt, grid_edges) < base_cost

    # Unified optimize_linear_order: light & heavy tiers, both objectives, respects budget
    t0 = time.perf_counter()
    res_light = optimize_linear_order(
        nodes, grid_edges, initial_orders=[nodes], tier="light", planning_budget_ms=30.0, seed=0
    )
    dt_light = time.perf_counter() - t0
    assert isinstance(res_light, OptimizationResult)
    assert sorted(res_light.order) == nodes
    assert res_light.peak_cut_bits <= 6.0
    assert dt_light < 0.5  # stays well bounded

    res_heavy = optimize_linear_order(
        nodes, grid_edges, initial_orders=[nodes], tier="heavy", planning_budget_ms=120.0, seed=0
    )
    assert sorted(res_heavy.order) == nodes
    assert res_heavy.peak_cut_bits <= 6.0
    assert res_heavy.tier == "heavy"

    # Vertex-frontier objective
    res_vert = optimize_linear_order(
        nodes, grid_edges, initial_orders=[nodes], tier="light", objective="vertex", planning_budget_ms=40.0, seed=0
    )
    assert sorted(res_vert.order) == nodes
    _, edges_idx, _ = _prepare_indexed(nodes, grid_edges)
    v_init = _score_vertex_and_cuts(nodes, edges_idx, [1.0] * n, n)[0]
    v_opt = _score_vertex_and_cuts(list(res_vert.order), edges_idx, [1.0] * n, n)[0]
    assert v_opt < v_init

    # Validation checks
    with pytest.raises(ValueError, match="tier"):
        optimize_linear_order(nodes, grid_edges, tier="turbo")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="objective"):
        optimize_linear_order(nodes, grid_edges, objective="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="planning_budget_ms"):
        optimize_linear_order(nodes, grid_edges, planning_budget_ms=-5.0)
    with pytest.raises(ValueError, match="window_size"):
        exact_window_optimize(nodes, grid_edges, window_size=12)
    with pytest.raises(ValueError, match="num_replicas"):
        parallel_tempering_order(nodes, grid_edges, num_replicas=1)


def test_optimizer_isolates_disconnected_components():
    edges = [((i, i + 1), 1.0) for i in range(7)] + [((8 + i, 9 + i), 1.0) for i in range(7)]
    nodes = list(range(16))
    for obj in ("hyperedge", "vertex"):
        res = optimize_linear_order(nodes, edges, tier="light", objective=obj, planning_budget_ms=30.0, seed=0)
        comp_a = set(range(8))
        first_half = set(res.order[:8])
        assert first_half == comp_a or first_half.isdisjoint(comp_a)


# ---------------------------------------------------------------------------
# Compiler & Query Integration (tw.plan, tw.explain, tw.count, tw.prob, tw.dist)
# ---------------------------------------------------------------------------


def test_plan_explain_and_queries_expose_all_planner_controls():
    edges = _make_sparse_graph(22, 3, seed=7)

    def sparse_indset():
        xs = [tw.choose((0, 1), name=f"x{i}") for i in range(22)]
        for u, v in edges:
            tw.require(xs[u] + xs[v] <= 1)
        return xs[0] + xs[1]

    traced = tw.trace(sparse_indset)
    p_trace = tw.plan(traced, keep_output=False, planner="trace")
    assert p_trace.selected_planner == "trace"

    p_geom = tw.plan(traced, keep_output=False, planner="geometric")
    assert p_geom.selected_planner.startswith("geometric")

    p_gauss = tw.plan(traced, keep_output=False, planner="gaussian", trials=32, radius=3, seed=2)
    assert p_gauss.selected_planner.startswith("gaussian")
    assert p_gauss.peak_cut_bits < p_trace.peak_cut_bits

    p_greedy = tw.plan(traced, keep_output=False, planner="greedy")
    assert p_greedy.selected_planner.startswith("greedy")

    p_mf = tw.plan(traced, keep_output=False, planner="min_fill")
    assert p_mf.selected_planner.startswith("min_fill")

    p_light = tw.plan(traced, keep_output=False, planner="light", planning_budget_ms=35.0, seed=0)
    assert p_light.peak_cut_bits <= p_trace.peak_cut_bits

    p_heavy = tw.plan(traced, keep_output=False, planner="heavy", planning_budget_ms=80.0, seed=0)
    assert p_heavy.peak_cut_bits <= p_trace.peak_cut_bits

    p_auto_budget = tw.plan(traced, keep_output=False, planner="auto", planning_budget_ms=50.0, seed=0)
    assert p_auto_budget.peak_cut_bits <= p_trace.peak_cut_bits

    # Exact answers agree bit-for-bit across EVERY planner mode!
    ref_count = tw.count(traced, planner="trace")
    ref_prob = tw.prob(traced, exact=True, planner="trace")
    ref_dist = tw.dist(traced, exact=True, planner="trace")

    for pl, kw in (
        ("gaussian", {"trials": 24, "radius": 3, "seed": 1}),
        ("geometric", {}),
        ("light", {"planning_budget_ms": 25.0}),
        ("heavy", {"planning_budget_ms": 60.0}),
        ("auto", {"planning_budget_ms": 30.0}),
    ):
        assert tw.count(traced, planner=pl, **kw) == ref_count
        assert tw.prob(traced, exact=True, planner=pl, **kw) == ref_prob
        assert tw.dist(traced, exact=True, planner=pl, **kw) == ref_dist

    # explain() accepts planner controls cleanly
    exp = tw.explain(traced, query="prob", planner="gaussian", trials=16, radius=3, seed=0)
    assert "Planner: gaussian" in exp

    # Validation errors on invalid planner controls
    with pytest.raises(ValueError, match="Unknown planner"):
        tw.plan(traced, planner="nonexistent")
    with pytest.raises(ValueError, match="trials"):
        tw.plan(traced, planner="gaussian", trials=0)
    with pytest.raises(ValueError, match="radius"):
        tw.plan(traced, planner="gaussian", radius=0)
    with pytest.raises(ValueError, match="planning_budget_ms"):
        tw.plan(traced, planner="light", planning_budget_ms=0.0)
    with pytest.raises(ValueError, match="planning_budget_ms"):
        tw.plan(traced, planner="heavy", planning_budget_ms=True)  # type: ignore[arg-type]


def test_decisions_preserve_causal_order_under_all_planners():
    def game():
        x = tw.choose((1, 5), name="x")
        d1 = tw.decide((0, 1), mode="max", name="d1")
        y = tw.choose((0, 4), name="y")
        d2 = tw.decide((0, 2), mode="min", name="d2")
        z = tw.choose((1, 3), name="z")
        tw.require(x + y + z >= 2)
        return d1 * (y - x) + d2 * (z - y)

    traced = tw.trace(game)
    for pl in ("trace", "geometric", "gaussian", "light", "heavy", "auto"):
        p = compile_program(traced, keep_output=True, planner=pl, trials=16, planning_budget_ms=25.0)
        order = [s.node.name for s in p.steps if s.kind in ("CHOOSE", "DECIDE")]
        assert order == ["x", "d1", "y", "d2", "z"]
        assert p.selected_planner == "trace"


@pytest.mark.parametrize("seed", range(15))
def test_phase1_planners_match_exhaustive_reference(seed):
    from tests.test_reference import _enumerate

    def model():
        rng = random.Random(seed + 700)
        n = 5
        xs = [
            tw.choose((0, 1, 2), weights=(1, 2, 1), name=f"x{i}")
            if rng.randrange(3) == 0
            else tw.choose((0, 1), name=f"x{i}")
            for i in range(n)
        ]
        # Random sparse constraints + optional linear parity + weights
        for _ in range(rng.randint(3, 6)):
            u, v = rng.sample(range(n), 2)
            tw.require(xs[u] + xs[v] <= rng.randint(1, 2))
        if rng.randrange(2):
            tw.weight(1 + xs[0] + xs[-1])
        return xs[0] + 2 * xs[2]

    traced = tw.trace(model)
    _, prior, joint, outputs, _ = _enumerate(traced)
    ref_count = sum(joint.values())
    ref_prob = Fraction(ref_count, prior)
    ref_dist = {k: Fraction(v, ref_count) for k, v in outputs.items()} if ref_count else {}

    for pl, kw in (
        ("gaussian", {"trials": 16, "radius": 2, "seed": seed}),
        ("light", {"planning_budget_ms": 20.0, "seed": seed}),
        ("heavy", {"planning_budget_ms": 35.0, "seed": seed}),
        ("auto", {"seed": seed}),
    ):
        assert tw.count(traced, planner=pl, **kw) == ref_count
        assert tw.prob(traced, exact=True, planner=pl, **kw) == ref_prob
        assert tw.dist(traced, exact=True, planner=pl, **kw) == ref_dist


def test_phase1_planners_boundary_cases():
    # Impossible constraints
    def unsat():
        xs = [tw.choose((0, 1), name=f"x{i}") for i in range(6)]
        for i in range(5):
            tw.require(xs[i] + xs[i + 1] <= 1)
        tw.require(xs[0] + xs[1] == 2)
        return xs[0]

    # Zero weights & repeated values & unused free choice (path multiplicity)
    def weighted_repeated():
        a = tw.choose((1, 1, 2), weights=(1, 0, 3), name="a")
        b = tw.choose((0, 1), name="b")
        c = tw.choose((0, 1), name="c")
        unused = tw.choose((0, 1, 2), name="unused")
        tw.require(a + b + c >= 2)
        return (a, b + c)

    for model in (unsat, weighted_repeated):
        traced = tw.trace(model)
        ref_c = tw.count(traced, planner="trace")
        ref_p = tw.prob(traced, exact=True, planner="trace")
        ref_d = tw.dist(traced, exact=True, planner="trace")
        for pl in ("gaussian", "light", "heavy", "auto"):
            kw = {"planning_budget_ms": 25.0} if pl in ("light", "heavy") else {}
            assert tw.count(traced, planner=pl, **kw) == ref_c
            assert tw.prob(traced, exact=True, planner=pl, **kw) == ref_p
            assert tw.dist(traced, exact=True, planner=pl, **kw) == ref_d


def test_graph_order_edges_supports_radius_and_gaussian_shells():
    edges = _make_sparse_graph(20, 3, seed=31)
    rng = random.Random(31)
    shuffled = list(edges)
    rng.shuffle(shuffled)
    sc_in = tw.graph.score_edge_order(shuffled, terminals=(0, 19))

    ordered = tw.graph.order_edges(
        shuffled, terminals=(0, 19), planner="gaussian", trials=32, radius=4, seed=0
    )
    assert sorted(ordered) == sorted(shuffled)
    sc_g = tw.graph.score_edge_order(ordered, terminals=(0, 19))
    assert sc_g.cost_key < sc_in.cost_key

    with pytest.raises(ValueError, match="radius"):
        tw.graph.order_edges(shuffled, radius=0)
