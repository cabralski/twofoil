"""Comprehensive tests for Phase 2 (v0.5-v1.0):
- v0.5: Exact memory-bounded index slicing, realistic Python RAM estimation, parallel workers, stats
- v0.6-v0.7: Sparse factors, min-fill/min-degree tree decompositions & adapters, junction-tree engine
- v0.8: Exact preprocessing (AC-3, unit prop, equivalence merging, UNSAT), factored frontiers,
        Gauss-Lemma rank-1 splitting, Hopcroft DFA minimization, canonical hash-consed MTBDD
- v1.0: Unified automatic backend selection (`backend="auto"`) and diagnostics
"""

from __future__ import annotations

import math
import random
from collections import Counter
from fractions import Fraction

import pytest

import twofoil as tw
from tests.test_reference import _enumerate, _model, _normalize


# ---------------------------------------------------------------------------
# v0.5: Memory estimation, exact slicing, parallel workers & stats
# ---------------------------------------------------------------------------


def test_realistic_memory_estimation_scales_with_vars_and_semiring():
    b_int_1 = tw.estimate_frontier_bytes_per_state(1, semiring_kind="int")
    b_int_10 = tw.estimate_frontier_bytes_per_state(10, semiring_kind="int")
    b_frac_10 = tw.estimate_frontier_bytes_per_state(10, semiring_kind="fraction")
    b_poly_10 = tw.estimate_frontier_bytes_per_state(10, semiring_kind="poly")
    b_single = tw.estimate_frontier_bytes_per_state(10, semiring_kind="int", double_buffered=False)

    assert b_int_10 > b_int_1
    assert b_frac_10 > b_int_10
    assert b_poly_10 > b_frac_10
    assert b_int_10 > b_single

    def clique():
        xs = [tw.choose(range(4), name=f"x{i}") for i in range(4)]
        for i in range(4):
            for j in range(i + 1, 4):
                tw.require(xs[i] != xs[j])

    p = tw.plan(clique, keep_output=False)
    assert p.estimate_memory_mb() > 0.0
    assert p.estimate_states_for_memory(10.0) > p.estimate_states_for_memory(1.0)


def test_v05_slicing_stats_gf_memory_budget_and_parallel_workers():
    def weighted_clique():
        xs = [tw.choose(range(5), weights=(1, 2, 1, 3, 1), name=f"x{i}") for i in range(4)]
        for i in range(4):
            for j in range(i + 1, 4):
                tw.require(xs[i] != xs[j])
        with tw.when(xs[0] == 1):
            tw.weight(tw.symbol("u"))
        return xs[0] + 2 * xs[1]

    def numeric_clique():
        xs = [tw.choose(range(5), weights=(1, 2, 1, 3, 1), name=f"x{i}") for i in range(4)]
        for i in range(4):
            for j in range(i + 1, 4):
                tw.require(xs[i] != xs[j])
        return xs[0] + 2 * xs[1]

    exp_count = tw.count(numeric_clique)
    exp_prob = tw.prob(numeric_clique, exact=True)
    exp_dist = tw.dist(numeric_clique, exact=True)
    exp_gf = tw.gf(weighted_clique)

    # Slicing with return_stats=True reports real aggregated metrics
    c_val, c_stats = tw.count(
        numeric_clique, max_frontier_states=25, slicing="auto", return_stats=True
    )
    assert c_val == exp_count
    assert c_stats.backend == "sliced_dp"
    assert c_stats.num_slices >= 2
    assert c_stats.peak_frontier_states > 0
    assert c_stats.peak_frontier_states <= 25
    assert c_stats.total_expanded_states > 0
    assert "slices evaluated:" in c_stats.summary()

    # Parallel workers match exact count, prob, dist, gf
    assert tw.count(numeric_clique, max_frontier_states=25, slicing="auto", workers=2) == exp_count
    p_val, p_stats = tw.prob(
        numeric_clique, exact=True, max_frontier_states=25, slicing="auto", workers=2, return_stats=True
    )
    assert p_val == exp_prob
    assert p_stats.num_slices >= 2

    d_val, d_stats = tw.dist(
        numeric_clique, exact=True, max_frontier_states=25, slicing="auto", workers=2, return_stats=True
    )
    assert d_val == exp_dist
    assert d_stats.num_slices >= 2

    g_val, g_stats = tw.gf(
        weighted_clique, max_frontier_states=25, slicing="auto", workers=2, return_stats=True
    )
    assert g_val == exp_gf
    assert g_stats.num_slices >= 2

    # Unpicklable local closure in table() falls back cleanly with workers=2
    offset = 7

    def with_closure():
        xs = [tw.choose(range(4), name=f"x{i}") for i in range(4)]
        for i in range(4):
            for j in range(i + 1, 4):
                tw.require(xs[i] != xs[j])
        return tw.table(lambda a, b: a + b + offset, xs[0], xs[1])

    assert tw.dist(with_closure, exact=True, max_frontier_states=20, slicing="auto", workers=2) == tw.dist(
        with_closure, exact=True
    )


# ---------------------------------------------------------------------------
# v0.6: Sparse Factor algebra & Tree Decompositions (+ custom adapters)
# ---------------------------------------------------------------------------


def test_sparse_factor_operations_across_semirings():
    for sem in (
        tw.ExactIntSemiring(),
        tw.FractionSemiring(),
        tw.ModPSemiring(17),
        tw.PolySemiring(),
    ):
        fa = tw.Factor.from_unary(0, [0, 1, 1, 2], [1, 2, 3, 0], sem)
        assert fa.scope == (0,)
        assert fa.support_size == 2
        assert fa.entries[(0,)] == sem.coerce(1)
        assert fa.entries[(1,)] == sem.coerce(5)

        fb = tw.Factor((0, 1), {(0, 0): sem.coerce(2), (1, 0): sem.coerce(3), (1, 1): sem.coerce(4)})
        prod = fa.multiply(fb, sem)
        assert prod.scope == (0, 1)
        assert prod.entries[(0, 0)] == sem.coerce(2)
        assert prod.entries[(1, 0)] == sem.coerce(15)
        assert prod.entries[(1, 1)] == sem.coerce(20)

        elim = prod.eliminate((0,), sem)
        assert elim.scope == (1,)
        assert elim.entries.get((0,), sem.zero) == sem.coerce(17)
        assert elim.entries[(1,)] == sem.coerce(20)

        rest = prod.restrict({0: 1}, sem)
        assert rest.scope == (1,)
        assert rest.entries[(0,)] == sem.coerce(15)
        assert rest.entries[(1,)] == sem.coerce(20)

        proj = prod.project((1,), sem)
        assert proj == elim

        aligned = prod.align((1, 0))
        assert aligned.scope == (1, 0)
        assert aligned.entries[(0, 1)] == sem.coerce(15)

    # Guard on oversized join
    big_a = tw.Factor((0,), {(i,): 1 for i in range(10)})
    big_b = tw.Factor((1,), {(j,): 1 for j in range(10)})
    with pytest.raises(tw.FactorTooLargeError):
        big_a.multiply(big_b, tw.ExactIntSemiring(), max_entries=50)


def test_tree_decompositions_validate_axioms_and_custom_adapter():
    # Balanced binary tree of 15 vertices -> exact treewidth 1
    tree_nodes = list(range(15))
    tree_edges = [(i, 2 * i + 1) for i in range(7)] + [(i, 2 * i + 2) for i in range(7)]
    for method in ("min_fill", "weighted_min_fill", "min_degree", "auto"):
        td = tw.decompose_hypergraph(tree_nodes, tree_edges, method=method)
        tw.validate_tree_decomposition(td, tree_nodes, tree_edges)
        assert td.width == 1

    # 3x4 grid -> treewidth 3
    grid_nodes = list(range(12))
    grid_edges = []
    for r in range(3):
        for c in range(4):
            u = r * 4 + c
            if c + 1 < 4:
                grid_edges.append((u, u + 1))
            if r + 1 < 3:
                grid_edges.append((u, u + 4))
    td_grid = tw.decompose_hypergraph(grid_nodes, grid_edges, method="auto")
    tw.validate_tree_decomposition(td_grid, grid_nodes, grid_edges)
    assert td_grid.width <= 3

    # Disconnected hypergraph with 3-ary hyperedges
    h_nodes = list(range(8))
    h_edges = [(0, 1, 2), (2, 3), (4, 5, 6)]
    td_h = tw.decompose_hypergraph(h_nodes, h_edges)
    tw.validate_tree_decomposition(td_h, h_nodes, h_edges)
    assert td_h.num_components == 3  # {0,1,2,3}, {4,5,6}, {7}
    assert td_h.width == 2

    # Custom pluggable adapter registration
    called = False

    def custom_adapter(nodes, hyperedges, node_bits):
        nonlocal called
        called = True
        return tw.min_degree_decomposition(nodes, hyperedges, node_bits)

    tw.register_decomposer("test_custom", custom_adapter)
    try:
        assert "test_custom" in tw.available_decomposers()
        td_c = tw.decompose_hypergraph(h_nodes, h_edges, method="test_custom")
        assert called
        tw.validate_tree_decomposition(td_c, h_nodes, h_edges)
    finally:
        tw.unregister_decomposer("test_custom")


# ---------------------------------------------------------------------------
# v0.6-v0.7: General junction-tree backend across all queries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(50))
def test_tree_backend_matches_exhaustive_reference(seed):
    prog = tw.trace(lambda: _model(seed))
    names, prior, joint, outputs, _ = _enumerate(prog)
    total = sum(joint.values())

    assert tw.count(prog, backend="tree") == total
    assert tw.count(prog, mod=11, backend="tree") == total % 11
    assert tw.prob(prog, exact=True, backend="tree") == Fraction(total, prior)
    assert tw.gf(prog, backend="tree").terms == ({(): total} if total else {})

    expected_m = {name: Counter() for name in names} if joint else {}
    for vals, mass in joint.items():
        for name, val in zip(names, vals):
            expected_m[name][val] += mass
    assert tw.marginals(prog, exact=True, backend="tree") == {
        name: _normalize(cnt) for name, cnt in expected_m.items()
    }

    if prog.output_nid is not None:
        assert tw.dist(prog, exact=True, backend="tree") == _normalize(outputs)


def test_tree_backend_sample_distribution_and_guards():
    def tree_of_triangles():
        # Treewidth-2 model (not treewidth-1, so forest.py declines it!)
        xs = [tw.choose(range(3), weights=(1, 2, 1), name=f"x{i}") for i in range(6)]
        # Triangle (0, 1, 2), attached triangle (2, 3, 4), leaf edge (4, 5)
        for a, b in ((0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (2, 4), (4, 5)):
            tw.require(xs[a] != xs[b])
        return xs[0] + xs[5]

    expected_dist = tw.dist(tree_of_triangles, exact=True, backend="frontier")
    tree_dist, d_stats = tw.dist(tree_of_triangles, exact=True, backend="tree", return_stats=True)
    assert tree_dist == expected_dist
    assert d_stats.backend == "tree"

    # Empirical samples match exact distribution
    samples, s_stats = tw.sample(tree_of_triangles, n=4000, seed=42, backend="tree", return_stats=True)
    assert s_stats.backend == "tree"
    assert set(samples) <= set(expected_dist)
    counts = Counter(samples)
    for k, exact_p in expected_dist.items():
        emp_p = counts[k] / len(samples)
        assert abs(emp_p - float(exact_p)) < 0.03

    # Tree backend rejects decide() (causal semantics stay on frontier expectimax)
    def with_decision():
        d = tw.decide((0, 1))
        return d

    with pytest.raises(TypeError):
        tw.count(with_decision, backend="tree")

    # Tree backend enforces max_frontier_states
    with pytest.raises(tw.FrontierTooWideError):
        tw.count(tree_of_triangles, backend="tree", max_frontier_states=2)


def test_tree_backend_gf_and_rational_weights():
    def weighted_model():
        a = tw.choose((0, 1, 2), weights=(Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)), name="a")
        b = tw.choose((0, 1, 2), name="b")
        c = tw.choose((0, 1, 2), name="c")
        tw.require(a != b)
        tw.require(b != c)
        tw.require(a != c)
        with tw.when(a == 1):
            tw.weight(tw.symbol("z"))
        return a + b

    def rational_model():
        a = tw.choose((0, 1, 2), weights=(Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)), name="a")
        b = tw.choose((0, 1, 2), name="b")
        c = tw.choose((0, 1, 2), name="c")
        tw.require(a != b)
        tw.require(b != c)
        tw.require(a != c)
        return a + b

    assert tw.gf(weighted_model, exact_rational=True, backend="tree") == tw.gf(
        weighted_model, exact_rational=True, backend="frontier"
    )
    assert tw.prob(rational_model, exact=True, backend="tree") == tw.prob(
        rational_model, exact=True, backend="frontier"
    )
    assert tw.dist(rational_model, exact=True, backend="tree") == tw.dist(
        rational_model, exact=True, backend="frontier"
    )


# ---------------------------------------------------------------------------
# v0.8: Preprocessing (AC-3, unit prop, equiv merge, UNSAT), Factored Frontiers,
#       Rank-1 split, Hopcroft DFA minimization, Hash-consed MTBDD
# ---------------------------------------------------------------------------


def test_preprocess_ac3_equivalence_unit_prop_and_unsat():
    # 1. Chain of strict inequalities forces every single variable via AC-3 + unit prop!
    def strict_chain():
        xs = [tw.choose(range(5), weights=(1, 2, 3, 4, 5), name=f"x{i}") for i in range(5)]
        for i in range(4):
            tw.require(xs[i] < xs[i + 1])
        return sum(xs)

    prog = tw.trace(strict_chain)
    pr = tw.preprocess_program(prog, keep_output=True)
    assert not pr.is_unsat
    assert pr.ac3_pruned_values > 0
    assert pr.unit_propagations == 5
    assert tw.count(prog) == 1 * 2 * 3 * 4 * 5
    assert tw.prob(prog, exact=True) == Fraction(1 * 2 * 3 * 4 * 5, 15**5)
    assert tw.dist(prog, exact=True) == {10: Fraction(1)}

    # 2. Equivalence merging preserves weighted path multiplicity & exact prob()
    def equiv_model():
        a = tw.choose((0, 1, 2), weights=(2, 3, 5), name="a")
        b = tw.choose((0, 1, 2), weights=(7, 11, 13), name="b")
        c = tw.choose((0, 1, 2), weights=(1, 2, 1), name="c")
        tw.require(a == b)
        tw.require(b == c)
        return a

    e_prog = tw.trace(equiv_model)
    e_pr = tw.preprocess_program(e_prog, keep_output=True)
    assert e_pr.equivalences_merged == 2
    expected_num = 2 * 7 * 1 + 3 * 11 * 2 + 5 * 13 * 1
    expected_prior = (2 + 3 + 5) * (7 + 11 + 13) * (1 + 2 + 1)
    assert tw.count(e_prog) == expected_num
    assert tw.prob(e_prog, exact=True) == Fraction(expected_num, expected_prior)
    assert tw.dist(e_prog, exact=True) == {
        0: Fraction(14, expected_num),
        1: Fraction(66, expected_num),
        2: Fraction(65, expected_num),
    }

    # 3. AC-3 detects impossible coloring immediately before contraction
    def k4_3color():
        xs = [tw.choose(range(3), name=f"c{i}") for i in range(4)]
        tw.require(xs[0] == 0)
        tw.require(xs[1] == 1)
        for i in range(4):
            for j in range(i + 1, 4):
                tw.require(xs[i] != xs[j])

    u_prog = tw.trace(k4_3color)
    u_pr = tw.preprocess_program(u_prog, keep_output=False)
    assert u_pr.is_unsat
    assert tw.count(u_prog) == 0
    assert tw.prob(u_prog, exact=True) == 0


def test_factored_frontier_avoids_cartesian_product_blowup():
    # Two independent streaming chains of width ~100 interleaved in trace order!
    # Flat frontier multiplies them (~100 * 100 = 10,000 states),
    # while dynamic factored frontier keeps them separate (~200 entries total!).
    def interleaved_chains():
        s1 = 0
        s2 = 0
        for i in range(12):
            a = tw.choose((0, 1, 2), name=f"a{i}")
            b = tw.choose((0, 1, 2), name=f"b{i}")
            s1 = (s1 * 3 + a) % 53
            s2 = (s2 * 3 + b) % 59
        tw.require(s1 == 17)
        tw.require(s2 == 23)

    c_front, st_front = tw.count(
        interleaved_chains, planner="trace", backend="frontier", return_stats=True
    )
    c_fact, st_fact = tw.count(
        interleaved_chains, planner="trace", backend="factored", return_stats=True
    )
    assert c_front == c_fact
    assert st_fact.backend == "factored_dp"
    # Factored frontier peak entries should be dramatically smaller than flat frontier!
    assert st_fact.peak_frontier_states < st_front.peak_frontier_states // 10


@pytest.mark.parametrize("seed", range(35))
def test_factored_backend_matches_exhaustive_reference(seed):
    prog = tw.trace(lambda: _model(seed))
    _, prior, joint, outputs, _ = _enumerate(prog)
    total = sum(joint.values())

    assert tw.count(prog, backend="factored") == total
    assert tw.count(prog, mod=7, backend="factored") == total % 7
    assert tw.prob(prog, exact=True, backend="factored") == Fraction(total, prior)
    assert tw.gf(prog, backend="factored").terms == ({(): total} if total else {})
    if prog.output_nid is not None:
        assert tw.dist(prog, exact=True, backend="factored") == _normalize(outputs)


def test_exact_rank1_split_and_mtbdd_compression():
    # Exact Gauss-Lemma integer rank-1 split
    sem_i = tw.ExactIntSemiring()
    f_r1 = tw.Factor(
        (0, 1, 2),
        {(a, b, c): (2 * a + 3) * (b + 1) * (c + 2) for a in range(3) for b in range(4) for c in range(2)},
    )
    sp = tw.try_factor_split(f_r1, sem_i)
    assert sp is not None
    assert sp[0].multiply(sp[1], sem_i) == f_r1

    # Rank-2 identity matrix must NOT split
    f_id = tw.Factor((0, 1), {(0, 0): 1, (1, 1): 1})
    assert tw.try_factor_split(f_id, sem_i) is None

    # Rational & modular rank-1 split
    sem_q = tw.FractionSemiring()
    f_q = tw.Factor(
        (0, 1),
        {(a, b): Fraction(a + 1, 3) * Fraction(b + 2, 5) for a in range(3) for b in range(3)},
    )
    sp_q = tw.try_factor_split(f_q, sem_q)
    assert sp_q is not None
    assert sp_q[0].multiply(sp_q[1], sem_q) == f_q

    sem_m = tw.ModPSemiring(17)
    f_m = tw.Factor((0, 1), {(a, b): ((a + 1) * (2 * b + 3)) % 17 for a in range(3) for b in range(4)})
    sp_m = tw.try_factor_split(f_m, sem_m)
    assert sp_m is not None
    assert sp_m[0].multiply(sp_m[1], sem_m) == f_m

    # MTBDD hash-consing compresses symmetric parity / redundant-variable factors
    entries = {}
    for bits in ((a, b, c, d) for a in (0, 1) for b in (0, 1) for c in (0, 1) for d in (0, 1)):
        # Depends only on a ^ d (b and c are redundant!)
        entries[bits] = 5 if (bits[0] ^ bits[3]) else 2
    f_sym = tw.Factor((0, 1, 2, 3), entries)
    dd = tw.MTBDD.from_factor(f_sym, sem_i)
    assert dd.to_factor() == f_sym
    # 16 flat entries collapse to just 5 canonical MTBDD nodes (2 terminals + 3 internal)!
    assert dd.node_count <= 5
    assert dd.restrict({0: 1}).to_factor() == f_sym.restrict({0: 1}, sem_i)
    assert dd.sum_out(3).to_factor() == f_sym.eliminate((3,), sem_i)
    assert dd.apply(dd, sem_i.add).to_factor() == tw.Factor(
        (0, 1, 2, 3), {k: 2 * v for k, v in entries.items()}
    )


def test_hopcroft_dfa_minimization_shrinks_redundant_automata():
    # Redundant regex has duplicate equivalent states before minimization
    dfa = tw.regex.compile_dfa("(a|a|aa)*b", ("a", "b"))
    # Minimal DFA for a*b has only 2 states (before 'b' and after 'b')!
    assert len(set(dfa.transitions.values()) | {dfa.start}) == 2

    def match_model():
        seq = [tw.choose(("a", "b")) for _ in range(6)]
        tw.regex.require_matches(seq, "(a|a|aa)*b", ("a", "b"))

    assert tw.count(match_model) == 1  # Only "aaaaab" matches a*b of length 6

    # Aho-Corasick minimization preserves exact forbidden-motif count
    def forbid_model():
        seq = [tw.choose(("A", "B")) for _ in range(8)]
        tw.regex.require_forbid_any(seq, ("AA", "AAA", "AB"), ("A", "B"))

    # Any 'A' cannot be followed by 'A' or 'B', so 'A' can only appear at the last index!
    # Valid strings: "BBBBBBBB" and "BBBBBBBA" -> exact count 2
    assert tw.count(forbid_model) == 2


# ---------------------------------------------------------------------------
# v1.0: Unified automatic backend selection & diagnostics
# ---------------------------------------------------------------------------


def test_v10_unified_auto_backend_selection_and_explain():
    # Balanced binary tree of triangles (31 nodes): treewidth=2, linear pathwidth >= 6!
    # `backend="auto"` should automatically select `tree` over linear `frontier`!
    def binary_tree_of_triangles():
        # 15 internal + leaf pairs forming a treewidth-2 balanced binary tree of 3-cliques
        nodes = [tw.choose(range(3), name=f"v{i}") for i in range(15)]
        # Build binary tree edges + triangle chord between siblings (2i+1, 2i+2)
        for i in range(7):
            l, r = 2 * i + 1, 2 * i + 2
            tw.require(nodes[i] != nodes[l])
            tw.require(nodes[i] != nodes[r])
            tw.require(nodes[l] != nodes[r])
        return nodes[0]

    p = tw.plan(binary_tree_of_triangles, keep_output=False, backend="auto")
    assert p.selected_backend == "tree"
    assert p.tree_plan is not None
    assert p.tree_plan.treewidth == 2
    assert len(p.backend_candidates) >= 2
    assert "candidate backends" in p.summary()

    exp = tw.explain(binary_tree_of_triangles, query="count", backend="auto")
    assert "Tree decomposition" in exp
    assert "Candidate backends" in exp

    # Auto, tree, and frontier all return the exact same count, prob, dist, marginals
    c_auto, st_auto = tw.count(binary_tree_of_triangles, backend="auto", return_stats=True)
    c_front = tw.count(binary_tree_of_triangles, backend="frontier")
    c_tree = tw.count(binary_tree_of_triangles, backend="tree")
    assert c_auto == c_front == c_tree == 3 * (2**7)
    assert st_auto.backend == "tree"

    assert tw.prob(binary_tree_of_triangles, exact=True, backend="auto") == Fraction(3 * 2**7, 3**15)
    assert tw.dist(binary_tree_of_triangles, exact=True, backend="auto") == {
        0: Fraction(1, 3),
        1: Fraction(1, 3),
        2: Fraction(1, 3),
    }
    assert tw.marginals(binary_tree_of_triangles, exact=True, backend="auto") == tw.marginals(
        binary_tree_of_triangles, exact=True, backend="frontier"
    )

    # Invalid backend name raises ValueError
    with pytest.raises(ValueError, match="Unknown backend"):
        tw.count(binary_tree_of_triangles, backend="quantum")
