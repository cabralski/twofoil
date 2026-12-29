"""Tests for Section 1.3: scalable ordering, multi-start planning, CSE, JIT scheduling & bit bounds."""

from __future__ import annotations

import math
import random
from fractions import Fraction

import pytest

import twofoil as tw
from twofoil.compiler import _estimate_all_node_bits, compile_program
from twofoil.geometry import (
    _cut_profile,
    embed_hypergraph_2d,
    geometric_sweep_order,
    greedy_frontier_order,
    min_fill_order,
)


def _fib(n: int) -> int:
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def test_geometry_orderings_scale_to_large_graphs():
    n = 1500
    nodes = list(range(n))
    edges = [((i, i + 1), 1.0) for i in range(n - 1)]

    pos = embed_hypergraph_2d(nodes, edges)
    assert len(pos) == n
    assert all(math.isfinite(x) and math.isfinite(y) for x, y in pos.values())

    sw = geometric_sweep_order(nodes, edges)
    assert sorted(sw.order) == nodes
    assert sw.peak_cut_bits <= 2.0 + 1e-9

    gf = greedy_frontier_order(nodes, edges)
    assert sorted(gf) == nodes
    assert _cut_profile(gf, edges)[0] <= 2.0 + 1e-9

    mf = min_fill_order(nodes, edges)
    assert sorted(mf) == nodes
    assert _cut_profile(mf, edges)[0] <= 2.0 + 1e-9


def test_planner_handles_more_than_120_variables_scrambled_chain():
    n = 150
    rng = random.Random(42)
    perm = list(range(n))
    rng.shuffle(perm)

    def model():
        xs = [tw.choose((0, 1), name=f"x{i}") for i in range(n)]
        for i in range(n - 1):
            tw.require(xs[perm[i]] + xs[perm[i + 1]] <= 1)

    prog = tw.trace(model)
    p_off = compile_program(prog, keep_output=False, use_geometric_planner=False)
    p_on = compile_program(prog, keep_output=False, use_geometric_planner=True)

    assert p_off.peak_live_vars >= 40
    assert p_on.peak_live_vars <= 4
    assert p_on.peak_cut_bits <= 5.0
    assert p_on.perimeter_lower_bound > 0.0
    # Independent sets on a path of n vertices = F_{n+2}.
    assert tw.count(prog) == _fib(n + 2)


def test_planner_handles_more_than_120_variables_rectangular_grid():
    rows, cols = 4, 35  # 140 choices > old 120 cap; row-major has width >= 35

    def model():
        g = tw.grid.make_grid(rows, cols, (0, 1))
        for r in range(rows):
            for c in range(cols):
                if c + 1 < cols:
                    tw.require(g[r][c] + g[r][c + 1] <= 1)
                if r + 1 < rows:
                    tw.require(g[r][c] + g[r + 1][c] <= 1)

    prog = tw.trace(model)
    p_off = compile_program(prog, keep_output=False, use_geometric_planner=False)
    p_on = compile_program(prog, keep_output=False, use_geometric_planner=True)

    assert p_off.peak_live_vars >= 35
    assert p_on.peak_live_vars <= 8
    assert p_on.peak_cut_bits <= 9.0
    assert tw.count(prog) > 0


def test_planner_drives_ordering_from_streaming_automata_nonogram():
    # 3x45 = 135 binary choices (> 120 cap), coupled only via streaming table() automata.
    active_cols = {2, 10, 18, 26, 34, 42}

    def rect_nonogram():
        g = tw.grid.make_grid(3, 45, (0, 1))
        for r in range(3):
            tw.grid.require_runs(tw.grid.row(g, r), [1, 1])
        for c in range(45):
            tw.grid.require_runs(tw.grid.col(g, c), [1] if c in active_cols else [])

    prog = tw.trace(rect_nonogram)
    p_off = compile_program(prog, keep_output=False, use_geometric_planner=False)
    p_on = compile_program(prog, keep_output=False, use_geometric_planner=True)

    assert p_off.peak_live_vars >= 40
    assert p_on.peak_live_vars <= 10
    assert p_on.peak_cut_bits < p_off.peak_cut_bits * 0.4
    # 6 non-adjacent columns partitioned into 3 rows of 2 each: 6! / (2! 2! 2!) = 90.
    assert tw.count(prog) == 90


def test_bit_weighted_planner_prefers_narrow_bits_over_fewer_vars():
    # In trace order, 10-bit `big` is chosen first, then `x`, then 6 binary `cs`,
    # then `y` (which finally reads `big` directly via `big != y`), forcing `big`
    # to stay live across `cs` (and `sum(cs)`). The planner resolves `big` with `x`
    # and `y` immediately, killing 10-bit `big` and carrying only 1-bit `x`/`y`.
    def model():
        big = tw.choose(range(1024), name="big")
        x = tw.choose((0, 1), name="x")
        cs = [tw.choose((0, 1), name=f"c{i}") for i in range(6)]
        y = tw.choose((0, 1), name="y")
        tw.require(big != x)
        tw.require(big != y)
        for c in cs:
            tw.require(x + c <= 1)
            tw.require(y + c <= 1)
        tw.require(sum(cs) >= 1)

    prog = tw.trace(model)
    p_off = compile_program(prog, keep_output=False, use_geometric_planner=False)
    p_on = compile_program(prog, keep_output=False, use_geometric_planner=True)
    assert p_on.peak_cut_bits < p_off.peak_cut_bits - 3.0
    assert p_on.peak_cut_bits <= 13.5
    # Only x=0, y=0 permits sum(cs) >= 1 (63 nonempty subsets), with big in 1..1023 (1023 values).
    assert tw.count(prog) == 1023 * 63


def test_decisions_preserve_causal_trace_order():
    def game():
        x = tw.choose((1, 5), name="x")
        d = tw.decide((0, 1), mode="max", name="d")
        y = tw.choose((0, 4), name="y")
        tw.require(x + y >= 1)
        return d * (y - x)

    plan = tw.plan(game, keep_output=True)
    branch_names = [s.node.name for s in plan.steps if s.kind in ("CHOOSE", "DECIDE")]
    assert branch_names == ["x", "d", "y"]
    # When x=1, d=1 gets E[y - 1] = 1 > 0; when x=5, d=0 gets 0 > E[y - 5] = -3 -> overall 1/2.
    assert tw.best(game).value == Fraction(1, 2)


def test_cse_deduplicates_pure_ops_but_preserves_choice_and_table_identity():
    calls = 0

    def side_counter(v):
        nonlocal calls
        calls += 1
        return v + 1

    def model():
        x = tw.choose((0, 1), name="x")
        y = tw.choose((0, 1), name="y")
        # Duplicate pure ops should hash-cons to the exact same SSA node.
        a1 = 1 - x
        a2 = 1 - x
        assert a1.nid == a2.nid
        s1 = (a1 + y) >= 1
        s2 = (a2 + y) >= 1
        assert s1.nid == s2.nid
        # Distinct choose() calls must NEVER share a node.
        assert x.nid != y.nid
        # Distinct table() calls must NEVER be merged by CSE.
        t1 = tw.table(side_counter, x)
        t2 = tw.table(side_counter, x)
        assert t1.nid != t2.nid
        return t1 + t2

    prog = tw.trace(model)
    assert tw.dist(prog, exact=True) == {2: Fraction(1, 2), 4: Fraction(1, 2)}
    assert calls == 4  # 2 distinct table() nodes x 2 values of x


def test_3sat_cse_and_jit_eliminate_derived_op_frontier_bloat():
    rng = random.Random(2026)
    n_vars = 60
    n_clauses = round(n_vars * 4.26)
    clauses = []
    for _ in range(n_clauses):
        vs = tuple(sorted(rng.sample(range(n_vars), 3)))
        negs = (bool(rng.randint(0, 1)), bool(rng.randint(0, 1)), bool(rng.randint(0, 1)))
        clauses.append(((vs[0], negs[0]), (vs[1], negs[1]), (vs[2], negs[2])))

    def sat():
        xs = tw.bits.bits(n_vars, prefix="x")
        for (v0, n0), (v1, n1), (v2, n2) in clauses:
            l0 = (1 - xs[v0]) if n0 else xs[v0]
            l1 = (1 - xs[v1]) if n1 else xs[v1]
            l2 = (1 - xs[v2]) if n2 else xs[v2]
            tw.require((l0 + l1 + l2) >= 1)

    p = tw.plan(sat, keep_output=False)
    # Without CSE + JIT scheduling, duplicate `1 - x` and partial clause sums
    # inflated live vars to > 3 * n_vars. With them, peak stays <= n_vars + 4.
    assert p.peak_live_vars <= n_vars + 4
    assert p.peak_cut_bits <= n_vars + 8.0


def test_narrowing_derived_op_does_not_extend_wide_parent_lifetime():
    # `wide` is 10 bits; `bit = wide & 1` is 1 bit. After `wide` dies early,
    # carrying `bit` (1 bit) across 8 inner coins must NOT keep 10-bit `wide` alive!
    def model():
        wide = tw.choose(range(1024), name="wide")
        tw.require(wide % 3 == 0)
        bit = wide & 1
        acc = 0
        for _ in range(8):
            acc = acc + tw.choose((0, 1))
        tw.require((acc + bit) % 2 == 0)
        return acc

    p = tw.plan(model, keep_output=True)
    # Peak should be ~10 (wide) + 1 (bit) = ~11 bits, NEVER carrying 10-bit wide alongside acc+coins!
    assert p.peak_cut_bits < 16.0
    # Verify exact probability: 342 multiples of 3 in 0..1023 (171 even, 171 odd),
    # and sum of 8 fair coins has equal even/odd parity -> prob = 1/2 * (342/1024).
    assert tw.prob(model, exact=True) == Fraction(171, 1024)


def test_partial_ops_stay_safe_with_cse_and_deferred_scheduling():
    def model():
        x = tw.choose(range(4), name="x")
        y = tw.choose(range(4), name="y")
        tw.require(x != 0)
        q1 = 12 // x
        q2 = 12 // x
        assert q1.nid == q2.nid
        tw.require(q1 + y >= 6)
        tw.require(q2 * y <= 18)
        return q1 + y

    # x in {1, 2, 3}, never divides by zero.
    expected = {}
    for x in (1, 2, 3):
        q = 12 // x
        for y in range(4):
            if q + y >= 6 and q * y <= 18:
                expected[q + y] = expected.get(q + y, 0) + 1
    total = sum(expected.values())
    assert tw.count(model) == total
    assert tw.dist(model, exact=True) == {k: Fraction(v, total) for k, v in expected.items()}


def test_table_domain_bits_validation_and_bit_propagation():
    def bad_both():
        x = tw.choose((0, 1))
        return tw.table(lambda v: v, x, domain_bits=1.0, domain_size=2)

    with pytest.raises(ValueError, match="at most one"):
        tw.trace(bad_both)

    for bad_bits in (-1.0, float("inf"), float("nan"), True, "2"):
        with pytest.raises(ValueError, match="domain_bits"):
            tw.trace(lambda b=bad_bits: tw.table(lambda v: v, tw.choose((0, 1)), domain_bits=b))

    for bad_size in (0, -3, 1.5, True):
        with pytest.raises(ValueError, match="domain_size"):
            tw.trace(lambda s=bad_size: tw.table(lambda v: v, tw.choose((0, 1)), domain_size=s))

    def bit_ops_model():
        x = tw.choose(range(16), name="x")
        y = tw.choose(range(16), name="y")
        s = x + y  # range 0..30 -> log2(31) ~= 4.95 bits
        m = s % 5  # range 0..4 -> log2(5) ~= 2.32 bits
        sb = tw.bits.sbox(x, tuple(reversed(range(16))), name="sb")  # 4 bits
        low = sb & 1  # range 0..1 -> 1 bit (even though sb is CALL!)
        hi = tw.table(lambda a, b: (a, b), x, y, domain_size=100, name="bounded_tbl")
        capped = tw.table(lambda v: v, low, domain_bits=10.0, name="input_capped_tbl")
        return (s, m, sb, low, hi, capped)

    prog = tw.trace(bit_ops_model)
    bits = _estimate_all_node_bits(prog.nodes)
    by_name = {n.name: n.nid for n in prog.nodes if n.name}
    assert bits[by_name["sb"]] == pytest.approx(4.0)
    assert bits[by_name["bounded_tbl"]] == pytest.approx(math.log2(100))
    # Even with domain_bits=10.0, a table taking a 1-bit input has at most 1 bit of output!
    assert bits[by_name["input_capped_tbl"]] == pytest.approx(1.0)
    # `s = x + y` has log2(31) bits; `m = s % 5` has log2(5) bits.
    add_nids = [n.nid for n in prog.nodes if n.op == "ADD"]
    mod_nids = [n.nid for n in prog.nodes if n.op == "MOD"]
    band_nids = [n.nid for n in prog.nodes if n.op == "BAND"]
    assert bits[add_nids[0]] == pytest.approx(math.log2(31))
    assert bits[mod_nids[0]] == pytest.approx(math.log2(5))
    assert bits[band_nids[0]] == pytest.approx(1.0)


def test_graph_connectivity_and_regex_report_realistic_cut_bits():
    # 10x10 grid has a 10+ vertex active frontier -> Bell(10+) >> 2^15 states,
    # NOT the old hardcoded 2.0 bits per table node (5.0 bits total)!
    edges = []
    rows, cols = 10, 10
    for c in range(cols):
        for r in range(rows - 1):
            edges.append(((r, c), (r + 1, c)))
        if c + 1 < cols:
            for r in range(rows):
                edges.append(((r, c), (r, c + 1)))

    def grid10():
        active = tw.graph.edge_choices(edges)
        tw.graph.require_connected(edges, active, src=(0, 0), dst=(rows - 1, cols - 1))

    p = tw.plan(grid10, keep_output=False)
    assert p.peak_cut_bits > 25.0
    assert "Warning:" in tw.explain(grid10, query="count")

    # Aho-Corasick DFA over 16-state motif set should estimate ~4 bits per state, not 2.0.
    def dna_ac():
        seq = [tw.choose("ACGT", name=f"c{i}") for i in range(12)]
        tw.regex.require_forbid_any(seq, ["ACGTAC", "GCTAGC", "TTAA", "CCGG"], "ACGT")

    p_ac = tw.plan(dna_ac, keep_output=False)
    assert p_ac.peak_cut_bits > 4.0


@pytest.mark.parametrize("seed", range(30))
def test_random_3sat_and_bit_ops_match_exhaustive_reference(seed):
    from tests.test_reference import _check_queries

    def model():
        rng = random.Random(seed)
        n = 4
        xs = tw.bits.bits(n, prefix="x")
        for _ in range(rng.randint(3, 6)):
            vs = rng.sample(range(n), 3)
            lits = [(1 - xs[v]) if rng.randrange(2) else xs[v] for v in vs]
            tw.require((lits[0] + lits[1] + lits[2]) != 0)
        # Also include shared bit-shifts / masks and duplicated pure subexpressions
        packed = tw.bits.to_int(xs)
        b1 = (packed >> 1) & 1
        b2 = (packed >> 1) & 1
        assert b1.nid == b2.nid
        if rng.randrange(2):
            tw.weight(1 + b1 + (1 - xs[0]))
        return packed + b2

    _check_queries(tw.trace(model))
