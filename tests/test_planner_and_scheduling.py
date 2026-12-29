"""Tests for Section 1.3: scalable ordering, multi-start planning, CSE, JIT scheduling & bit bounds."""

from __future__ import annotations

import math
import random
from fractions import Fraction

import pytest

import twofoil as tw
from twofoil.compiler import _estimate_all_node_bits, _simulate_peak_live, compile_program
from twofoil.engine import ExecutionStats, run_forward
from twofoil.geometry import (
    _cut_profile,
    embed_hypergraph_2d,
    gaussian_sweep_orders,
    geometric_sweep_order,
    greedy_frontier_order,
    log2_sum_exp2,
    min_fill_order,
)
from twofoil.ir import Node
from twofoil.semirings import ProbabilitySemiring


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


def test_log2_sum_exp2_and_work_aware_cost_tie_breaking():
    assert log2_sum_exp2([]) == 0.0
    assert log2_sum_exp2([7.5]) == pytest.approx(7.5)
    assert log2_sum_exp2([4.0, 4.0, 4.0, 4.0]) == pytest.approx(6.0)
    # Numerically stable for huge exponents and wide dynamic ranges
    assert log2_sum_exp2([10_000.0, 10_000.0]) == pytest.approx(10_001.0)
    assert log2_sum_exp2([0.0, 5_000.0]) == pytest.approx(5_000.0)

    # Construct two schedules with IDENTICAL peak_cut_bits = 10.0:
    # - sched_a hits peak 10 twice (step bits: 10, 10, 1, 1 -> work = log2(2052) ~= 11.003, rent = 22)
    # - sched_b hits peak 10 once and 8 three times (work = log2(1792) ~= 10.807, rent = 34)
    # The work-aware objective MUST prefer sched_b despite its higher linear bit-rent!
    nodes = [
        Node(0, "CHOOSE", (), (range(1 << 10), None), "big"),
        Node(1, "OP", (0,), None, "use0"),
        Node(2, "CHOOSE", (), (range(1 << 8), None), "med"),
        Node(3, "CHOOSE", (), (range(2), None), "tiny"),
        Node(4, "OP", (2,), None, "u2a"),
        Node(5, "OP", (2,), None, "u2b"),
        Node(6, "OP", (3,), None, "u3a"),
    ]
    node_bits = {0: 10.0, 1: 0.0, 2: 8.0, 3: 1.0, 4: 0.0, 5: 0.0, 6: 0.0}
    sched_a = [("CHOOSE", 0), ("OP", 1), ("CHOOSE", 3), ("OP", 6)]
    sched_b = [("CHOOSE", 0), ("CHOOSE", 2), ("OP", 4), ("OP", 5)]

    score_a = _simulate_peak_live(sched_a, nodes, None, node_bits=node_bits)
    score_b = _simulate_peak_live(sched_b, nodes, None, node_bits=node_bits)
    assert score_a[0] == pytest.approx(10.0)
    assert score_b[0] == pytest.approx(10.0)
    assert score_a[2] < score_b[2]  # sched_a has lower linear rent (22 < 34)
    assert score_b[1] < score_a[1]  # sched_b has lower exponential work (10.81 < 11.00)
    assert score_b < score_a

    # _cut_profile also returns (peak, work, rent)
    edges = [((0, 1), 2.0), ((1, 2), 3.0), ((2, 3), 2.0)]
    peak, work, rent = _cut_profile((0, 1, 2, 3), edges)
    assert peak == pytest.approx(3.0)
    assert work == pytest.approx(log2_sum_exp2([2.0, 3.0, 2.0]))
    assert rent == pytest.approx(7.0)


def test_plan_and_explain_expose_work_cost_and_candidate_planners():
    n = 18
    rng = random.Random(11)
    perm = list(range(n))
    rng.shuffle(perm)

    def scrambled_chain():
        xs = [tw.choose((0, 1), name=f"x{i}") for i in range(n)]
        for i in range(n - 1):
            tw.require(xs[perm[i]] + xs[perm[i + 1]] <= 1)

    p = tw.plan(scrambled_chain, keep_output=False)
    assert p.planning_time_s >= 0.0
    assert p.total_work_bits >= p.peak_cut_bits
    assert p.total_bit_rent >= p.peak_cut_bits
    assert len(p.candidate_plans) >= 2
    selected = [c for c in p.candidate_plans if c.selected]
    assert len(selected) == 1
    assert selected[0].name == p.selected_planner
    # Candidate list is sorted by (peak_cut_bits, total_work_bits, total_bit_rent)
    keys = [(c.peak_cut_bits, c.total_work_bits, c.total_bit_rent) for c in p.candidate_plans]
    assert keys == sorted(keys)
    assert selected[0].peak_cut_bits == keys[0][0]
    assert selected[0].total_work_bits == keys[0][1]

    plan_text = p.summary()
    assert "work " in plan_text
    assert "candidate planners" in plan_text
    assert f"* {p.selected_planner}:" in plan_text
    assert "candidate planners" not in p.summary(compare_planners=False)

    # Treewidth-1 chain uses forest contraction for prob() too
    assert "treewidth 1" in tw.explain(scrambled_chain, query="prob")

    # Add one closing cycle edge so prob() uses frontier DP and exposes candidate planners
    def scrambled_cycle():
        xs = [tw.choose((0, 1), name=f"x{i}") for i in range(n)]
        for i in range(n):
            tw.require(xs[perm[i]] + xs[perm[(i + 1) % n]] <= 1)

    exp_text = tw.explain(scrambled_cycle, query="prob")
    assert "total work" in exp_text
    assert "Planner:" in exp_text
    assert "Candidate planners" in exp_text
    assert "Candidate planners" not in tw.explain(scrambled_cycle, query="prob", compare_planners=False)


def test_execution_stats_across_queries_and_backends():
    def dice_sum():
        total = 0
        for i in range(5):
            total = total + tw.choose(range(1, 5 + i), name=f"d{i}")
        tw.require(total >= 10)
        return total

    # count (CRT and ExactInt and mod)
    c_plain = tw.count(dice_sum)
    c_val, c_stats = tw.count(dice_sum, return_stats=True)
    assert c_val == c_plain
    assert isinstance(c_stats, ExecutionStats)
    assert c_stats.query == "count"
    assert c_stats.planning_time_s >= 0.0
    assert c_stats.execution_time_s >= 0.0
    assert c_stats.peak_frontier_states >= 1
    assert c_stats.total_expanded_states >= c_stats.total_merged_states > 0
    assert "Twofoil Stats:" in str(c_stats)

    c_nocrt, st_nocrt = tw.count(dice_sum, use_crt=False, return_stats=True)
    assert c_nocrt == c_plain and st_nocrt.backend == "exact_int_dp"

    c_mod, st_mod = tw.count(dice_sum, mod=17, return_stats=True)
    assert c_mod == c_plain % 17 and st_mod.peak_frontier_states >= 1

    # prob, dist, joint, marginals, sample, minimize, maximize
    p_val, p_stats = tw.prob(dice_sum, exact=True, return_stats=True)
    assert p_val == tw.prob(dice_sum, exact=True)
    assert p_stats.query == "prob" and p_stats.total_merged_states > 0

    d_val, d_stats = tw.dist(dice_sum, exact=True, return_stats=True)
    assert d_val == tw.dist(dice_sum, exact=True)
    assert d_stats.query == "dist" and d_stats.total_merged_states > 0

    j_val, j_stats = tw.joint(dice_sum, ["d0", "d1"], exact=True, return_stats=True)
    assert j_val == tw.joint(dice_sum, ["d0", "d1"], exact=True)
    assert j_stats.peak_frontier_states >= 1

    m_val, m_stats = tw.marginals(dice_sum, exact=True, return_stats=True)
    assert m_val == tw.marginals(dice_sum, exact=True)
    assert m_stats.backend == "forward_backward" and m_stats.total_merged_states > 0

    s_val, s_stats = tw.sample(dice_sum, n=3, seed=0, return_stats=True)
    assert s_val == tw.sample(dice_sum, n=3, seed=0)
    assert s_stats.query == "sample" and s_stats.peak_frontier_states >= 1

    s0, s0_stats = tw.sample(dice_sum, n=0, return_stats=True)
    assert s0 == [] and s0_stats.peak_frontier_states == 0

    mn_val, mn_stats = tw.minimize(dice_sum, return_stats=True)
    assert mn_val == tw.minimize(dice_sum) and mn_stats.query == "minimize"
    mx_val, mx_stats = tw.maximize(dice_sum, return_stats=True)
    assert mx_val == tw.maximize(dice_sum) and mx_stats.query == "maximize"

    # Forest backend stats
    def forest_chain():
        xs = [tw.choose((0, 1), name=f"x{i}") for i in range(6)]
        for i in range(5):
            tw.require(xs[i] + xs[i + 1] <= 1)

    fc, f_stats = tw.count(forest_chain, return_stats=True)
    assert fc == _fib(8)
    assert f_stats.backend == "forest"
    assert f_stats.peak_frontier_states >= 1

    # Repeated-blocks backend stats
    def walk():
        h = 0
        for _ in range(8):
            h = h + tw.choose((-1, 1))
            tw.require(h >= 0)
        tw.require(h == 0)

    wc, w_stats = tw.count(walk, return_stats=True)
    assert wc == 14  # Catalan C_4
    assert w_stats.backend == "repeated_blocks"
    assert w_stats.total_merged_states > 0

    # NTT fastpath stats
    def ten_coins():
        s = 0
        for _ in range(10):
            s = s + tw.choose((0, 1))
        return s

    ntt_d, ntt_stats = tw.dist(ten_coins, exact=True, return_stats=True)
    assert ntt_d[5] == Fraction(252, 1024)
    assert ntt_stats.backend == "ntt_fastpath"

    # Generating function stats
    def dyck():
        u = tw.symbol("u")
        h = 0
        for _ in range(6):
            st = tw.choose((-1, 1))
            h = h + st
            tw.require(h >= 0)
            with tw.when(st == 1):
                tw.weight(u)
        tw.require(h == 0)

    g_val, g_stats = tw.gf(dyck, return_stats=True)
    assert g_val == tw.gf(dyck)
    assert g_stats.query == "gf" and g_stats.total_merged_states > 0

    # Best / expectimax stats
    def game():
        x = tw.choose((1, 5), name="x")
        d = tw.decide((0, 1), mode="max", name="d")
        y = tw.choose((0, 4), name="y")
        return d * (y - x)

    b_val, b_stats = tw.best(game, return_stats=True)
    assert b_val == tw.best(game)
    assert b_stats.query == "best" and b_stats.peak_frontier_states >= 1

    # Bypass factoring reduces total_expanded_states in run_forward
    def bypass_model():
        secret = tw.choose(range(20), name="secret")
        acc = 0
        for _ in range(5):
            acc = acc + tw.choose((0, 1))
        return (secret, acc)

    b_plan = compile_program(tw.trace(bypass_model), keep_output=True, use_geometric_planner=False)
    res_on, st_on = run_forward(b_plan, ProbabilitySemiring(), use_bypass_wires=True, return_stats=True)
    res_off, st_off = run_forward(b_plan, ProbabilitySemiring(), use_bypass_wires=False, return_stats=True)
    assert res_on == res_off
    assert st_on.backend == "bypass_dp"
    assert st_off.backend == "frontier_dp"
    assert st_on.total_expanded_states < st_off.total_expanded_states


def test_gaussian_sweep_orders_basic():
    nodes = list(range(20))
    edges = [((i, i + 1), 1.0) for i in range(19)]
    orders = gaussian_sweep_orders(nodes, edges, trials=16, radius=3, seed=0)
    assert len(orders) >= 2
    assert all(sorted(o) == nodes for o in orders)
    best_peak = min(_cut_profile(o, edges)[0] for o in orders)
    assert best_peak <= 2.0 + 1e-9

    with pytest.raises(ValueError, match="trials"):
        gaussian_sweep_orders(nodes, edges, trials=0)
    with pytest.raises(ValueError, match="radius"):
        gaussian_sweep_orders(nodes, edges, radius=0)


def _naive_frontier_widths(edges, terminals=()):
    term_set = set(terminals or ())
    last_touch = {}
    for idx, (u, v) in enumerate(edges):
        last_touch[u] = idx
        last_touch[v] = idx
    seen = set()
    widths = []
    for idx, (u, v) in enumerate(edges):
        seen.add(u)
        seen.add(v)
        active = [x for x in seen if x in term_set or last_touch[x] > idx]
        widths.append(len(active))
    return tuple(widths)


def test_graph_score_edge_order_and_planners():
    rows, cols = 4, 6
    col_edges = []
    for c in range(cols):
        for r in range(rows - 1):
            col_edges.append(((r, c), (r + 1, c)))
        if c + 1 < cols:
            for r in range(rows):
                col_edges.append(((r, c), (r, c + 1)))
    src, dst = (0, 0), (rows - 1, cols - 1)

    rng = random.Random(42)
    shuffled = list(col_edges)
    rng.shuffle(shuffled)

    # Exact scorer matches naive reference step-for-step
    sc_col = tw.graph.score_edge_order(col_edges, terminals=(src, dst))
    sc_shuf = tw.graph.score_edge_order(shuffled, terminals=(src, dst))
    assert sc_col.frontier_widths == _naive_frontier_widths(col_edges, (src, dst))
    assert sc_shuf.frontier_widths == _naive_frontier_widths(shuffled, (src, dst))
    assert sc_col.peak_active_vertices == 5
    assert sc_shuf.peak_active_vertices >= 18

    # Every planner preserves exact edge multiset & orientation, and reduces frontier width
    for planner in ("greedy", "geometric", "gaussian", "refine", "auto"):
        ordered = tw.graph.order_edges(shuffled, terminals=(src, dst), planner=planner, trials=32, seed=0)
        assert len(ordered) == len(shuffled)
        assert sorted(ordered) == sorted(shuffled)
        sc = tw.graph.score_edge_order(ordered, terminals=(src, dst))
        assert sc.frontier_widths == _naive_frontier_widths(ordered, (src, dst))
        assert sc.cost_key < sc_shuf.cost_key

    # Auto matches or beats hand-crafted column sweep on 4x6 grid!
    auto_edges = tw.graph.order_edges(shuffled, terminals=(src, dst), planner="auto", trials=64, seed=0)
    sc_auto = tw.graph.score_edge_order(auto_edges, terminals=(src, dst))
    assert sc_auto.peak_active_vertices <= sc_col.peak_active_vertices
    assert sc_auto.cost_key <= sc_col.cost_key

    # Deterministic given seed
    auto_edges_2 = tw.graph.order_edges(shuffled, terminals=(src, dst), planner="auto", trials=64, seed=0)
    assert auto_edges == auto_edges_2

    # Exact s-t reliability matches hand-crafted column sweep bit-for-bit!
    probs = {e: Fraction(4, 5) if idx % 2 == 0 else Fraction(9, 10) for idx, e in enumerate(col_edges)}

    def make_model(es):
        def model():
            active = tw.graph.edge_choices(es, probs=probs)
            tw.graph.require_connected(es, active, src=src, dst=dst)
        return model

    p_col = tw.prob(make_model(col_edges), exact=True)
    p_auto, st_auto = tw.prob(make_model(auto_edges), exact=True, return_stats=True)
    assert p_auto == p_col
    assert st_auto.peak_frontier_states <= 200

    # Validation and edge cases
    assert tw.graph.order_edges([], terminals=(0, 1)) == []
    assert tw.graph.order_edges([(0, 1)], terminals=(0, 1)) == [(0, 1)]
    assert tw.graph.order_edges(shuffled, terminals=(src, dst), planner="input") == shuffled
    assert tw.graph.score_edge_order([]).peak_active_vertices == 0

    # Disconnected components + parallel edges + self-loops + mixed types + no terminals
    weird = [("a", "b"), (1, 2), ("b", "c"), (1, 2), (2, 2), ("c", "a")]
    w_ord = tw.graph.order_edges(weird, terminals=None)
    assert sorted(w_ord, key=str) == sorted(weird, key=str)
    assert tw.graph.score_edge_order(w_ord).frontier_widths == _naive_frontier_widths(w_ord)

    with pytest.raises(ValueError, match="Unknown planner"):
        tw.graph.order_edges(shuffled, planner="bogus")
    with pytest.raises(ValueError, match="trials"):
        tw.graph.order_edges(shuffled, trials=0)


@pytest.mark.parametrize("seed", range(25))
def test_require_connected_and_order_edges_match_bruteforce(seed):
    rng = random.Random(seed)
    n_verts = rng.randint(2, 6)
    all_pairs = [(i, j) for i in range(n_verts) for j in range(i + 1, n_verts)]
    m = rng.randint(0, min(8, len(all_pairs)))
    edges = rng.sample(all_pairs, m)
    src = rng.randrange(n_verts)
    dst = rng.randrange(n_verts)
    probs = {e: Fraction(rng.randint(1, 4), 5) for e in edges}

    # Exact brute-force enumeration over all 2^m subgraphs
    expected = Fraction(0)
    for mask in range(1 << m):
        adj = {v: [] for v in range(n_verts)}
        w = Fraction(1)
        for bit, (u, v) in enumerate(edges):
            if (mask >> bit) & 1:
                adj[u].append(v)
                adj[v].append(u)
                w *= probs[(u, v)]
            else:
                w *= 1 - probs[(u, v)]
        seen = {src}
        stack = [src]
        while stack:
            cur = stack.pop()
            for nb in adj[cur]:
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        if dst in seen:
            expected += w

    for es in (edges, tw.graph.order_edges(edges, terminals=(src, dst), trials=16, seed=seed)):
        def prog(edge_seq=es):
            active = tw.graph.edge_choices(edge_seq, probs=probs)
            tw.graph.require_connected(edge_seq, active, src=src, dst=dst)

        assert tw.prob(prog, exact=True) == expected
