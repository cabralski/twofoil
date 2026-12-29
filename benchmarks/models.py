"""Standard, reference, and `hard/` brickwall benchmark model builders for twofoil."""

from __future__ import annotations

import importlib.util
import math
import operator
import random
import sys
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from pathlib import Path
from typing import Any, Callable

import twofoil as tw

REPO_ROOT = Path(__file__).resolve().parent.parent
HARD_DIR = REPO_ROOT / "hard"


def _load_hard_module(filename: str):
    path = HARD_DIR / filename
    spec = importlib.util.spec_from_file_location(f"_twofoil_hard_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@dataclass(frozen=True)
class BenchmarkCase:
    """Single reproducible benchmark specification."""

    name: str
    group: str  # "examples" | "hard_scale" | "hard_brickwall" | "approx" | "circuit"
    query: str  # "count" | "prob" | "dist" | "marginals" | "gf" | "leakage"
    description: str
    builder: Callable[[], Callable[[], Any]]
    exact: bool = True
    backend: str = "auto"
    expected_answer: Any = None
    # Optional structured metadata for external solver adapters
    sat_clauses: tuple[int, list[tuple[tuple[int, bool], tuple[int, bool], tuple[int, bool]]]] | None = None
    nonogram_clues: tuple[list[list[int]], list[list[int]]] | None = None


# ---------------------------------------------------------------------------
# Standard Example Models
# ---------------------------------------------------------------------------


def make_nonogram_10x6():
    row_clues = [[2], [4], [4], [2, 2], [6], [6], [4], [1, 1], [2, 2], [1, 1]]
    col_clues = [[3, 2], [8], [3, 3], [3, 3], [8], [3, 2]]

    def nonogram_10x6():
        g = tw.grid.make_grid(10, 6, (0, 1))
        for r, clue in enumerate(row_clues):
            tw.grid.require_runs(tw.grid.row(g, r), clue)
        for c, clue in enumerate(col_clues):
            tw.grid.require_runs(tw.grid.col(g, c), clue)
        return g

    return nonogram_10x6, (row_clues, col_clues)


def make_minesweeper_4x5():
    rows, cols = 4, 5
    true_mines = {(0, 2), (1, 4), (2, 2), (3, 0), (3, 4)}
    revealed = {
        (0, 0), (0, 1),
        (1, 0), (1, 1), (1, 2), (1, 3),
        (2, 0), (2, 1),
        (3, 2),
    }
    clues = {
        (r, c): sum((nr, nc) in true_mines for nr, nc in tw.grid.neighbors8(rows, cols, r, c))
        for (r, c) in revealed
    }
    total_mines = len(true_mines)

    def minesweeper_4x5():
        g = tw.grid.make_grid(rows, cols, (0, 1))
        for (r, c), num in clues.items():
            tw.require(g[r][c] == 0)
            nbrs = [g[nr][nc] for nr, nc in tw.grid.neighbors8(rows, cols, r, c)]
            tw.require(tw.grid.sum_expr(nbrs) == num)
        all_cells = [g[r][c] for r in range(rows) for c in range(cols)]
        tw.require(tw.grid.sum_expr(all_cells) == total_mines)

    return minesweeper_4x5


def make_dna_construct_48():
    alphabet = ("A", "C", "G", "T")
    forbidden = ("GAATTC", "GGATCC", "AAGCTT", "AAAA", "TTTT", "CCCC", "GGGG")

    def dna_construct_48():
        seq = [tw.choose(alphabet, name=f"nt_{i}") for i in range(48)]
        tw.regex.require_matches(seq, "ATG[ACGT]+(TAA|TAG|TGA)", alphabet)
        tw.regex.require_forbid_any(seq, forbidden, alphabet)
        gc = 0
        for idx, base in enumerate(seq):
            rem = 47 - idx
            gc = gc + tw.where((base == "G") | (base == "C"), 1, 0)
            tw.require(gc <= 24)
            tw.require(gc + rem >= 24)
        tw.require(gc == 24)

    return dna_construct_48


def make_motzkin_30():
    def motzkin_30():
        h = 0
        for idx in range(30):
            rem = 29 - idx
            step = tw.choose((-1, 0, 1))
            h = h + step
            tw.require(h >= 0)
            tw.require(h <= rem)
        tw.require(h == 0)

    return motzkin_30


def make_dyck_40_narayana():
    def dyck_40_narayana():
        p = tw.symbol("p")
        h = 0
        prev_up = 0
        for _ in range(40):
            step = tw.choose((-1, 1))
            h = h + step
            tw.require(h >= 0)
            tw.require(h <= 20)
            is_peak = (prev_up == 1) & (step == -1)
            with tw.when(is_peak):
                tw.weight(p)
            prev_up = tw.where(step == 1, 1, 0)
        tw.require(h == 0)

    return dyck_40_narayana


def make_ising_grid(rows: int = 4, cols: int = 4, *, beta: float = 0.4, field: float = 0.15):
    """2D ferromagnetic Ising partition function with exact integer-scaled rational weights."""
    w_same = Fraction(round(1000 * math.exp(beta)), 1000)
    w_diff = Fraction(round(1000 * math.exp(-beta)), 1000)
    w_up = Fraction(round(1000 * math.exp(field)), 1000)
    w_dn = Fraction(round(1000 * math.exp(-field)), 1000)

    def ising():
        g = [[tw.choose((-1, 1), name=f"s_{r}_{c}") for c in range(cols)] for r in range(rows)]
        for r in range(rows):
            for c in range(cols):
                tw.weight(tw.where(g[r][c] == 1, w_up, w_dn))
                if c + 1 < cols:
                    tw.weight(tw.where(g[r][c] == g[r][c + 1], w_same, w_diff))
                if r + 1 < rows:
                    tw.weight(tw.where(g[r][c] == g[r + 1][c], w_same, w_diff))
        return g[0][0] + g[rows - 1][cols - 1]

    ising.__name__ = f"ising_{rows}x{cols}"
    return ising


def make_grid_reliability(rows: int = 4, cols: int = 6):
    edges: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for c in range(cols):
        for r in range(rows - 1):
            edges.append(((r, c), (r + 1, c)))
        if c + 1 < cols:
            for r in range(rows):
                edges.append(((r, c), (r, c + 1)))
    src, dst = (0, 0), (rows - 1, cols - 1)
    probs: dict[tuple[tuple[int, int], tuple[int, int]], Fraction] = {}
    for e in edges:
        (r1, c1), (r2, c2) = e
        is_border = (r1 == r2 and r1 in (0, rows - 1)) or (c1 == c2 and c1 in (0, cols - 1))
        probs[e] = Fraction(9, 10) if is_border else Fraction(4, 5)

    def grid_rel():
        active = tw.graph.edge_choices(edges, probs=probs)
        tw.graph.require_connected(edges, active, src=src, dst=dst)

    grid_rel.__name__ = f"grid_reliability_{rows}x{cols}"
    return grid_rel


def make_spanning_tree_grid(rows: int = 10, cols: int = 10):
    edges: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                edges.append(((r, c), (r, c + 1)))
            if r + 1 < rows:
                edges.append(((r, c), (r + 1, c)))

    def spanning_tree():
        active = {e: tw.choose((0, 1), name=f"e_{i}") for i, e in enumerate(edges)}
        tw.graph.require_spanning_tree(edges, active)

    spanning_tree.__name__ = f"spanning_tree_{rows}x{cols}"
    return spanning_tree


def make_side_channel_leakage(n_bits: int = 8, bias: Fraction = Fraction(3, 4)):
    def masked_leak():
        s_bits = [tw.choose((0, 1), name=f"s_{i}") for i in range(n_bits)]
        m_bits = [tw.flip(bias, name=f"m_{i}") for i in range(n_bits)]
        masked_hw = tw.grid.sum_expr([sb ^ mb for sb, mb in zip(s_bits, m_bits)])
        secret_int = tw.bits.to_int(s_bits)
        return (secret_int, masked_hw)

    masked_leak.__name__ = f"side_channel_{n_bits}bit"
    return masked_leak


def make_hard_nonogram(size: int):
    mod = _load_hard_module("01_nonogram_25x25.py")
    row_clues, col_clues, _ = mod.make_nonogram_clues(size)
    return mod.build_model(size), (row_clues, col_clues)


def make_hard_3sat(n_vars: int, *, planted: bool = True, seed: int = 2026):
    mod = _load_hard_module("02_random_3sat_100.py")
    clauses, _ = mod.generate_random_3sat(n_vars, 4.26, seed=seed, planted=planted)
    return mod.build_model(n_vars, 4.26, seed=seed, planted=planted), clauses


def make_hard_cipher(rounds: int, mode: str = "preimage"):
    mod = _load_hard_module("03_cipher_64bit.py")
    return mod.build_model(rounds=rounds, mode=mode)


def make_hard_grid_reliability(rows: int, cols: int):
    mod = _load_hard_module("04_grid_reliability_15x15.py")
    return mod.build_model(rows=rows, cols=cols)


def get_standard_benchmarks() -> list[BenchmarkCase]:
    nono_fn, nono_clues = make_nonogram_10x6()
    sat16_fn, sat16_clauses = make_hard_3sat(16, planted=True)
    return [
        BenchmarkCase(
            name="nonogram_10x6",
            group="examples",
            query="count",
            description="10x6 Rocket Nonogram (60 binary cells, 2^60 raw grids)",
            builder=lambda: nono_fn,
            expected_answer=1,
            nonogram_clues=nono_clues,
        ),
        BenchmarkCase(
            name="minesweeper_4x5_marginals",
            group="examples",
            query="marginals",
            description="4x5 Minesweeper endgame oracle (exact posteriors for all cells)",
            builder=make_minesweeper_4x5,
        ),
        BenchmarkCase(
            name="dna_construct_48",
            group="examples",
            query="count",
            description="48-bp constrained DNA design (Aho-Corasick DFA + exact 50% GC)",
            builder=make_dna_construct_48,
        ),
        BenchmarkCase(
            name="motzkin_30",
            group="examples",
            query="count",
            description="Length-30 Motzkin paths (3^30 raw paths)",
            builder=make_motzkin_30,
            expected_answer=1_697_385_471_211,
        ),
        BenchmarkCase(
            name="dyck_40_narayana",
            group="examples",
            query="gf",
            description="Length-40 Dyck paths Narayana generating function (2^40 paths)",
            builder=make_dyck_40_narayana,
        ),
        BenchmarkCase(
            name="ising_4x4",
            group="examples",
            query="prob",
            description="4x4 2D Ising grid partition function (16 spins, exact Fraction)",
            builder=lambda: make_ising_grid(4, 4),
        ),
        BenchmarkCase(
            name="grid_reliability_4x6",
            group="examples",
            query="prob",
            description="4x6 grid s-t network reliability (38 links, 2^38 states)",
            builder=lambda: make_grid_reliability(4, 6),
        ),
        BenchmarkCase(
            name="spanning_tree_10x10",
            group="examples",
            query="count",
            description="10x10 grid exact spanning-tree count (Kirchhoff Matrix-Tree)",
            builder=lambda: make_spanning_tree_grid(10, 10),
        ),
        BenchmarkCase(
            name="side_channel_leakage_8bit",
            group="examples",
            query="leakage",
            description="8-bit biased Boolean masking Shannon & min-entropy leakage",
            builder=lambda: make_side_channel_leakage(8),
        ),
        BenchmarkCase(
            name="3sat_16_planted",
            group="hard_scale",
            query="count",
            description="16-variable planted random 3-SAT at alpha=4.26 (68 clauses)",
            builder=lambda: sat16_fn,
            sat_clauses=(16, sat16_clauses),
        ),
    ]


def get_hard_brickwalls() -> list[BenchmarkCase]:
    nono25_fn, nono25_clues = make_hard_nonogram(25)
    sat100_fn, sat100_clauses = make_hard_3sat(100, planted=False)
    return [
        BenchmarkCase(
            name="hard_01_nonogram_25x25",
            group="hard_brickwall",
            query="count",
            description="25x25 multi-run Nonogram (625 cells, 2^625 raw boards)",
            builder=lambda: nono25_fn,
            nonogram_clues=nono25_clues,
        ),
        BenchmarkCase(
            name="hard_02_random_3sat_100",
            group="hard_brickwall",
            query="count",
            description="100-var random 3-SAT at alpha=4.26 (426 clauses, expander hypergraph)",
            builder=lambda: sat100_fn,
            sat_clauses=(100, sat100_clauses),
        ),
        BenchmarkCase(
            name="hard_03_cipher_64bit_r16",
            group="hard_brickwall",
            query="count",
            description="64-bit PRESENT-16 SPN cipher preimage (2^64 plaintexts)",
            builder=lambda: make_hard_cipher(16, "preimage"),
        ),
        BenchmarkCase(
            name="hard_04_grid_reliability_15x15",
            group="hard_brickwall",
            query="prob",
            description="15x15 grid s-t network reliability (225 nodes, 420 links, C_15 planar partitions)",
            builder=lambda: make_hard_grid_reliability(15, 15),
        ),
    ]


# ---------------------------------------------------------------------------
# Independent Exhaustive Reference Evaluator (for exact agreement verification)
# ---------------------------------------------------------------------------

_REF_OPS = {
    "ADD": operator.add,
    "SUB": operator.sub,
    "MUL": operator.mul,
    "MOD": operator.mod,
    "XOR": operator.xor,
    "BOR": operator.or_,
    "BAND": operator.and_,
    "LSHIFT": operator.lshift,
    "RSHIFT": operator.rshift,
    "EQ": operator.eq,
    "NE": operator.ne,
    "LE": operator.le,
    "LT": operator.lt,
    "GE": operator.ge,
    "GT": operator.gt,
    "LNOT": operator.not_,
    "LAND": lambda a, b: bool(a) and bool(b),
    "LOR": lambda a, b: bool(a) or bool(b),
    "WHERE": lambda cond, a, b: a if cond else b,
    "TUPLE": lambda *items: items,
}


def reference_enumerate(prog: tw.TracedProgram) -> tuple[Fraction, Fraction, dict[Any, Fraction]]:
    """Independent exhaustive interpreter returning `(total_mass, prob, output_dist)`."""
    choices = [n for n in prog.nodes if n.op == "CHOOSE"]
    branches = []
    prior = Fraction(1)
    for node in choices:
        dom, wts = node.data
        if wts is None:
            fwts = tuple(Fraction(1) for _ in dom)
        else:
            fwts = tuple(Fraction(str(w)) if isinstance(w, float) else Fraction(w) for w in wts)
        prior *= sum(fwts, Fraction(0))
        branches.append(tuple(zip(dom, fwts)))

    total = Fraction(0)
    outputs: dict[Any, Fraction] = {}
    for path in product(*branches):
        mass = Fraction(1)
        for _, w in path:
            mass *= w
        if mass == 0:
            continue
        env = {node.nid: val for node, (val, _) in zip(choices, path)}
        for node in prog.nodes:
            if node.op == "CONST":
                env[node.nid] = node.data
            elif node.op != "CHOOSE":
                env[node.nid] = _REF_OPS[node.op](*(env[a] for a in node.args))
        if not all(env[r] for r in prog.requires):
            continue
        for wn in prog.weights:
            wval = env[wn]
            mass *= Fraction(str(wval)) if isinstance(wval, float) else Fraction(wval)
        if mass != 0:
            total += mass
            if prog.output_nid is not None:
                oval = env[prog.output_nid]
                outputs[oval] = outputs.get(oval, Fraction(0)) + mass

    prob = total / prior if prior != 0 else Fraction(0)
    dist = {k: v / total for k, v in outputs.items()} if total != 0 else {}
    return total, prob, dist
