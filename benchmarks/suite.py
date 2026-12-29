"""Reproducible exact-DP regression benchmark suite for Twofoil.

Measures planning time, execution time (median of repeats), estimated cut width,
peak actual frontier states, expanded/merged state counts, and optional separate-
subprocess peak RSS across Twofoil's flagship discrete workloads.

Usage:
    .venv/bin/python -m benchmarks.suite --repeats 5
    .venv/bin/python -m benchmarks.suite --repeats 5 --measure-rss --json benchmarks/results.json
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import resource
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

import twofoil as tw


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    query: str  # "count" | "prob" | "dist" | "marginals" | "gf" | "leakage"
    builder: Callable[[], Callable[[], Any]]
    exact: bool = True
    expected: Any = None


@dataclass
class BenchmarkRecord:
    name: str
    query: str
    backend: str
    planning_ms: float
    execution_ms: float
    estimated_cut_bits: float | None
    peak_frontier_states: int
    expanded_states: int
    merged_states: int
    peak_rss_mib: float | None
    verified: bool | None


# ---------------------------------------------------------------------------
# Flagship Twofoil Workloads
# ---------------------------------------------------------------------------


def _nonogram_10x6():
    row_clues = [[2], [4], [4], [2, 2], [6], [6], [4], [1, 1], [2, 2], [1, 1]]
    col_clues = [[3, 2], [8], [3, 3], [3, 3], [8], [3, 2]]

    def nonogram_10x6():
        g = tw.grid.make_grid(10, 6, (0, 1))
        for r, clue in enumerate(row_clues):
            tw.grid.require_runs(tw.grid.row(g, r), clue)
        for c, clue in enumerate(col_clues):
            tw.grid.require_runs(tw.grid.col(g, c), clue)
        return g

    return nonogram_10x6


def _minesweeper_4x5():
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


def _dna_construct_48():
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


def _motzkin_30():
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


def _dyck_40_narayana():
    def dyck_40_narayana():
        p = tw.symbol("p")
        h = 0
        prev_up = 0
        for _ in range(40):
            step = tw.choose((-1, 1))
            h = h + step
            tw.require(h >= 0)
            tw.require(h <= 20)
            with tw.when((prev_up == 1) & (step == -1)):
                tw.weight(p)
            prev_up = tw.where(step == 1, 1, 0)
        tw.require(h == 0)

    return dyck_40_narayana


def _ising_4x4():
    w_same = Fraction(round(1000 * math.exp(0.4)), 1000)
    w_diff = Fraction(round(1000 * math.exp(-0.4)), 1000)
    w_up = Fraction(round(1000 * math.exp(0.15)), 1000)
    w_dn = Fraction(round(1000 * math.exp(-0.15)), 1000)

    def ising_4x4():
        g = [[tw.choose((-1, 1), name=f"s_{r}_{c}") for c in range(4)] for r in range(4)]
        for r in range(4):
            for c in range(4):
                tw.weight(tw.where(g[r][c] == 1, w_up, w_dn))
                if c + 1 < 4:
                    tw.weight(tw.where(g[r][c] == g[r][c + 1], w_same, w_diff))
                if r + 1 < 4:
                    tw.weight(tw.where(g[r][c] == g[r + 1][c], w_same, w_diff))
        return g[0][0] + g[3][3]

    return ising_4x4


def _grid_reliability_4x6():
    rows, cols = 4, 6
    edges = []
    for c in range(cols):
        for r in range(rows - 1):
            edges.append(((r, c), (r + 1, c)))
        if c + 1 < cols:
            for r in range(rows):
                edges.append(((r, c), (r, c + 1)))
    src, dst = (0, 0), (rows - 1, cols - 1)
    probs = {
        e: Fraction(9, 10)
        if (e[0][0] == e[1][0] and e[0][0] in (0, rows - 1))
        or (e[0][1] == e[1][1] and e[0][1] in (0, cols - 1))
        else Fraction(4, 5)
        for e in edges
    }

    def grid_reliability_4x6():
        active = tw.graph.edge_choices(edges, probs=probs)
        tw.graph.require_connected(edges, active, src=src, dst=dst)

    return grid_reliability_4x6


def _spanning_tree_10x10():
    edges = [
        ((r, c), (r, c + 1)) for r in range(10) for c in range(9)
    ] + [
        ((r, c), (r + 1, c)) for r in range(9) for c in range(10)
    ]

    def spanning_tree_10x10():
        active = {e: tw.choose((0, 1), name=f"e_{i}") for i, e in enumerate(edges)}
        tw.graph.require_spanning_tree(edges, active)

    return spanning_tree_10x10


def _side_channel_8bit():
    def side_channel_8bit():
        s_bits = [tw.choose((0, 1), name=f"s_{i}") for i in range(8)]
        m_bits = [tw.flip(Fraction(3, 4), name=f"m_{i}") for i in range(8)]
        masked_hw = tw.grid.sum_expr([sb ^ mb for sb, mb in zip(s_bits, m_bits)])
        return (tw.bits.to_int(s_bits), masked_hw)

    return side_channel_8bit


def _dice_25_conditioned():
    def dice_25_conditioned():
        total = sum(tw.iid(25, lambda: tw.die(6)))
        tw.require(total >= 100)
        return total

    return dice_25_conditioned


def get_benchmarks() -> list[BenchmarkCase]:
    return [
        BenchmarkCase("nonogram_10x6", "count", _nonogram_10x6, expected=1),
        BenchmarkCase("minesweeper_4x5_marginals", "marginals", _minesweeper_4x5),
        BenchmarkCase(
            "dna_construct_48",
            "count",
            _dna_construct_48,
            expected=3_998_997_089_064_606_781_656_616,
        ),
        BenchmarkCase("motzkin_30", "count", _motzkin_30, expected=1_697_385_471_211),
        BenchmarkCase("dyck_40_narayana", "gf", _dyck_40_narayana),
        BenchmarkCase("ising_4x4", "prob", _ising_4x4),
        BenchmarkCase("grid_reliability_4x6", "prob", _grid_reliability_4x6),
        BenchmarkCase("spanning_tree_10x10", "count", _spanning_tree_10x10),
        BenchmarkCase("side_channel_leakage_8bit", "leakage", _side_channel_8bit),
        BenchmarkCase("dice_25d6_ge_100", "dist", _dice_25_conditioned),
    ]


# ---------------------------------------------------------------------------
# Runner & Separate-Subprocess RSS Measurement
# ---------------------------------------------------------------------------


def _peak_rss_mib() -> float:
    if sys.platform == "linux":
        try:
            with open("/proc/self/status", encoding="ascii") as fh:
                for line in fh:
                    if line.startswith("VmHWM:"):
                        return int(line.split()[1]) / 1024.0
        except OSError:
            pass
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0


def _measure_rss_subprocess(case_name: str, timeout: float = 30.0) -> float | None:
    cmd = [sys.executable, "-m", "benchmarks.suite", "--_rss-case", case_name]
    try:
        out = subprocess.check_output(cmd, text=True, timeout=timeout, stderr=subprocess.DEVNULL)
        return float(out.strip().splitlines()[-1])
    except Exception:
        return None


def _run_once(case: BenchmarkCase):
    fn = case.builder()
    if case.query == "count":
        return tw.count(fn, return_stats=True)
    if case.query == "prob":
        return tw.prob(fn, exact=case.exact, return_stats=True)
    if case.query == "dist":
        return tw.dist(fn, exact=case.exact, return_stats=True)
    if case.query == "marginals":
        return tw.marginals(fn, exact=case.exact, return_stats=True)
    if case.query == "gf":
        return tw.gf(fn, return_stats=True)
    if case.query == "leakage":
        t0 = time.perf_counter()
        rep = tw.leakage(fn)
        dt = time.perf_counter() - t0
        return rep, tw.ExecutionStats(
            query="leakage",
            program_name=case.name,
            backend="frontier_dp",
            planning_time_s=0.0,
            execution_time_s=dt,
            peak_frontier_states=0,
            total_expanded_states=0,
            total_merged_states=0,
            num_steps=0,
        )
    raise ValueError(f"Unsupported query {case.query!r}")


def run_suite(*, repeats: int = 3, measure_rss: bool = False) -> list[BenchmarkRecord]:
    records: list[BenchmarkRecord] = []
    for case in get_benchmarks():
        fn = case.builder()
        try:
            pl = tw.plan(fn, keep_output=(case.query in ("dist", "leakage")))
            est_bits: float | None = round(pl.peak_cut_bits, 2)
        except Exception:
            est_bits = None

        plan_ms: list[float] = []
        exec_ms: list[float] = []
        last_ans: Any = None
        last_stats: tw.ExecutionStats | None = None
        for _ in range(repeats):
            ans, stats = _run_once(case)
            plan_ms.append(stats.planning_time_s * 1000.0)
            exec_ms.append(stats.execution_time_s * 1000.0)
            last_ans = ans
            last_stats = stats

        assert last_stats is not None
        verified = (last_ans == case.expected) if case.expected is not None else None
        rss_mib = _measure_rss_subprocess(case.name) if measure_rss else None
        records.append(
            BenchmarkRecord(
                name=case.name,
                query=case.query,
                backend=last_stats.backend,
                planning_ms=round(statistics.median(plan_ms), 2),
                execution_ms=round(statistics.median(exec_ms), 2),
                estimated_cut_bits=est_bits,
                peak_frontier_states=last_stats.peak_frontier_states,
                expanded_states=last_stats.total_expanded_states,
                merged_states=last_stats.total_merged_states,
                peak_rss_mib=round(rss_mib, 1) if rss_mib is not None else None,
                verified=verified,
            )
        )
    return records


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Twofoil exact-DP regression benchmark suite")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--measure-rss", action="store_true", help="Measure peak RSS in fresh subprocesses")
    parser.add_argument("--json", type=str, default=None, help="Write JSON report to path")
    parser.add_argument("--_rss-case", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args._rss_case is not None:
        by_name = {c.name: c for c in get_benchmarks()}
        _run_once(by_name[args._rss_case])
        print(f"{_peak_rss_mib():.4f}")
        return

    records = run_suite(repeats=args.repeats, measure_rss=args.measure_rss)
    print(f"Twofoil Benchmarks | Python {platform.python_version()} | {platform.system()} {platform.machine()}")
    print(
        f"{'Benchmark':<28} {'Backend':<18} {'Plan(ms)':>9} {'Exec(ms)':>9} "
        f"{'EstBits':>8} {'PeakStates':>11} {'Expanded':>11} {'Merged':>10} {'RSS(MiB)':>9} {'Check':>6}"
    )
    print("-" * 128)
    for r in records:
        est_s = f"{r.estimated_cut_bits:.1f}" if r.estimated_cut_bits is not None else "-"
        rss_s = f"{r.peak_rss_mib:.1f}" if r.peak_rss_mib is not None else "-"
        chk_s = "OK" if r.verified is True else ("FAIL" if r.verified is False else "-")
        print(
            f"{r.name:<28} {r.backend:<18} {r.planning_ms:>9.2f} {r.execution_ms:>9.2f} "
            f"{est_s:>8} {r.peak_frontier_states:>11,} {r.expanded_states:>11,} "
            f"{r.merged_states:>10,} {rss_s:>9} {chk_s:>6}"
        )

    if args.json:
        payload = {
            "python": platform.python_version(),
            "platform": f"{platform.system()} {platform.machine()}",
            "benchmarks": [asdict(r) for r in records],
        }
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nWrote JSON report to {out_path}")


if __name__ == "__main__":
    main()
