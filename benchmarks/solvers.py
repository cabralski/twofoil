"""Optional external solver adapters & standard format exporters (OR-Tools, SharpSAT-TD/d4, cotengra, Dice).

Every adapter checks cleanly whether the external library or CLI binary is
installed in the current environment and returns an honest `NOT_INSTALLED`
record when unavailable—never fabricating or extrapolating comparison numbers.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import twofoil as tw


@dataclass(frozen=True)
class ExternalSolverResult:
    """Single measurement from an external solver (or honest NOT_INSTALLED status)."""

    solver: str
    benchmark: str
    status: str  # "OK" | "NOT_INSTALLED" | "TIMEOUT" | "ERROR" | "UNSUPPORTED"
    time_ms: float | None = None
    answer: Any = None
    metric: str = ""
    notes: str = ""


def detect_external_solvers() -> dict[str, dict[str, Any]]:
    """Probe availability and version info for optional external solvers."""
    info: dict[str, dict[str, Any]] = {}

    for pkg, key in (("ortools", "ortools_cpsat"), ("cotengra", "cotengra")):
        found = importlib.util.find_spec(pkg) is not None
        ver = None
        if found:
            try:
                mod = __import__(pkg)
                ver = getattr(mod, "__version__", "installed")
            except Exception:
                ver = "installed"
        info[key] = {"available": found, "version": ver}

    for cli, key in (
        ("sharpSAT-TD", "sharpsat_td"),
        ("sharpsat-td", "sharpsat_td_alt"),
        ("d4", "d4"),
        ("dice", "dice"),
    ):
        path = shutil.which(cli)
        if key == "sharpsat_td_alt":
            if not info["sharpsat_td"]["available"] and path is not None:
                info["sharpsat_td"] = {"available": True, "path": path}
            continue
        info[key] = {"available": path is not None, "path": path}

    info["twofoil_native"] = tw.native_info()
    return info


# ---------------------------------------------------------------------------
# Standard Exporters: DIMACS CNF (#SAT / d4 / SharpSAT-TD) & Dice
# ---------------------------------------------------------------------------


def export_3sat_dimacs(
    n_vars: int,
    clauses: Sequence[tuple[tuple[int, bool], tuple[int, bool], tuple[int, bool]]],
) -> str:
    """Export a 3-SAT instance to standard DIMACS CNF format (1-indexed variables)."""
    lines = [f"p cnf {n_vars} {len(clauses)}"]
    for clause in clauses:
        lits = [f"-{v + 1}" if is_neg else f"{v + 1}" for v, is_neg in clause]
        lines.append(" ".join(lits) + " 0")
    return "\n".join(lines) + "\n"


def export_3sat_dice(
    n_vars: int,
    clauses: Sequence[tuple[tuple[int, bool], tuple[int, bool], tuple[int, bool]]],
) -> str:
    """Export a uniform Boolean 3-SAT model to `Dice` probabilistic programming syntax."""
    lines: list[str] = []
    for i in range(n_vars):
        lines.append(f"let x{i} = flip 0.5 in")
    for c_idx, clause in enumerate(clauses):
        parts = [f"!x{v}" if is_neg else f"x{v}" for v, is_neg in clause]
        lines.append(f"let _c{c_idx} = observe ({' || '.join(parts)}) in")
    lines.append("x0")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# External Solver Runners
# ---------------------------------------------------------------------------


def run_ortools_cpsat_3sat(
    name: str,
    n_vars: int,
    clauses: Sequence[tuple[tuple[int, bool], tuple[int, bool], tuple[int, bool]]],
    *,
    timeout: float = 10.0,
    count_solutions: bool = False,
) -> ExternalSolverResult:
    """Solve (or enumerate solutions of) a 3-SAT instance with Google OR-Tools CP-SAT."""
    if importlib.util.find_spec("ortools") is None:
        return ExternalSolverResult(
            solver="OR-Tools CP-SAT",
            benchmark=name,
            status="NOT_INSTALLED",
            notes="pip install ortools",
        )
    from ortools.sat.python import cp_model

    t0 = time.perf_counter()
    model = cp_model.CpModel()
    xs = [model.NewBoolVar(f"x_{i}") for i in range(n_vars)]
    for clause in clauses:
        lits = [xs[v].Not() if neg else xs[v] for v, neg in clause]
        model.AddBoolOr(lits)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = timeout

    if count_solutions:
        class _Counter(cp_model.CpSolverSolutionCallback):
            def __init__(self) -> None:
                super().__init__()
                self.count = 0

            def on_solution_callback(self) -> None:
                self.count += 1

        cb = _Counter()
        solver.parameters.enumerate_all_solutions = True
        status = solver.Solve(model, cb)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE, cp_model.INFEASIBLE):
            return ExternalSolverResult(
                solver="OR-Tools CP-SAT",
                benchmark=name,
                status="OK",
                time_ms=dt_ms,
                answer=cb.count,
                metric="exact solution count (enumeration)",
            )
        return ExternalSolverResult(
            solver="OR-Tools CP-SAT",
            benchmark=name,
            status="TIMEOUT",
            time_ms=dt_ms,
            notes=f"status={solver.StatusName(status)}",
        )

    status = solver.Solve(model)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return ExternalSolverResult(
            solver="OR-Tools CP-SAT",
            benchmark=name,
            status="OK",
            time_ms=dt_ms,
            answer="SAT",
            metric="single-solution feasibility",
        )
    if status == cp_model.INFEASIBLE:
        return ExternalSolverResult(
            solver="OR-Tools CP-SAT",
            benchmark=name,
            status="OK",
            time_ms=dt_ms,
            answer="UNSAT",
            metric="single-solution feasibility",
        )
    return ExternalSolverResult(
        solver="OR-Tools CP-SAT",
        benchmark=name,
        status="TIMEOUT",
        time_ms=dt_ms,
        notes=f"status={solver.StatusName(status)}",
    )


def run_sharpsat_or_d4(
    name: str,
    n_vars: int,
    clauses: Sequence[tuple[tuple[int, bool], tuple[int, bool], tuple[int, bool]]],
    *,
    solver_name: str = "d4",
    timeout: float = 10.0,
) -> ExternalSolverResult:
    """Run `d4` or `sharpSAT-TD` on a DIMACS CNF export of a 3-SAT instance."""
    candidates = ("d4",) if solver_name == "d4" else ("sharpSAT-TD", "sharpsat-td")
    binary = next((shutil.which(c) for c in candidates if shutil.which(c) is not None), None)
    if binary is None:
        return ExternalSolverResult(
            solver=solver_name,
            benchmark=name,
            status="NOT_INSTALLED",
            notes=f"install `{candidates[0]}` binary on PATH",
        )

    dimacs = export_3sat_dimacs(n_vars, clauses)
    with tempfile.NamedTemporaryFile("w", suffix=".cnf", delete=False, encoding="ascii") as fh:
        fh.write(dimacs)
        cnf_path = fh.name

    try:
        cmd = [binary, "-mc", cnf_path] if solver_name == "d4" else [binary, cnf_path]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        dt_ms = (time.perf_counter() - t0) * 1000.0
    except subprocess.TimeoutExpired:
        return ExternalSolverResult(
            solver=solver_name,
            benchmark=name,
            status="TIMEOUT",
            time_ms=timeout * 1000.0,
        )
    finally:
        try:
            os.unlink(cnf_path)
        except OSError:
            pass

    if proc.returncode != 0:
        return ExternalSolverResult(
            solver=solver_name,
            benchmark=name,
            status="ERROR",
            time_ms=dt_ms,
            notes=(proc.stderr or proc.stdout).strip().splitlines()[-1] if (proc.stderr or proc.stdout) else f"rc={proc.returncode}",
        )

    # Parse standard MCC/d4/sharpSAT output (`s <int>` or `c s exact arb int <int>`)
    ans: int | None = None
    for line in proc.stdout.splitlines():
        m = re.match(r"^(?:c\s+s\s+exact\s+\S+\s+\S+\s+|s\s+)(\d+)\s*$", line.strip())
        if m:
            ans = int(m.group(1))
    return ExternalSolverResult(
        solver=solver_name,
        benchmark=name,
        status="OK",
        time_ms=dt_ms,
        answer=ans,
        metric="exact #SAT model count",
    )


def run_cotengra_plan(
    name: str,
    prog_fn: Any,
    *,
    max_time: float = 1.0,
) -> ExternalSolverResult:
    """Compare Twofoil's contraction planner against `cotengra.HyperOptimizer` on factor hypergraphs."""
    if importlib.util.find_spec("cotengra") is None:
        return ExternalSolverResult(
            solver="cotengra",
            benchmark=name,
            status="NOT_INSTALLED",
            notes="pip install cotengra",
        )
    import cotengra as ctg

    from twofoil.approx import _extract_factor_model

    traced = tw.trace(prog_fn)
    fm = _extract_factor_model(traced, keep_output=False)
    nid_to_sym = {nid: f"v{i}" for i, nid in enumerate(fm.choice_nids)}
    size_dict = {nid_to_sym[nid]: len(fm.domains[nid]) for nid in fm.choice_nids}
    inputs = [tuple(nid_to_sym[v] for v in sp.scope) for sp in fm.multi_specs]
    if not inputs:
        inputs = [(nid_to_sym[nid],) for nid in fm.choice_nids]

    t0 = time.perf_counter()
    opt = ctg.HyperOptimizer(max_time=max_time, progbar=False)
    tree = opt.search(inputs, (), size_dict)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    max_size_bits = float(tree.max_size()).bit_length() if hasattr(tree, "max_size") else 0.0
    return ExternalSolverResult(
        solver="cotengra",
        benchmark=name,
        status="OK",
        time_ms=dt_ms,
        answer=f"contraction_width={getattr(tree, 'contraction_width', lambda: '?')():.2f} bits",
        metric="contraction path planning",
        notes=f"max_size_bits~{max_size_bits}",
    )


def run_dice_3sat(
    name: str,
    n_vars: int,
    clauses: Sequence[tuple[tuple[int, bool], tuple[int, bool], tuple[int, bool]]],
    *,
    timeout: float = 10.0,
) -> ExternalSolverResult:
    """Run the `dice` probabilistic programming compiler CLI if installed on PATH."""
    binary = shutil.which("dice")
    if binary is None:
        return ExternalSolverResult(
            solver="Dice",
            benchmark=name,
            status="NOT_INSTALLED",
            notes="install `dice` binary on PATH",
        )
    src = export_3sat_dice(n_vars, clauses)
    with tempfile.NamedTemporaryFile("w", suffix=".dice", delete=False, encoding="ascii") as fh:
        fh.write(src)
        dice_path = fh.name

    try:
        t0 = time.perf_counter()
        proc = subprocess.run([binary, dice_path], capture_output=True, text=True, timeout=timeout)
        dt_ms = (time.perf_counter() - t0) * 1000.0
    except subprocess.TimeoutExpired:
        return ExternalSolverResult(
            solver="Dice",
            benchmark=name,
            status="TIMEOUT",
            time_ms=timeout * 1000.0,
        )
    finally:
        try:
            os.unlink(dice_path)
        except OSError:
            pass

    if proc.returncode != 0:
        return ExternalSolverResult(
            solver="Dice",
            benchmark=name,
            status="ERROR",
            time_ms=dt_ms,
            notes=(proc.stderr or proc.stdout).strip()[:120],
        )
    return ExternalSolverResult(
        solver="Dice",
        benchmark=name,
        status="OK",
        time_ms=dt_ms,
        answer=proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "",
        metric="BDD marginal inference",
    )
