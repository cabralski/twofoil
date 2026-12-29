"""Public queries on traced programs and zero-argument model functions."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any

from twofoil.compiler import CompiledPlan, compile_program
from twofoil.engine import (
    DEFAULT_MAX_FRONTIER_STATES,
    BestResult,
    FrontierTooWideError,
    check_plan_budget,
    count_blocks,
    count_bound,
    repeated_blocks,
    resolve_frontier_limit,
    run_crt_count,
    run_expectimax,
    run_extreme,
    run_forward,
    run_marginals,
    run_ntt_fastpath_dist,
    run_sample,
    run_solutions,
)
from twofoil.forest import contract_forest, plan_forest
from twofoil.ir import Node, TracedProgram, trace
from twofoil.semirings import (
    Dual,
    DualSemiring,
    ModPSemiring,
    Poly,
    PolySemiring,
    ProbabilitySemiring,
)

Program = Callable[[], Any] | TracedProgram


def plan(prog: Program, *, keep_output: bool = True) -> CompiledPlan:
    """Compile a program and return its ATG sweep plan and diagnostics."""
    traced = trace(prog)
    return compile_program(traced, keep_output=keep_output)


def _path_size(n: int) -> str:
    if n < 10**18:
        return f"{n:,}"
    exponent = int(math.log10(n))
    return f"~{n / 10**exponent:.3g} × 10^{exponent}"


def _count_sweep(prog: TracedProgram):
    # A small repeating frontier rarely benefits from the multi-start planner.
    if (len(prog.requires) >= 2 and not prog.weights
            and sum(n.op == "CHOOSE" for n in prog.nodes) >= 2):
        linear = compile_program(prog, keep_output=False, use_geometric_planner=False)
        blocks = repeated_blocks(linear)
        if blocks and all(len(step.live_in) <= 4 for step, _ in blocks) and linear.peak_cut_bits <= 20.0:
            return linear, blocks
    compiled = compile_program(prog, keep_output=False)
    return compiled, repeated_blocks(compiled)


def explain(
    prog: Program,
    *,
    query: str | None = None,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
) -> str:
    """Describe the planned computation without evaluating any path or table."""
    traced = trace(prog)
    branches = [n for n in traced.nodes if n.op in ("CHOOSE", "DECIDE")]
    decisions = sum(n.op == "DECIDE" for n in branches)
    if query is None:
        query = "best" if decisions else ("count" if traced.output_nid is None else "dist")
    strategies = {
        "dist": "Frontier DP with exact rational masses",
        "prob": "Frontier DP with exact prior normalization",
        "best": "Expectimax in trace order",
        "count": "Frontier DP",
        "sample": "Forward-backward sampling",
        "marginals": "Shared forward-backward marginals",
        "solve": "Depth-first search with eager pruning",
        "minimize": "Frontier DP with minimum-score backtracking",
        "maximize": "Frontier DP with maximum-score backtracking",
    }
    if query not in strategies:
        raise ValueError(f"Unknown query. Choose from {', '.join(strategies)}")
    if query in ("dist", "minimize", "maximize") and traced.output_nid is None:
        raise ValueError(f"{query}() requires an output")
    if decisions and query in ("count", "prob", "dist", "sample", "marginals"):
        raise TypeError(f"{query}() does not support decide()")
    paths = math.prod(len(n.data[0]) for n in branches)
    model = f"Model: {len(branches) - decisions} choices, {decisions} decisions, {len(traced.requires)} constraints"
    if query == "count" and (forest := plan_forest(traced)) is not None:
        edges = sum(parent is not None for _, parent in forest.order)
        return "\n".join([
            f"Twofoil · count({traced.name})",
            "Strategy: Tree contraction with exact integer messages",
            model,
            f"Unconstrained paths: {_path_size(paths)}",
            f"Forest: {edges} edges, {len(branches) - edges} components, treewidth 1",
        ])
    if query == "count":
        compiled, blocks = _count_sweep(traced)
    else:
        compiled = compile_program(
            traced, keep_output=query in ("dist", "best", "minimize", "maximize"),
            use_abelian_pass=query != "best", use_geometric_planner=query != "best",
            keep_assignments=query in ("marginals", "solve", "minimize", "maximize"),
        )
        blocks = repeated_blocks(compiled) if query == "best" else None
    strategy = strategies[query]
    details = []
    if query == "dist" and compiled.ntt_fastpath:
        kind, _, ids = compiled.ntt_fastpath
        domains = [compiled.nodes[i].data[0] for i in ids]
        if kind == "ADD":
            strategy = "NTT convolution with CRT reconstruction"
            lo, hi = sum(map(min, domains)), sum(map(max, domains))
            details.append(f"Output range: {lo} to {hi} (at most {hi - lo + 1:,} values)")
        else:
            strategy = "Walsh-Hadamard transform (WHT)"
        details.append(f"Independent {kind} fold over {len(ids)} choices")
    else:
        if blocks:
            strategy += " with reusable integer transitions"
            details.append(f"Fused schedule: {len(blocks)} branch steps")
        elif query == "count":
            strategy += " with CRT" if count_bound(compiled) is not None else " with direct rational arithmetic"
        details.extend([
            f"Schedule: {len(compiled.steps)} steps, {len(compiled.bypass_wires)} bypass wires",
            f"Peak live variables: {compiled.peak_live_vars} (estimated width {compiled.peak_cut_bits:.1f} bits)",
        ])
        if compiled.perimeter_lower_bound > 0:
            details.append(f"ATG perimeter bound: {compiled.perimeter_lower_bound:.1f} bits")
        all_bottlenecks = compiled.peak_bottleneck_vars()
        if all_bottlenecks:
            labels = all_bottlenecks[:8]
            details.append("First peak: " + ", ".join(labels) + (" …" if len(all_bottlenecks) > 8 else ""))
        limit = resolve_frontier_limit(
            compiled,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
        )
        if limit is not None and query != "solve":
            limit_bits = math.log2(limit)
            if compiled.unconstrained_cut_bits > limit_bits + 1e-9:
                details.append(
                    f"Warning: proven unconstrained cut {compiled.unconstrained_cut_bits:.1f} bits "
                    f"exceeds budget ({limit:,} states); frontier DP will raise FrontierTooWideError "
                    f"(try solve()/solutions() or raise max_frontier_states)"
                )
            elif compiled.peak_cut_bits > limit_bits + 1e-9:
                details.append(
                    f"Warning: estimated width {compiled.peak_cut_bits:.1f} bits exceeds budget "
                    f"({limit:,} states); execution will raise FrontierTooWideError if the live frontier exceeds the cap"
                )
    if compiled.eliminated_abelian_vars:
        details.append(
            f"Eliminated {len(compiled.eliminated_abelian_vars)} forced variable(s), "
            f"leaving {_path_size(compiled.max_possible_paths)} paths before remaining constraints"
        )
    return "\n".join([
        f"Twofoil · {query}({traced.name})",
        f"Strategy: {strategy}",
        model,
        f"Unconstrained paths: {_path_size(paths)}",
        *details,
    ])


def count(
    prog: Callable[[], Any] | TracedProgram,
    *,
    mod: int | None = None,
    use_crt: bool = True,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> int | Fraction:
    """Exact sum of valid path weights (or exact count modulo `mod`).

    Uses tree contraction for eligible pairwise forests. General sweeps can
    use CRT over NTT-friendly primes, or direct evaluation modulo `mod`.
    """
    traced = trace(prog)
    if mod is not None and (type(mod) is not int or mod <= 0):
        raise ValueError("count() mod must be a positive integer")
    forest = plan_forest(traced)
    if forest is not None:
        return contract_forest(traced, forest, mod)
    compiled, blocks = _count_sweep(traced)
    if blocks and not compiled.has_decisions:
        limit = check_plan_budget(
            compiled,
            query="count",
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
        )
        return count_blocks(blocks, mod, plan=compiled, max_frontier_states=limit)
    if mod is not None:
        res = run_forward(
            compiled,
            ModPSemiring(mod),
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
            query="count",
        )
        return res.get((), 0)
    return run_crt_count(
        compiled,
        use_crt=use_crt,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )


def prob(
    prog: Callable[[], Any] | TracedProgram,
    *,
    exact: bool = False,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> Fraction | float:
    """Exact probability that all `require(...)` constraints hold.

    Each unweighted `choose(dom)` is treated as uniform `1 / len(dom)`, and each
    weighted `choose(dom, weights=w)` is normalized by `sum(w)`. Forced choices
    retain their original prior factors. Explicit weights multiply the result.
    """
    traced = trace(prog)
    compiled = compile_program(traced, keep_output=False)
    semiring = ProbabilitySemiring()
    raw = run_forward(
        compiled,
        semiring,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        query="prob",
    ).get((), Fraction(0))
    # The prior includes eliminated choices, but never explicit weight() factors.
    denom = Fraction(math.prod(compiled.eliminated_uniform_domain_sizes))
    for step in compiled.steps:
        if step.kind == "CHOOSE":
            dom, wts = step.node.data
            if wts is None:
                denom *= len(dom)
                continue
        elif step.kind == "OP" and step.node.op == "PRIOR":
            wts = step.node.data
        else:
            continue
        denom *= sum((semiring.coerce(w) for w in wts), Fraction(0))
    p = raw / denom if denom != 0 else Fraction(0)
    return p if exact else float(p)


def dist(
    prog: Callable[[], Any] | TracedProgram,
    *,
    exact: bool = False,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> dict[Any, Fraction | float]:
    """Exact probability distribution over the program's return value."""
    traced = trace(prog)
    if traced.output_nid is None:
        raise ValueError("dist() requires the program to return a value.")
    compiled = compile_program(traced, keep_output=True)

    if compiled.ntt_fastpath is not None:
        raw_counts = run_ntt_fastpath_dist(compiled)
        total = sum(raw_counts.values())
        if total == 0:
            return {}
        if exact:
            return {k: Fraction(v, total) for k, v in raw_counts.items()}
        return {k: v / total for k, v in raw_counts.items()}

    const_vals = {n.nid: n.data for n in compiled.nodes if n.op == "CONST"}
    raw = run_forward(
        compiled,
        ProbabilitySemiring(),
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        query="dist",
    )
    if not raw:
        return {}
    total_w = sum(raw.values(), Fraction(0))
    if total_w == 0:
        return {}

    out: dict[Any, Fraction | float] = {}
    for k, w in raw.items():
        # The IR packs nested lists and tuples into immutable tuples for keys.
        val = const_vals[compiled.output_nid] if compiled.output_nid in const_vals else k[0]
        prob = w / total_w
        out[val] = prob if exact else float(prob)
    return out


def _variables(prog: TracedProgram, *, decisions: bool = False) -> dict[str, int]:
    variables = {}
    for node in prog.nodes:
        if node.op not in ("CHOOSE", "DECIDE"):
            continue
        if node.op == "DECIDE" and not decisions:
            raise TypeError("Probability queries do not support decide(). Use best() instead.")
        name = node.name or f"choice_{len(variables)}"
        if name in variables:
            raise ValueError(f"Duplicate variable name {name!r}. Give each choice a unique name.")
        variables[name] = node.nid
    return variables


def joint(
    prog: Program,
    names: Sequence[str] | None = None,
    *,
    exact: bool = False,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> dict[tuple[Any, ...], Fraction | float]:
    """Posterior over a tuple of choices in the requested order (default trace order)."""
    traced = trace(prog)
    variables = _variables(traced)
    if names is None:
        names = tuple(variables)
    if isinstance(names, str):
        names = (names,)
    if len(set(names)) != len(names) or any(name not in variables for name in names):
        raise ValueError("joint() needs distinct known choice names")
    args = tuple(variables[name] for name in names)
    output = Node(len(traced.nodes), "TUPLE", args)
    projected = replace(
        traced, nodes=traced.nodes + (output,), output_nid=output.nid,
        output_structure=("TUPLE", tuple(("EXPR", i) for i in args)),
    )
    return dist(
        projected,
        exact=exact,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )


def marginals(
    prog: Program,
    *,
    exact: bool = False,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> dict[str, dict[Any, Fraction | float]]:
    """All choice posteriors using one shared forward-backward computation."""
    traced = trace(prog)
    variables = _variables(traced)
    result = run_marginals(
        traced,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )
    return {
        name: {v: p if exact else float(p) for v, p in result[nid].items()}
        for name, nid in variables.items() if nid in result
    }


def solutions(
    prog: Program,
    limit: int | None = None,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
) -> Iterator[dict[str, Any]]:
    """Lazily enumerate distinct positive-mass assignments, including decisions."""
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("limit must be a nonnegative integer or None")
    if limit == 0:
        return
    traced = trace(prog)
    variables = _variables(traced, decisions=True)
    for i, assignment in enumerate(
        run_solutions(
            traced,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
        ),
        start=1,
    ):
        yield {name: assignment[nid] for name, nid in variables.items()}
        if i == limit:
            return


def solve(
    prog: Program,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
) -> dict[str, Any] | None:
    """Return one feasible assignment, or None if no such assignment exists."""
    return next(
        solutions(
            prog,
            limit=1,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
        ),
        None,
    )


@dataclass(frozen=True)
class Optimum:
    """An extremal return value and a complete assignment attaining it."""

    value: Fraction
    assignment: dict[str, Any]


def _optimize(
    prog: Program,
    maximize: bool,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> Optimum:
    traced = trace(prog)
    if traced.output_nid is None:
        raise ValueError("Optimization requires a numeric return value")
    variables = _variables(traced, decisions=True)
    score, assignment = run_extreme(
        traced,
        maximize=maximize,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )
    return Optimum(score, {name: assignment[nid] for name, nid in variables.items()})


def minimize(
    prog: Program,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> Optimum:
    """Minimize the numeric output over all feasible choices and decisions."""
    return _optimize(
        prog,
        False,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )


def maximize(
    prog: Program,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> Optimum:
    """Maximize the numeric output over all feasible choices and decisions."""
    return _optimize(
        prog,
        True,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )


def sample(
    prog: Callable[[], Any] | TracedProgram,
    n: int = 1,
    *,
    seed: int | None = None,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> list[Any]:
    """Draw `n` exact, independent samples from the program's valid execution paths."""
    if type(n) is not int or n < 0:
        raise ValueError("sample() n must be a nonnegative integer")
    if n == 0:
        return []
    traced = trace(prog)
    return run_sample(
        traced,
        n=n,
        seed=seed,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )


def gf(
    prog: Callable[[], Any] | TracedProgram,
    *,
    exact_rational: bool = False,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> Poly:
    """Compute the exact multivariate generating function accumulated by `weight(symbol(...))`."""
    traced = trace(prog)
    compiled = compile_program(traced, keep_output=False)
    res = run_forward(
        compiled,
        PolySemiring(exact_rational=exact_rational),
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
        query="gf",
    )
    return res.get((), Poly({}))


@dataclass(frozen=True)
class MomentsResult:
    """Exact moments computed in a single pass via the Dual-Number semiring Q[eps]/(eps^(k+1))."""

    raw: tuple[Fraction, ...]  # E[X^1], E[X^2], ..., E[X^order]
    mean: Fraction
    variance: Fraction | None
    std: float | None
    skewness: float | None
    kurtosis: float | None  # excess kurtosis


def moments(
    prog: Callable[[], Any] | TracedProgram,
    *,
    order: int = 2,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> MomentsResult:
    """Compute exact moments E[X], Var[X], skewness, kurtosis via dual numbers Q[eps]/(eps^(k+1))."""
    if order < 1:
        raise ValueError("moments() order must be >= 1")
    d = dist(
        prog,
        exact=True,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )
    if not d:
        raise ValueError("Cannot compute moments for a program with zero valid paths.")

    semiring = DualSemiring(order)
    total_dual = semiring.zero
    for x, p in d.items():
        # Exact dual accumulation: sum_x P(X=x) * exp(eps * x) mod eps^(order+1)
        px = Dual.constant(p, order)
        total_dual = semiring.add(total_dual, semiring.mul(px, Dual.exp_linear(x, order)))

    z0 = total_dual.coeffs[0]
    if z0 == 0:
        raise ValueError("Cannot compute moments for a program with zero valid paths.")

    # Coeff of eps^k is E[X^k] * Z0 / k!
    raw_list: list[Fraction] = []
    fact = 1
    for k in range(1, order + 1):
        fact *= k
        raw_list.append(total_dual.coeffs[k] * fact / z0)

    mean = raw_list[0]
    variance: Fraction | None = None
    std: float | None = None
    skewness: float | None = None
    kurtosis: float | None = None

    if order >= 2:
        variance = raw_list[1] - mean * mean
        std = math.sqrt(max(0.0, float(variance)))
    if order >= 3 and variance is not None and variance > 0:
        mu3 = raw_list[2] - 3 * mean * raw_list[1] + 2 * (mean**3)
        skewness = float(mu3) / (std**3)
    if order >= 4 and variance is not None and variance > 0:
        mu4 = (
            raw_list[3]
            - 4 * mean * raw_list[2]
            + 6 * (mean**2) * raw_list[1]
            - 3 * (mean**4)
        )
        kurtosis = float(mu4) / (float(variance) ** 2) - 3.0

    return MomentsResult(
        raw=tuple(raw_list),
        mean=mean,
        variance=variance,
        std=std,
        skewness=skewness,
        kurtosis=kurtosis,
    )


def expect(
    prog: Program,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> Fraction:
    """Exact conditional mean of the numeric output."""
    return moments(
        prog,
        order=1,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    ).mean


def variance(
    prog: Program,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> Fraction:
    """Exact conditional population variance of the numeric output."""
    result = moments(
        prog,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    ).variance
    assert result is not None
    return result


def cdf(
    prog: Program,
    *,
    exact: bool = False,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> dict[Any, Fraction | float]:
    """Cumulative probability P(X <= x) at each output, in ascending order."""
    result = {}
    total = Fraction(0)
    for x, mass in sorted(
        dist(
            prog,
            exact=True,
            max_frontier_states=max_frontier_states,
            memory_budget_mb=memory_budget_mb,
            max_cut_bits=max_cut_bits,
        ).items()
    ):
        total += mass
        result[x] = total if exact else float(total)
    return result


def quantile(
    prog: Program,
    q: float | Fraction,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> Any:
    """Smallest supported value whose cumulative probability reaches q."""
    if not 0 <= q <= 1:
        raise ValueError("quantile() q must be in [0, 1]")
    target = Fraction(str(q)) if isinstance(q, float) else Fraction(q)
    for x, p in cdf(
        prog,
        exact=True,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    ).items():
        if p >= target:
            return x
    raise ValueError("Cannot compute a quantile with zero valid paths")


def _entropy(probs: Mapping[Any, Fraction | float]) -> float:
    return math.fsum(-float(p) * math.log2(float(p)) for p in probs.values() if float(p) > 0)


def entropy(
    prog: Program,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> float:
    """Shannon entropy in bits of the conditional output distribution."""
    probs = dist(
        prog,
        exact=True,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )
    if not probs:
        raise ValueError("Cannot compute entropy with zero valid paths")
    return _entropy(probs)


def best(
    prog: Callable[[], Any] | TracedProgram,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> BestResult:
    """Compute exact optimal value and strategy for programs using `decide()`."""
    traced = trace(prog)
    return run_expectimax(
        traced,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )


@dataclass(frozen=True)
class LeakageReport:
    """Exact Quantitative Information Flow (QIF) leakage report in bits."""

    prior_entropy: float
    posterior_entropy: float
    shannon_leakage: float
    min_entropy_leakage: float
    prior_vulnerability: float
    bayes_vulnerability: float


def leakage(
    prog: Callable[[], Any] | TracedProgram,
    *,
    max_frontier_states: int | None = DEFAULT_MAX_FRONTIER_STATES,
    memory_budget_mb: float | None = None,
    max_cut_bits: float | None = None,
) -> LeakageReport:
    """Exact Shannon & min-entropy leakage for a program returning `(secret, public)`.

    Computes exact mutual information I(S; O), posterior entropy H(S | O),
    Smith's multiplicative min-entropy leakage, and optimal Bayes guessing probability.
    """
    joint = dist(
        prog,
        exact=True,
        max_frontier_states=max_frontier_states,
        memory_budget_mb=memory_budget_mb,
        max_cut_bits=max_cut_bits,
    )
    if not joint:
        raise ValueError("Cannot compute leakage for a program with zero valid paths.")

    p_secret: dict[Any, Fraction] = {}
    p_obs: dict[Any, Fraction] = {}
    max_joint_by_obs: dict[Any, Fraction] = {}

    for key, p in joint.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError("leakage() expects the program to return a `(secret, public)` 2-tuple.")
        s, o = key
        p_secret[s] = p_secret.get(s, Fraction(0)) + p
        p_obs[o] = p_obs.get(o, Fraction(0)) + p
        prev_max = max_joint_by_obs.get(o)
        if prev_max is None or p > prev_max:
            max_joint_by_obs[o] = p

    h_s = _entropy(p_secret)
    h_o = _entropy(p_obs)
    h_so = _entropy(joint)
    h_s_given_o = max(0.0, h_so - h_o)
    mi = max(0.0, h_s - h_s_given_o)

    prior_vuln = float(max(p_secret.values()))
    bayes_vuln = float(sum(max_joint_by_obs.values(), Fraction(0)))
    min_leak = math.log2(bayes_vuln / prior_vuln) if prior_vuln > 0 else 0.0

    return LeakageReport(
        prior_entropy=h_s,
        posterior_entropy=h_s_given_o,
        shannon_leakage=mi,
        min_entropy_leakage=max(0.0, min_leak),
        prior_vulnerability=prior_vuln,
        bayes_vulnerability=bayes_vuln,
    )
