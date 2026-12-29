"""High-level query verbs for twofoil: count, dist, sample, gf, moments, best, leakage, plan."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable

from twofoil.compiler import CompiledPlan, compile_program
from twofoil.engine import (
    BestResult,
    _reconstruct_output,
    run_crt_count,
    run_expectimax,
    run_forward,
    run_ntt_fastpath_dist,
    run_sample,
)
from twofoil.ir import TracedProgram, trace
from twofoil.semirings import (
    Dual,
    DualSemiring,
    ExactIntSemiring,
    FractionSemiring,
    ModPSemiring,
    Poly,
    PolySemiring,
)


def plan(prog: Callable[[], Any] | TracedProgram, *, keep_output: bool = True) -> CompiledPlan:
    """Compile a program and return its ATG sweep plan and diagnostics."""
    traced = trace(prog)
    return compile_program(traced, keep_output=keep_output)


def count(
    prog: Callable[[], Any] | TracedProgram,
    *,
    mod: int | None = None,
    use_crt: bool = True,
) -> int:
    """Exact number of valid execution paths (or exact count modulo `mod`).

    Uses CRT over NTT-friendly primes by default, or fast direct mod-p evaluation
    when `mod` is specified.
    """
    traced = trace(prog)
    compiled = compile_program(traced, keep_output=False)
    if mod is not None:
        res = run_forward(compiled, ModPSemiring(mod))
        return res.get((), 0)
    if use_crt:
        return run_crt_count(compiled)
    res = run_forward(compiled, ExactIntSemiring())
    return res.get((), 0)


def prob(
    prog: Callable[[], Any] | TracedProgram,
    *,
    exact: bool = False,
) -> Fraction | float:
    """Exact probability that all `require(...)` constraints hold.

    Each unweighted `choose(dom)` is treated as uniform `1 / len(dom)`, and each
    weighted `choose(dom, weights=w)` is normalized by `sum(w)`.
    """
    traced = trace(prog)
    compiled = compile_program(traced, keep_output=False, use_abelian_pass=False)
    semiring = FractionSemiring()
    raw = run_forward(compiled, semiring).get((), Fraction(0))
    # Divide by total prior weight across all CHOOSE nodes in the compiled plan
    denom = Fraction(1)
    for step in compiled.steps:
        if step.kind == "CHOOSE":
            dom, wts = step.node.data
            if wts is None:
                denom *= len(dom)
            else:
                denom *= sum((semiring.coerce(w) for w in wts), Fraction(0))
    p = raw / denom if denom != 0 else Fraction(0)
    return p if exact else float(p)


def dist(
    prog: Callable[[], Any] | TracedProgram,
    *,
    exact: bool = False,
) -> dict[Any, Fraction | float]:
    """Exact probability distribution over the program's return value."""
    traced = trace(prog)
    if traced.output_nid is None:
        raise ValueError("dist() requires the program to return a value.")
    compiled = compile_program(traced, keep_output=True)

    if compiled.ntt_fastpath is not None:
        try:
            raw_counts = run_ntt_fastpath_dist(compiled)
            total = sum(raw_counts.values())
            if total == 0:
                return {}
            if exact:
                return {k: Fraction(v, total) for k, v in raw_counts.items()}
            return {k: v / total for k, v in raw_counts.items()}
        except TypeError:
            pass

    const_vals = {n.nid: n.data for n in compiled.nodes if n.op == "CONST"}
    raw = run_forward(compiled, FractionSemiring())
    if not raw:
        return {}
    total_w = sum(raw.values(), Fraction(0))
    if total_w == 0:
        return {}

    out: dict[Any, Fraction | float] = {}
    for k, w in raw.items():
        raw_val = const_vals[compiled.output_nid] if compiled.output_nid in const_vals else k[0]
        val = _reconstruct_output(compiled.output_structure, raw_val)
        prob = w / total_w
        out[val] = prob if exact else float(prob)
    return out


def sample(
    prog: Callable[[], Any] | TracedProgram,
    n: int = 1,
    *,
    seed: int | None = None,
) -> list[Any]:
    """Draw `n` exact, independent samples from the program's valid execution paths."""
    traced = trace(prog)
    return run_sample(traced, n=n, seed=seed)


def gf(prog: Callable[[], Any] | TracedProgram, *, exact_rational: bool = False) -> Poly:
    """Compute the exact multivariate generating function accumulated by `weight(symbol(...))`."""
    traced = trace(prog)
    compiled = compile_program(traced, keep_output=False)
    res = run_forward(compiled, PolySemiring(exact_rational=exact_rational))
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


def moments(prog: Callable[[], Any] | TracedProgram, *, order: int = 2) -> MomentsResult:
    """Compute exact moments E[X], Var[X], skewness, kurtosis via dual numbers Q[eps]/(eps^(k+1))."""
    if order < 1:
        raise ValueError("moments() order must be >= 1")
    d = dist(prog, exact=True)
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


def best(prog: Callable[[], Any] | TracedProgram) -> BestResult:
    """Compute exact optimal value and strategy for programs using `decide()`."""
    traced = trace(prog)
    return run_expectimax(traced)


@dataclass(frozen=True)
class LeakageReport:
    """Exact Quantitative Information Flow (QIF) leakage report in bits."""

    prior_entropy: float
    posterior_entropy: float
    shannon_leakage: float
    min_entropy_leakage: float
    prior_vulnerability: float
    bayes_vulnerability: float


def leakage(prog: Callable[[], Any] | TracedProgram) -> LeakageReport:
    """Exact Shannon & min-entropy leakage for a program returning `(secret, public)`.

    Computes exact mutual information I(S; O), posterior entropy H(S | O),
    Smith's multiplicative min-entropy leakage, and optimal Bayes guessing probability.
    """
    joint = dist(prog, exact=True)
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

    def _entropy(probs: dict[Any, Fraction]) -> float:
        h = 0.0
        for p in probs.values():
            pf = float(p)
            if pf > 0.0:
                h -= pf * math.log2(pf)
        return h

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
