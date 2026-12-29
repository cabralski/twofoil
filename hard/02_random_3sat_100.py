"""Brickwall 02: 100-Variable Random 3-SAT at the Phase Transition (alpha = 4.26).

Why this breaks current twofoil:
- Random 3-SAT at m/n ~= 4.26 has an expander-like clause-variable hypergraph
  whose treewidth and pathwidth scale linearly with n (~25–50+ bits at n=100).
- Linear frontier DP without CDCL conflict learning, unit propagation, or
  component caching blows up to >2^40 states and OOMs immediately.
- Note: Even with `--planted` (guaranteed satisfiable so `count >= 1`), exact
  `#SAT` counting or `solve` via frontier DP still hits the same brickwall.

Run safely with `--explain-only` first, or scale down with `--vars 20`.
"""

from __future__ import annotations

import argparse
import random
import time

import twofoil as tw


def generate_random_3sat(
    n_vars: int = 100,
    ratio: float = 4.26,
    *,
    seed: int = 2026,
    planted: bool = False,
) -> tuple[list[tuple[tuple[int, bool], tuple[int, bool], tuple[int, bool]]], list[int] | None]:
    """Generate a deterministic 3-SAT instance.

    Each clause is a 3-tuple of `(var_index, is_negated)`.
    If `planted=True`, every clause is guaranteed satisfied by a hidden assignment.
    """
    rng = random.Random(seed)
    n_clauses = round(n_vars * ratio)
    solution = [rng.randint(0, 1) for _ in range(n_vars)] if planted else None

    clauses: list[tuple[tuple[int, bool], tuple[int, bool], tuple[int, bool]]] = []
    while len(clauses) < n_clauses:
        vs = tuple(sorted(rng.sample(range(n_vars), 3)))
        negs = (bool(rng.randint(0, 1)), bool(rng.randint(0, 1)), bool(rng.randint(0, 1)))
        clause = ((vs[0], negs[0]), (vs[1], negs[1]), (vs[2], negs[2]))
        if solution is not None:
            sat = any((1 - solution[v] if neg else solution[v]) == 1 for v, neg in clause)
            if not sat:
                continue
        clauses.append(clause)
    return clauses, solution


def build_model(n_vars: int = 100, ratio: float = 4.26, *, seed: int = 2026, planted: bool = False):
    clauses, _ = generate_random_3sat(n_vars, ratio, seed=seed, planted=planted)

    def random_3sat():
        xs = tw.bits.bits(n_vars, prefix="x")
        for (v0, n0), (v1, n1), (v2, n2) in clauses:
            l0 = (1 - xs[v0]) if n0 else xs[v0]
            l1 = (1 - xs[v1]) if n1 else xs[v1]
            l2 = (1 - xs[v2]) if n2 else xs[v2]
            tw.require((l0 + l1 + l2) >= 1)
        return xs

    tag = "planted" if planted else "random"
    random_3sat.__name__ = f"{tag}_3sat_{n_vars}v_{len(clauses)}c"
    return random_3sat


def main() -> None:
    parser = argparse.ArgumentParser(description="Brickwall 02: Random 3-SAT (#SAT / SAT)")
    parser.add_argument("--vars", type=int, default=100, help="Number of Boolean variables (default: 100)")
    parser.add_argument("--ratio", type=float, default=4.26, help="Clause-to-variable ratio (default: 4.26)")
    parser.add_argument("--seed", type=int, default=2026, help="PRNG seed (default: 2026)")
    parser.add_argument("--planted", action="store_true", help="Use a planted satisfiable instance")
    parser.add_argument(
        "--query",
        choices=("count", "solve"),
        default="count",
        help="Query to execute (default: count)",
    )
    parser.add_argument("--explain-only", action="store_true", help="Print tw.explain() and exit")
    args = parser.parse_args()

    model = build_model(args.vars, args.ratio, seed=args.seed, planted=args.planted)
    print(tw.explain(model, query=args.query))
    if args.explain_only:
        return

    t0 = time.perf_counter()
    if args.query == "count":
        ans = tw.count(model)
        dt = time.perf_counter() - t0
        print(f"\nExact #SAT model count: {ans} ({dt:.3f} s)")
    else:
        sol = tw.solve(model)
        dt = time.perf_counter() - t0
        print(f"\nSatisfiable: {sol is not None} ({dt:.3f} s)")


if __name__ == "__main__":
    main()
