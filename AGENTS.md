# Working on Twofoil

Twofoil compiles finite discrete Python programs into exact frontier dynamic programs.
Keep it compatible with **Python 3.10+**, **pure Python**, and **zero runtime dependencies**.
Use `import twofoil as tw` in examples and tests.

## Identity & Scope Guardrails

Twofoil's category is **exact dynamic programming and path aggregation over discrete Python programs**: exact distributions, exact counts/masses, exact moments and generating functions, exact uniform sampling without rejection, exact posterior marginals, exact information leakage, and exact finite-horizon expectimax.

Keep the scope tight and **do not** drift into adjacent categories:

- **Not a constraint / MILP solver.** Do not add `solve()`, `solutions()`, `minimize()`, `maximize()`, AC-3 / unit-propagation preprocessors, UNSAT-core debuggers, or general CSP constraint DSLs. Single-solution search and deterministic optimization belong to OR-Tools, Gurobi, and Z3.
- **Not an approximate inference engine.** Do not add MCMC, SMC, Gibbs, variational inference, or SVD/MPS bond-dimension truncation. Every query in Twofoil is exact.
- **Not a knowledge compiler or multi-backend tensor framework.** Do not add d-DNNF/BDD circuit compilers, dense BLAS/PyTorch tensor engines, general junction-tree backends, index slicing, or native Rust/C++ extensions. Maintain **one** clean frontier-DP engine plus small, surgical exact algebraic fastpaths (abelian elimination, NTT/WHT + CRT, treewidth-1 forest BP, Kirchhoff Matrix-Tree).
- **No slow metaheuristic planner tournaments.** Variable ordering must stay fast ($O((n + m)\log n)$) and deterministic (`trace`, `greedy`, Reverse Cuthill–McKee, `min_fill`). Do not add simulated annealing, parallel tempering, or randomized multi-trial sweeps.
- **Namespace discipline.** Keep `src/twofoil/__init__.py` limited to modeling primitives, core query verbs, result types, and domain submodules (`grid`, `bits`, `regex`, `graph`). Internal compiler, engine, geometry, and semiring utilities belong in their submodules.

## Getting Started

Run commands from the repository root. Reuse `.venv` when available; for a fresh
environment, install in editable mode with `pip install -e ".[dev]"`.

```sh
# Focused regression suite
.venv/bin/python -m pytest tests/test_exactness.py

# Replay one generated differential model by seed
.venv/bin/python -m pytest 'tests/test_reference.py::test_model[42]'

# Full test suite
.venv/bin/python -m pytest

# Run all examples
for f in examples/*.py; do .venv/bin/python "$f" > /dev/null && echo "OK $f"; done
```

## Codebase Map

| File under `src/twofoil/` | Responsibility |
| --- | --- |
| `__init__.py` | Tight public API and `__all__` |
| `ir.py` | Symbolic `Expr` DAG, tracing, helpers (`die`, `case`, `switch`, `@tw.lift`), output structure |
| `model.py` | Composable `@tw.model` / `Model`, lazy plan caching, symbolic `.given()` / `.select()` |
| `distribution.py` | Mapping-compatible `Distribution`, `FrozenDict`, tails, summaries, ASCII/SVG rendering |
| `queries.py` | Exact query verbs, fastpath dispatch, result types, and `explain()` |
| `compiler.py` | DCE, abelian elimination, NTT/WHT sub-DAG folding, fast ordering, liveness, bypass wires |
| `engine.py` | Frontier DP, fused chains, bypass phases, repeated blocks, CRT, forward-backward marginals/sampling, expectimax |
| `semirings.py` | Exact `int`, `Fraction`, `ModP`, `Poly`, `Dual`, and `Float` semirings |
| `abelian.py` | Lemma A.4 modular/XOR coset elimination (`successive_digits`, `abelian_cut_rank`) |
| `geometry.py` | Fast variable ordering (`greedy_frontier_order`, `cuthill_mckee_order`, `min_fill_order`) |
| `ntt.py` | Radix-2 NTT, Walsh–Hadamard transform, tiered Proth-prime CRT |
| `forest.py` | Treewidth-1 belief propagation and ancestral sampling |
| `bits.py`, `grid.py`, `regex.py`, `graph.py` | Domain helpers (bit-vectors, grid runs, Hopcroft-minimized regex/Aho-Corasick DFAs, streaming connectivity & Kirchhoff Matrix-Tree) |

Read affected code and its callers before editing. For public API changes, update
exports, docstrings, `README.md`, and a runnable example or test. For notable
changes, update `CHANGELOG.md` (under `## [Unreleased]`) and `TODO.md`.

## Preserve the Mathematics

- **Keep path multiplicity.** A free choice contributes mass even when its value is
  unused or its last constraint disappears during elimination.
- **Merge states only when their remaining computations agree.** Verify which values
  are still live for constraints, weights, outputs, and expectimax policies.
- **Keep exact arithmetic exact.** Use integers and `Fraction` until a query
  explicitly asks for floats. Use CRT only with a proven mass bound, and keep a
  correct fallback for ineligible inputs.
- **Respect variable identity.** Reusing one symbolic choice introduces dependence.
  Preserve trace order for generated choice names and the default joint order.
- **Respect causal decision order.** `best()` averages chance outcomes and optimizes
  `decide()` nodes strictly in trace order.

## Verify Changes

1. Reproduce bugs with the smallest failing model and keep it as a regression test.
2. For compiler, IR, or engine changes, verify against the independent exhaustive
   interpreter in `tests/test_reference.py` (keep it independent of compiler, engine,
   and semirings). Record failing seeds.
3. Exercise boundaries: impossible constraints, zero/negative weights, repeated
   domain values, large integers, constant models, and nested `dict`/`list`/`tuple` outputs.
4. For speed claims, benchmark the same model before and after (`benchmarks/suite.py`),
   verify exact agreement, and measure runtime and memory separately.
5. Run the full test suite and examples after shared changes; report what passed,
   what remains unverified, and any user-visible changes.
