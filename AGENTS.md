# Working on Twofoil

Twofoil compiles symbolic Python programs into frontier dynamic programs.
Keep it compatible with Python 3.10+ and free of runtime dependencies.
Use `import twofoil as tw` in examples and tests.

## Getting started

Run commands from the repository root. Reuse `.venv` when available.
For a fresh environment, create a virtual environment and install the
project in editable mode with the `dev` extra from `pyproject.toml`.

```sh
# Run a focused regression suite
.venv/bin/python -m pytest tests/test_exactness.py

# Replay one generated model by seed
.venv/bin/python -m pytest 'tests/test_reference.py::test_model[42]'

# Run the full suite
.venv/bin/python -m pytest
```

## Follow a query through the code

| File under `src/twofoil/` | Responsibility |
| --- | --- |
| `__init__.py` | Public imports and `__all__` |
| `queries.py` | Query semantics, backend selection, result types and `explain()` |
| `ir.py` | Symbolic expressions, tracing and output structure |
| `compiler.py` | Constraint elimination, scheduling, liveness and transform eligibility |
| `engine.py` | Frontier execution, sampling, inference, search and optimization |
| `semirings.py` | Arithmetic and weight conversion |
| `abelian.py`, `geometry.py`, `ntt.py` | Algebraic elimination, sweep planning and transforms |

Read the affected code and its callers before editing. For public API
changes, update exports, docstrings, the README and a runnable example or test.
For notable engineering, performance, or user-visible changes, update
`CHANGELOG.md` (under `## [Unreleased]`) and mark or record completed items in
`TODO.md`.

## Preserve the mathematics

- **Keep path multiplicity.** A free choice contributes mass even when its
  value is unused or its last constraint disappears during elimination.
- **Merge states only when their remaining computations agree.** Check
  which values are needed for constraints, weights, outputs and witnesses.
- **Keep exact arithmetic exact.** Use integers and `Fraction` until a query
  explicitly calls for floats. Use CRT only with a proven reconstruction
  bound. Keep a correct fallback for ineligible inputs.
- **Respect variable identity.** Reusing one choice introduces dependence.
  Preserve trace order for generated names and the default joint distribution.
- **Keep objectives distinct.** `best()` averages chance outcomes and respects
  decision modes. `minimize()` and `maximize()` optimize every feasible variable.

## Verify changes

1. Reproduce a bug with the smallest failing model. Keep it as a regression
   test, even if a generated case also covers it.
2. For compiler or engine changes, compare small models against the exhaustive
   interpreter in `tests/test_reference.py`. Keep its evaluation independent
   of the compiler, engine and semirings. Record failing seeds.
3. Exercise relevant boundaries such as impossible constraints, zero weights,
   repeated values, large integers and missing or nested outputs. Check both
   the score and the returned assignment for optimization changes.
4. For speed claims, benchmark the same model and environment before and
   after. Check that results agree. `tw.explain()` describes the plan and
   estimates frontier width. Measure runtime and memory separately.
5. Run the full suite after shared changes. Report what passed, what remains
   unverified and any user-visible behavior changes.
