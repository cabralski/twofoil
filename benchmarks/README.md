# Twofoil Continuous Benchmark Suite

Reproducible, honest benchmarks across standard Twofoil examples, `hard/`
brickwalls, knowledge-compilation amortization, opt-in approximate backends,
and optional external solvers (**OR-Tools CP-SAT**, **SharpSAT-TD / d4**,
**cotengra**, and **Dice**).

## Methodology & Honesty Rules

- **No brute-force speedup claims:** Speedups are reported only against
  Twofoil's own exact DP baselines or installed external solvers, never against
  naive exponential enumeration.
- **Estimated width vs. actual frontier entries:** Planning cut-width estimates
  (`EstBits`) are reported separately from **peak actual frontier entries**
  (`PeakStates`), total expanded states, and total merged states.
- **Timing separated from RSS:** Execution times are medians across repeated
  runs (`--repeats 5`); whole-process peak RSS (`VmHWM` on Linux) is measured in
  a separate fresh interpreter subprocess (including Python and imports).
- **Exact agreement:** Every small model in the reference bank is checked
  against an independent exhaustive interpreter across `frontier`, `tree`,
  `factored`, `dense`, and `circuit`.
- **Honest external solver reporting:** External solvers are probed dynamically
  and reported as `NOT_INSTALLED` when absent; no numbers are ever extrapolated
  or copied from external papers.

## Running the Suite

```sh
# Full suite (reference check + examples + KC + approx + hard/ pre-flight + solvers)
.venv/bin/python -m benchmarks.suite --group all --repeats 5 --measure-rss

# Save machine-readable JSON snapshot
.venv/bin/python -m benchmarks.suite --group all --repeats 3 --json benchmarks/results.json

# Run a single group: examples | circuit | approx | hard | reference | solvers
.venv/bin/python -m benchmarks.suite --group circuit
```

Optional external solvers are automatically detected when installed:
- **OR-Tools CP-SAT:** `pip install ortools`
- **cotengra:** `pip install cotengra`
- **SharpSAT-TD / d4 / Dice:** place `sharpSAT-TD`, `d4`, or `dice` on `PATH`

## Measured Baseline (13th Gen Intel Core i7-13700H, CPython 3.12.15, Linux x86_64)

### Reference Agreement
- `20` generated models × `5` exact backends (`frontier`, `tree`, `factored`,
  `dense`, `circuit`) vs. independent exhaustive interpreter: **100% exact
  agreement**.

### Standard Examples & Scaled Models (median of 5 runs; RSS in separate subprocess)

| Benchmark | Backend | Engine | Plan (ms) | Exec (ms) | Est Bits | Peak Actual States | Expanded | Merged | Peak RSS (MiB) | Exact |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `nonogram_10x6` | `exact_int_dp` | `python` | 165.66 | 6.96 | 27.5 | 18 | 3,505 | 0 | 25.8 | OK |
| `minesweeper_4x5_marginals` | `forward_backward` | `python` | 21.84 | 0.70 | 14.1 | 16 | 598 | 3 | 23.9 | OK |
| `dna_construct_48` | `exact_int_dp` | `python` | 144.37 | 51.94 | 19.9 | 2,112 | 191,423 | 33,985 | 26.2 | OK |
| `motzkin_30` | `exact_int_dp` | `rust_u128` | 41.20 | 0.36 | 13.4 | 48 | 1,455 | 435 | 24.5 | OK |
| `dyck_40_narayana` | `frontier_dp` | `python` | 84.02 | 5.88 | 14.6 | 40 | 3,739 | 523 | 24.6 | exact GF |
| `ising_4x4` | `bypass_dp` | `python` | 17.21 | 3.11 | 6.0 | 32 | 1,812 | 171 | 23.8 | OK |
| `grid_reliability_4x6` | `frontier_dp` | `python` | 33.26 | 5.29 | 12.4 | 84 | 5,087 | 1,270 | 23.8 | OK |
| `spanning_tree_10x10` | `matrix_tree` | `python` | 0.23 | 11.36 | 39.7 | 100 | 100 | 0 | 23.8 | OK |
| `side_channel_leakage_8bit` | `auto` | `python` | 0.00 | 34.63 | 22.3 | — | — | — | 24.5 | exact MI |
| `3sat_16_planted` | `tree` | `python` | 2.50 | 6.43 | 21.2 | 417 | 1,368 | 105 | 25.2 | OK |

### Knowledge Compilation (`CompiledCircuit`) Repeated-Query Amortization

| Benchmark | Circuit Nodes | Edges | Compile (ms) | KC / Query (ms) | DP / Query (ms) | Speedup vs DP | Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `minesweeper_4x5` (`marginals` + `sensitivity`) | 32 | 32 | 40.20 | 0.243 | 43.302 | 178.3× | OK |
| `side_channel_8bit` (12-bias `leakage` sweep) | 7,685 | 10,758 | 69.78 | 11.319 | 34.955 | 3.1× | OK |
| `grid_reliability_4x6` (all-38-link `sensitivity`) | 809 | 1,548 | 27.86 | 0.514 | 37.947 | 73.8× | OK |

### Opt-In Approximate Backends vs. Exact Ground Truth

| Benchmark | Method | Parameters | Rel Error | Time (ms) | Diagnostics |
| :--- | :--- | :--- | ---: | ---: | :--- |
| `ising_4x4` | `mps` | `max_bond=2, eps=0.05` | 2.672% | 3.02 | `peak_bond=2`, 32 MPS entries, 18 SVDs |
| `ising_4x4` | `mps` | `max_bond=4, eps=0.05` | 0.000% | 2.28 | `peak_bond=4`, 72 MPS entries, 0 truncations |
| `ising_4x4` | `rb_is` | `N=256, max_tw=2` | 2.452% | 197.38 | `cutset=2/16`, `ESS=182.1`, `SE=0.7261` |
| `ising_4x4` | `rb_smc` | `N=256, max_tw=2` | 0.617% | 200.71 | `cutset=2/16`, `ESS=182.8`, `SE=0.7088` |
| `3sat_16_planted` | `rb_smc` | `N=256, max_tw=4` | 15.132% | 163.73 | `cutset=7/16`, `res_tw=4`, 37/256 nonzero |

### Honest Treewidth & Memory Limits (`hard/` Brickwalls)

Exact frontier DP and tree-decomposition backends remain fundamentally bounded
by pathwidth / treewidth. On the four `hard/` brickwalls, Twofoil's pre-flight
planner reports these limits upfront without OOMing:

| Brickwall | Planned Backend | Planner | Plan (ms) | Peak Live Vars | Est Cut Bits | Est Work Bits | Est Exact RAM |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `hard_01_nonogram_25x25` | `frontier` | `trace` | 635.7 | 28 | 123.5 | 133.0 | >> 1 TiB |
| `hard_02_random_3sat_100` | `tree` | `light_opt` | 869.3 | 82 | 84.9 | 90.3 | >> 1 TiB |
| `hard_03_cipher_64bit_r16` | `frontier` | `trace` | 405.6 | 32 | 116.0 | 122.7 | >> 1 TiB |
| `hard_04_grid_reliability_15x15` | `frontier` | `trace` | 121.4 | 3 | 67.6 | 76.1 | >> 1 TiB |

*External solver status in this environment:* `OR-Tools CP-SAT`, `d4`,
`sharpSAT-TD`, `cotengra`, and `Dice` were not installed (`NOT_INSTALLED`);
install any of them and re-run `.venv/bin/python -m benchmarks.suite --group solvers`
for direct head-to-head numbers.
