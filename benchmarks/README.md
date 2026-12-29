# Twofoil Benchmarks

Self-contained regression benchmarks across Twofoil's flagship exact-DP workloads
(DNA construct counting, Motzkin/Dyck generating functions, Minesweeper marginals,
grid network reliability, Kirchhoff Matrix-Tree spanning trees, side-channel
leakage, and conditioned dice pools).

- **Estimated vs. actual frontier states:** Planning cut-width estimates
  (`EstBits`) are reported separately from peak actual frontier states (`PeakStates`).
- **Timing separated from RSS:** Execution times are medians across `--repeats`;
  whole-process peak RSS is measured in a separate fresh subprocess (`--measure-rss`).

```sh
# Standard timing & frontier-state regression check
.venv/bin/python -m benchmarks.suite --repeats 5

# Include separate-subprocess peak RSS and JSON snapshot
.venv/bin/python -m benchmarks.suite --repeats 5 --measure-rss --json benchmarks/results.json
```
