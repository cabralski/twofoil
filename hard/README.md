# `hard/` — Brickwall Benchmarks for `twofoil`

These scripts are **deliberately unforgiving stress tests** designed to expose
the real algorithmic and systems walls of `twofoil` (pathwidth explosion,
Python `dict` frontier memory overhead, the 120-variable planner shutoff, and
lack of treewidth decomposition / slicing / CDCL / native execution).

Unlike `examples/` (narrow grids, 8-bit ciphers, 12-free-bit linear codes),
these benchmarks **will timeout or exhaust RAM** on the current pure-Python
frontier-DP engine. They exist to keep engineering honest as items in
[`../TODO.md`](../TODO.md) are implemented.

## Benchmarks

| Script | Problem | Ambient Space | Why It Hits a Brickwall Today |
| :--- | :--- | :--- | :--- |
| [`01_nonogram_25x25.py`](01_nonogram_25x25.py) | $25 \times 25$ multi-run Nonogram (`count` / `solve`) | $2^{625} \approx 1.4 \times 10^{188}$ | 625 cells ($>120$ planner cap), 25 active column-automaton states cross every row cut; no arc-consistency / propagation. |
| [`02_random_3sat_100.py`](02_random_3sat_100.py) | 100-variable random 3-SAT at threshold $\alpha = 4.26$ (426 clauses) | $2^{100} \approx 1.27 \times 10^{30}$ | Expander-like constraint hypergraph; high treewidth/pathwidth defeats linear frontier DP without CDCL + component caching. |
| [`03_cipher_64bit.py`](03_cipher_64bit.py) | 64-bit PRESENT-style SPN cipher (16 nibbles, full bit permutation, 16 rounds) | $2^{64} \approx 1.84 \times 10^{19}$ | Full 64-bit nonlinear diffusion across S-boxes and P-layer destroys local cut structure within 3–4 rounds. |
| [`04_grid_reliability_15x15.py`](04_grid_reliability_15x15.py) | $15 \times 15$ grid exact $s$-$t$ network reliability ($225$ nodes, $420$ edges) | $2^{420} \approx 2.7 \times 10^{126}$ | 15-vertex frontier has millions of partition states ($C_{15} = 9{,}694{,}845$ planar partitions); Python `dict` + `Fraction` blows past RAM. |

## Usage

Inspect all four plans safely (zero execution, shows peak frontier diagnostics):

```sh
.venv/bin/python hard/run_brickwall.py --explain-only
```

Run the full brickwall harness with strict per-case timeout and virtual memory cap:

```sh
.venv/bin/python hard/run_brickwall.py --timeout 10 --mem-mb 2048
```

Each script can also be run individually with `--explain-only` or smaller
scale flags (e.g. `--size 10`, `--vars 30`, `--rounds 2`) to track where the
wall currently sits as the engine improves.
