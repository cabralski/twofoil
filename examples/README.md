# `twofoil` Hard-Case Examples

Every script in this folder solves a non-trivial combinatorial, probabilistic, cryptographic, or graph problem **exactly** (where brute-force enumeration spans $10^{11}$ to $10^{276}$ states) in pure Python.

Run any script directly from the repository root:

```bash
python examples/01_astronomical_dice_and_expectimax.py
```

| Script | Problem | Brute-force space | Core `twofoil` / ATG trick |
| :--- | :--- | :--- | :--- |
| [showcase.py](showcase.py) | Quick tour of all 8 query modes | up to $6^{100}$ | All-in-one overview |
| [01_astronomical_dice_and_expectimax.py](01_astronomical_dice_and_expectimax.py) | $200\times(\text{d6}+\text{d4})$ exact tail & 4th moments + 4-round push-your-luck ladder | $24^{200} \approx 10^{276}$ | NTT + multi-prime CRT, dual numbers $\mathbb{Q}[\epsilon]/(\epsilon^5)$, Expectimax |
| [02_hard_nonogram_and_minesweeper.py](02_hard_nonogram_and_minesweeper.py) | $10\times 6$ Nonogram uniqueness & sampling + exact Minesweeper endgame oracle | $2^{60} \approx 1.15 \times 10^{18}$ | Streaming row/col automata + forward-backward uniform sampling |
| [03_golay_code_and_spn_crypto.py](03_golay_code_and_spn_crypto.py) | Extended Binary Golay $[24, 12, 8]$ exact weight enumerator $W(z)$ + 3-round SPN differential spectrum | $2^{24}$ code ambient | ATG Lemma A.4 abelian elimination (12/24 vars eliminated!) + Theorem A.1 cut rank |
| [04_catalan_motzkin_and_partitions.py](04_catalan_motzkin_and_partitions.py) | Length-40 Dyck/Narayana GF ($C_{20}$), length-30 Motzkin ($M_{30}$), US coin-change GF | $3^{30} \approx 2.06 \times 10^{14}$ | Liveness frontier-DP + multivariate polynomial semiring + CRT |
| [05_dna_construct_design.py](05_dna_construct_design.py) | 48-bp DNA construct: start/stop regex + 7 forbidden motifs + exact 50% GC | $4^{48} \approx 7.9 \times 10^{28}$ | Single Aho-Corasick multi-motif DFA + CRT + exact uniform sampling |
| [06_grid_network_reliability.py](06_grid_network_reliability.py) | $4\times 6$ grid network exact $s$-$t$ reliability & link-upgrade sensitivity + $10\times 10$ spanning trees | $2^{38}$ to $2^{180}$ | Streaming frontier component partitions + Kirchhoff Matrix-Tree |
| [07_dp_and_side_channel_audit.py](07_dp_and_side_channel_audit.py) | Exact `uint8` wrap-around DP audit & biased Boolean masking side-channel leakage | Exact joint distributions | Exact `leakage()` QIF (Shannon + min-entropy) |
| [08_nested_paths.py](08_nested_paths.py) | Branching routes, guarded walks and adaptive purchases | $4^{127}$, $15^{80}$, $27^{16}$ | Tree contraction, reusable transitions and exact expectimax |
| [10_composable_models_and_algebra.py](10_composable_models_and_algebra.py) | Composable `@tw.model`, `Distribution`, structured `dict` outputs, `@tw.lift`, and symbolic algebra on $25\text{d}6$ | $6^{25} \approx 2.8 \times 10^{19}$ | Symbolic `.given()` / `.select()` / `.chance()` / `.expect()` without joint materialization |
| [11_exact_probabilistic_analysis.py](11_exact_probabilistic_analysis.py) | `tw.mark()` single-pass moments/covariance/GF, $4\times 6$ grid single-pass sensitivity & `what_if()`, structured Minesweeper marginals, and $4^{48}$ DNA `nth(10^25)` / `rank()` / `sample(replace=False)` | $2^{38}$ to $4^{48} \approx 7.9 \times 10^{28}$ | `DualSemiring` / `BivariateDualSemiring`, forward-backward sensitivity, structured marginals, combinatorial ranking |
| [12_markov_chains_and_policies.py](12_markov_chains_and_policies.py) | Length-$10^9$ automaton counts & weather Markov chain, Gambler's Ruin absorbing hitting probs & stopping-time moments, and 5-round push-your-luck optimal `Policy` | $2^{10^9}$ to $6^5$ | `tw.scan()` / `tw.until()` transfer-matrix exponentiation ($M^n$), `BestResult.policy` `.action()` / `.table()` / `.dist()` / `.sample()` |

## Nested paths benchmark

Run `python examples/08_nested_paths.py` for timing and repeat with `--memory` for peak Python allocations. Add `--large` for longer runs. Each query starts from a model function and checks its result against an independent recurrence. The decision check includes the example trajectory.

Local measurements on a Core i7-13700H with CPython 3.12.15 used the same models before and after optimization. Times are medians of five end-to-end runs. Peaks come from a separate `tracemalloc` run and exclude the reference calculation.

| Model | Previous time | Optimized time | Previous peak | Optimized peak |
| :--- | ---: | ---: | ---: | ---: |
| 127 routing junctions | 165.63 ms | 4.66 ms | 1.789 MiB | 0.294 MiB |
| 80 steps with conditional boosts | 1,691.18 ms | 17.41 ms | 4.106 MiB | 1.721 MiB |
| 16 rounds of adaptive purchases | 50.09 ms | 4.18 ms | 8.750 MiB | 0.570 MiB |

The routing tree has one valid configuration per nonempty subset of its 128 exits. The walk repeatedly visits the same 33 heights. The expedition observes each price before buying and sees the payoff afterward. All three have small amounts of information to carry between branches. Models that retain entire histories can still grow exponentially.
