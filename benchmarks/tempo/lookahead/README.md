# Should the planner check progress at contact?

Changing when to ask the learned clock how long a push will take did not increase the total number of 25-command finishes. The closest alternative, driven by progress through the predicted motion, gained 17 starts and lost 20.

[Decisions](../../../experiments/tempo/lookahead.py) · [All starts](cases.csv) · [Counts](summary.json) · [Archive contents](../../artifacts/tempo-lookahead.json) · [Download trajectories](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-lookahead.zip)

The original clock is queried after 2, 4, 7, 10 and 13 forecast commands when they fall before the deadline. A finger can spend the first several commands on its way to the object. We tried moving all five queries. Each alternative includes the time spent getting to the query. A forecast that has already reached the inner visual window gets the time of its first entry.

- `contact` checks two steps before first movement, one step before, at first movement and one and three steps after. We estimate onset when the sum of squared translation and squared orientation-vector change scaled to 24.5 pixels per unit first exceeds one square pixel.
- `progress` checks halfway to first movement, on movement, halfway through the predicted travel of the part, halfway from there to the final useful command, and at that command. The travel includes both rotation and translation.
- `early` uses steps one, halfway to movement, on movement and the next two steps. Indices are clamped to the available horizon. Several checks can land at the same time.
- `mix` gives the contact estimate 33% weight alongside the original clock. `split` gives the early estimate half weight. `tough` uses a progress contribution up to 50% when the current state has low predicted success. `zero` keeps the original clock only.

## Closed-loop results

These 14,560 development runs reuse 2,080 starts in [two draws](../development/README.md). Fit 0 of Tempo finished 988 of 1,120 on draw A and 845 of 960 on draw B by move 25. Each variant gets the same images at reset and 384 scored paths per move. Decisions can change every subsequent image. Compute time can differ.

| Variant | A by 25 | B by 25 | Both by 25 | Won / lost vs Tempo | By 30 | By 40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `zero` | 988 | 845 | 1833 | 0 / 0 | 1979 | 2046 |
| `contact` | 984 | 842 | 1826 | 16 / 23 | 1964 | 2042 |
| `progress` | 983 | 847 | 1830 | 17 / 20 | 1981 | 2049 |
| `early` | 978 | 838 | 1816 | 13 / 30 | 1973 | 2043 |
| `mix` | 982 | 840 | 1822 | 13 / 24 | 1982 | 2050 |
| `tough` | 982 | 843 | 1825 | 9 / 17 | 1983 | 2049 |
| `split` | 985 | 843 | 1828 | 12 / 17 | 1979 | 2049 |

The win and loss columns use the 25-command grade on paired starts. Later endpoints use the same path with an extension after move 25. In `summary.json` the separate `curve_vs_recovery` field pairs these paths with a controller that extends at 16. These comparisons are exploratory. Repeated use of these puzzles and selecting among many proposals can exaggerate gains.

All versions use the same weights and number of proposed paths. The mixtures evaluate more clock inputs. Moving the query times also changes how elapsed time and predicted early arrival enter the cost. These tests measure the combined change. No physical contact label is available to the planner.

## Reproduce

From the repository root the first command checks the tables alone. To verify the underlying trajectories use the second block with the [simulation dependencies](../../../docs/push-t-pro.md#2-prepare-a-linux-environment). Remove `--verify-only` and choose a fresh output directory to run the controller again on CUDA.

```bash
python -m experiments.tempo.extra_report lookahead
```

```bash
python tools/artifacts.py fetch tempo-development tempo-pace tempo-models tempo-lookahead
python -m experiments.tempo.extra_report lookahead --root results
for draw in 572923 33460029; do
  python -m experiments.tempo.lookahead --draw "$draw" --verify-only zero contact progress early mix tough split
done
```
