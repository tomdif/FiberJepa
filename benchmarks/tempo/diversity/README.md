# Do eight different approaches beat eight top scores?

**The largest change in the first shortlist traded 17 wins for 17 losses.** With the same forecast budget, no variant produced a higher total than Tempo by move 25. Using predicted contact features alone gained 14 starts and lost 17. The strongest preference for different approaches (`reach`) trailed by four on draw A and led by four on B.

[Decisions](../../../experiments/tempo/diversity.py) · [All starts](cases.csv) · [Counts](summary.json) · [Archive contents](../../artifacts/tempo-diversity.json) · [Download trajectories](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-diversity.zip)

Two paths with similar scores can describe the same push. If that push fails, keeping a different route in memory might help. After forecasting 192 paths, take the best 40 by the original score. Reserve one, two or four places for the best paths and choose the rest of the eight in turn. Give a candidate a bonus for being far from the closest retained option. The bonus scale uses the score gap between ranks one and sixteen, clipped to [1, 16] before applying the multiplier. Distances are normalized within each scene. The controller reverts to ordinary selection when fewer than three moves remain until the entry deadline.

For each path we read the move before the first predicted center displacement over one image unit, the crossing itself and the frames two and five moves later. We clip all indices to the visible planning horizon. `code` uses the contact features already returned by the learned predictor. `motion` uses predicted positions, angles and crossing time. `action` uses the commands and `pair` combines contact and motion. The same 192 second-round forecasts compete for the action to execute.

## Closed-loop results

These 18,720 development runs reuse 2,080 starts in [two draws](../development/README.md). Fit 0 of Tempo finished 988 of 1,120 on draw A and 845 of 960 on draw B by move 25. Each variant gets the same images at reset and 384 scored paths per move. Decisions can change every subsequent image. Compute time can differ.

| Variant | A by 25 | B by 25 | Both by 25 | Won / lost vs Tempo | By 30 | By 40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `zero` | 988 | 845 | 1833 | 0 / 0 | 1979 | 2046 |
| `code` | 983 | 847 | 1830 | 14 / 17 | 1981 | 2042 |
| `motion` | 982 | 844 | 1826 | 11 / 18 | 1980 | 2046 |
| `action` | 986 | 846 | 1832 | 11 / 12 | 1978 | 2041 |
| `pair` | 984 | 842 | 1826 | 11 / 18 | 1979 | 2044 |
| `steady` | 984 | 840 | 1824 | 9 / 18 | 1972 | 2038 |
| `reach` | 984 | 849 | 1833 | 17 / 17 | 1989 | 2045 |
| `memory` | 983 | 849 | 1832 | 11 / 12 | 1978 | 2046 |
| `both` | 981 | 849 | 1830 | 12 / 15 | 1979 | 2044 |

The win and loss columns use the 25-command grade on paired starts. Later endpoints use the same path with an extension after move 25. In `summary.json` the separate `curve_vs_recovery` field pairs these paths with a controller that extends at 16. These comparisons are exploratory. Repeated use of these puzzles and selecting among many proposals can exaggerate gains.

`zero` disables the bonus. The four descriptors above use multiplier 1, protect two places and affect only the parents selected for round two. `steady` protects four with multiplier 0.55. `reach` protects only the leader with multiplier 2.5. `memory` changes only the trajectories saved for the next decision and `both` applies the change in both rounds. These four all use the predicted contact features. No variant looks at success flags or true poses. A change to the saved trajectories can alter a later decision even when the current winning action stays the same.

## Reproduce

From the repository root the first command checks the tables alone. To verify the underlying trajectories use the second block with the [simulation dependencies](../../../docs/push-t-pro.md#2-prepare-a-linux-environment). Remove `--verify-only` and choose a fresh output directory to run the controller again on CUDA.

```bash
python -m experiments.tempo.extra_report diversity
```

```bash
python tools/artifacts.py fetch tempo-development tempo-pace tempo-models tempo-diversity
python -m experiments.tempo.extra_report diversity --root results
for draw in 572923 33460029; do
  python -m experiments.tempo.diversity --draw "$draw" --verify-only zero code motion action pair steady reach memory both
done
```
