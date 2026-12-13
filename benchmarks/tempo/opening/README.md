# Is one different opening move enough?

Changing just the first search produced **16 wins and 12 losses** against Tempo over 2,080 practice starts. In ten of the wins the object began to move at the same time as before. Even a tiny change to the first command can affect the next image and all later decisions.

[Decisions](../../../experiments/tempo/opening.py) · [All starts](cases.csv) · [Counts](summary.json) · [Archive contents](../../artifacts/tempo-opening.json) · [Download trajectories](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-opening.zip)

For `one` we use the [Rally generator](../rally/README.md) for the first decision. The next decision switches back to Tempo. Warm starts, action history, the deadline and the random number stream continue across the switch. `three` extends this to the first three decisions. Each of the remaining interventions changes at most one search.

- `mixed` uses Rally for 36 initial proposals and `contact` uses the [impact model](../impact/README.md) for 36. Continuations use the original flow.
- `check` adds the [paired continuation network](../tournament/README.md) to rerank the best 32 paths at weight 20. `together` combines that change with Rally for both proposal stages.
- `none` never switches and reproduced all 2,080 original 25-command prefixes.

## Closed-loop results

These 14,560 development runs reuse 2,080 starts in [two draws](../development/README.md). Fit 0 of Tempo finished 988 of 1,120 on draw A and 845 of 960 on draw B by move 25. Each variant gets the same images at reset and 384 scored paths per move. Decisions can change every subsequent image. Compute time can differ.

| Variant | A by 25 | B by 25 | Both by 25 | Won / lost vs Tempo | By 30 | By 40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `one` | 987 | 850 | 1837 | 16 / 12 | 1972 | 2043 |
| `three` | 988 | 848 | 1836 | 15 / 12 | 1983 | 2040 |
| `mixed` | 982 | 851 | 1833 | 17 / 17 | 1986 | 2045 |
| `contact` | 988 | 849 | 1837 | 19 / 15 | 1980 | 2043 |
| `check` | 985 | 846 | 1831 | 10 / 12 | 1984 | 2046 |
| `together` | 986 | 847 | 1833 | 18 / 18 | 1982 | 2040 |
| `none` | 988 | 845 | 1833 | 0 / 0 | 1979 | 2046 |

The win and loss columns use the 25-command grade on paired starts. Later endpoints use the same path with an extension after move 25. In `summary.json` the separate `curve_vs_recovery` field pairs these paths with a controller that extends at 16. These comparisons are exploratory. Repeated use of these puzzles and selecting among many proposals can exaggerate gains.

## Did contact happen sooner?

The [paired records](progress.csv) and [movement counts](progress.json) use simulator measurements **after** evaluation. We mark the first move on which the center has shifted more than two board units from its starting point. This is a proxy. A glancing touch can rotate the object without moving the center much.

| Comparing `one` with `none` | Earlier movement | Same step | Later movement | Entry changed by one step |
| --- | ---: | ---: | ---: | ---: |
| 16 wins | 2 | 10 | 4 | 9 |
| 12 losses | 1 | 9 | 2 | 5 |

With a five-unit threshold only two wins had earlier movement. At ten units five did. Of the 16 wins, the original plan at command 16 missed the position tolerance alone in six, rotation alone in five and both in five. The contrast identifies timing, without isolating the effect of the direction of a push from later replanning.

Across both draws, 149 original successes finished at exactly 25. All 247 original misses had failed to enter by 16. The [audit](../../../experiments/tempo/opening_audit.py) pairs starts and checks the timing events against the graded cases. In `progress.csv`, `outside16` equals 0 inside, 1 outside in position, 2 outside in angle and 3 outside in both. Missing events use −1.

## Reproduce

From the repository root the first command checks the tables alone. To verify the underlying trajectories use the second block with the [simulation dependencies](../../../docs/push-t-pro.md#2-prepare-a-linux-environment). Remove `--verify-only` and choose a fresh output directory to run the controller again on CUDA.

```bash
python -m experiments.tempo.extra_report opening
```

```bash
python tools/artifacts.py fetch tempo-development tempo-pace tempo-models tempo-tournament-fits tempo-impact tempo-opening
python -m experiments.tempo.extra_report opening --root results
for draw in 572923 33460029; do
  python -m experiments.tempo.opening --draw "$draw" --verify-only one three mixed contact check together none
done
python -m experiments.tempo.opening_audit --root results
```
