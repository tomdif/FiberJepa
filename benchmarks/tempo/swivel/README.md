# Does better contact prediction improve planning?

A small correction learned to predict rotation and translation more accurately. Using the correction throughout feedback recovered 11 starts and lost 22 of Tempo’s earlier successes at 25 commands. None of the seven interventions improved the combined result.

[Decisions](../../../experiments/tempo/swivel_trial.py) · [All starts](cases.csv) · [Counts](summary.json) · [Archive contents](../../artifacts/tempo-swivel.json) · [Download trajectories](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-swivel.zip)

The [correction](../../../experiments/tempo/swivel.py) adds 63,205 parameters to the frozen predictor. When a finger pushes a bar, an error in the estimated angle can imply a change in the center as well. The `pivot` version couples them by rotating the object about the predicted fingertip location. It also estimates finger displacement and slip. `direct` predicts the center correction separately.

Each version trained for 9,000 updates on the same [practice trajectories](../tournament/README.md) with batch size 1,536. Advance one, three, then five commands for 3,000 updates apiece. Compare predictions with the visible motion in the recorded images. The additional targets are the frozen encoder's contact codes for those images. `pose` uses the same pivot correction without the two code matching losses. All three variants retain the original code as an input. This comparison addresses the effect of adding the losses to the correction.

## Motion forecasts

Measure error on practice groups reserved from correction training. From each of four offsets, predict forward on the recorded path. A window enters the moving subset when the observed center changes by over 0.6 pixels in one step or the magnitude of its angular feature exceeds 0.025. The table uses all windows with such a change by the specified horizon. There are 24,427 at one move and 45,893 at nine. These are overlapping windows within repeated attempts. The [training records](fits.json) include every checkpoint and the unfiltered group.

| Forecast | Center, 1 move | Angle, 1 move | Center, 9 moves | Angle, 9 moves |
| --- | ---: | ---: | ---: | ---: |
| Tempo | 0.574 px | 1.058° | 4.071 px | 7.864° |
| Pivot | 0.501 px | 0.954° | 3.902 px | 7.575° |
| Direct | 0.503 px | 0.953° | 3.915 px | 7.603° |
| Pose | 0.505 px | 0.955° | 3.904 px | 7.581° |

These means compare predictions with sensor readings. Accuracy on commands the previous policy actually executed may tell little about ranking alternative pushes.

## Closed-loop results

These 16,640 development runs reuse 2,080 starts in [two draws](../development/README.md). Fit 0 of Tempo finished 988 of 1,120 on draw A and 845 of 960 on draw B by move 25. Each variant gets the same images at reset and 384 scored paths per move. Decisions can change every subsequent image. Compute time can differ.

| Variant | A by 25 | B by 25 | Both by 25 | Won / lost vs Tempo | By 30 | By 40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pivot` | 976 | 846 | 1822 | 11 / 22 | 1979 | 2040 |
| `half` | 982 | 842 | 1824 | 13 / 22 | 1981 | 2047 |
| `local` | 982 | 842 | 1824 | 10 / 19 | 1986 | 2047 |
| `closing` | 987 | 843 | 1830 | 3 / 6 | 1981 | 2043 |
| `start` | 985 | 846 | 1831 | 13 / 15 | 1983 | 2046 |
| `pose` | 985 | 843 | 1828 | 12 / 17 | 1979 | 2040 |
| `direct` | 980 | 847 | 1827 | 12 / 18 | 1976 | 2039 |
| `zero` | 988 | 845 | 1833 | 0 / 0 | 1979 | 2046 |

The win and loss columns use the 25-command grade on paired starts. Later endpoints use the same path with an extension after move 25. In `summary.json` the separate `curve_vs_recovery` field pairs these paths with a controller that extends at 16. These comparisons are exploratory. Repeated use of these puzzles and selecting among many proposals can exaggerate gains.

`half` scales the pivot update by half. `local` uses it for the first three predicted moves and `start` for the first move only. `closing` activates it when at most five moves remain to entry. `zero` reproduces every 25-command prefix of the original controller. All use the same proposal mechanism, learned clock and cost function. Changing a motion forecast can alter the next round of proposals.

## Reproduce

From the repository root the first command checks the tables alone. To verify the underlying trajectories use the second block with the [simulation dependencies](../../../docs/push-t-pro.md#2-prepare-a-linux-environment). Remove `--verify-only` and choose a fresh output directory to run the controller again on CUDA.

```bash
python -m experiments.tempo.extra_report swivel
```

```bash
python tools/artifacts.py fetch tempo-development tempo-pace tempo-models tempo-swivel
python -m experiments.tempo.extra_report swivel --root results
for draw in 572923 33460029; do
  python -m experiments.tempo.swivel_trial --draw "$draw" --verify-only pivot half local closing start pose direct zero
done
python -m experiments.tempo.target_fits swivel --weights
```

For an independent refit, use the same [training environment](../tournament/README.md) and a fresh output folder.

```bash
python tools/artifacts.py fetch tempo-tournament tempo-models
python -m experiments.tempo.swivel_fit pivot direct pose --steps 9000 --out scratch/swivel
```
