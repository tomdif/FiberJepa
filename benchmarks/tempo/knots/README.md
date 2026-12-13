# Do learned subgoals help the pusher finish sooner?

**A fixed clock did at least as well on these starts.** The event model got 1,831 of 2,080 by the deadline. The same network trained on evenly spaced intermediate frames got 1,836 and unchanged Tempo got 1,833. The best split allocation traded nine previously solved cases for twelve wins. This is weak evidence for replacing the existing proposals.

[Decisions](../../../experiments/tempo/knot_trial.py) · [All starts](cases.csv) · [Counts](summary.json) · [Archive contents](../../artifacts/tempo-knots.json) · [Download trajectories](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-knots.zip)

Imagine placing three marks on the predicted push. The first marks visible object movement, the second marks half of the observed movement along the path, and the third marks arrival or the end of the available path. A small network predicts where and when these events happen as it constructs a command sequence. It can begin steering one move ahead of a predicted event. Only the proposal generator changes. The original forward model, scoring, stopping rule, images and command limit stay in place.

[Training](../../../experiments/tempo/knot_fit.py) reuses the [practice trajectories](../tournament/README.md). Each [network](../../../experiments/tempo/knots.py) starts from the original inverse model and has 773,340 parameters. There are 2,566,342 active pre-entry decisions from 960 practice groups and 171,637 in 64 reserved groups. We fit for 12,000 updates with batches of 1,536 and use the final moving average. The [histories and input hashes](fits.json) include validation losses on every twentieth reserved decision. Event timing error at the last check averages 0.346 moves with a partially revealed, noisy action sequence. This measures a training objective. The controller starts from noise and must generate an entire plan on its own.

Movement means a center change above 0.95 image units or a change above 0.048 in the orientation unit vector. Halfway uses cumulative length of qualifying increments, scaling the orientation vector by 24.5. The endpoint is limited to first visual entry, the next 14 commands or the end of the 21-command practice record, whichever comes first. Without qualifying motion, all events use the endpoint. Each label includes 12 time, pose and motion features plus a 32-dimensional code from the frozen contact encoder. No future image is provided to the live controller.

## Closed-loop results

These 18,720 development runs reuse 2,080 starts in [two draws](../development/README.md). Fit 0 of Tempo finished 988 of 1,120 on draw A and 845 of 960 on draw B by move 25. Each variant gets the same images at reset and 384 scored paths per move. Decisions can change every subsequent image. Compute time can differ.

| Variant | A by 25 | B by 25 | Both by 25 | Won / lost vs Tempo | By 30 | By 40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `event` | 985 | 846 | 1831 | 13 / 15 | 1987 | 2045 |
| `clock` | 986 | 850 | 1836 | 13 / 10 | 1980 | 2036 |
| `pose` | 986 | 844 | 1830 | 13 / 16 | 1984 | 2042 |
| `free` | 980 | 842 | 1822 | 13 / 24 | 1980 | 2045 |
| `split` | 990 | 846 | 1836 | 12 / 9 | 1977 | 2046 |
| `start` | 981 | 847 | 1828 | 16 / 21 | 1976 | 2042 |
| `one` | 977 | 842 | 1819 | 9 / 23 | 1979 | 2045 |
| `distant` | 987 | 848 | 1835 | 10 / 8 | 1978 | 2044 |
| `none` | 988 | 845 | 1833 | 0 / 0 | 1979 | 2046 |

The win and loss columns use the 25-command grade on paired starts. Later endpoints use the same path with an extension after move 25. In `summary.json` the separate `curve_vs_recovery` field pairs these paths with a controller that extends at 16. These comparisons are exploratory. Repeated use of these puzzles and selecting among many proposals can exaggerate gains.

The first four rows replace all 72 learned proposals and the learned continuation. `event` supervises all three landmarks, `clock` uses rounded thirds of the same time interval, `pose` drops the embedding loss, and `free` drops both auxiliary losses while keeping the steering branch. `split` replaces only 36 initial proposals, `start` all 72 initial proposals, and `one` the initial and continuation proposals on the very first decision only. `distant` gates the 36-slot split on estimated approach distance above 79. `none` reproduces the original choices through the strict limit. All are fit 0.

## Reproduce

From the repository root the first command checks the tables alone. To verify the underlying trajectories use the second block with the [simulation dependencies](../../../docs/push-t-pro.md#2-prepare-a-linux-environment). Remove `--verify-only` and choose a fresh output directory to run the controller again on CUDA.

```bash
python -m experiments.tempo.extra_report knots
```

```bash
python tools/artifacts.py fetch tempo-development tempo-pace tempo-models tempo-knots
python -m experiments.tempo.extra_report knots --root results
for draw in 572923 33460029; do
  python -m experiments.tempo.knot_trial --draw "$draw" --verify-only event clock pose free split start one distant none
done
python -m experiments.tempo.target_fits knots --weights
```

To refit into a fresh directory, fetch `tempo-tournament` and `tempo-models` and run `python -m experiments.tempo.knot_fit event clock pose free --steps 12000 --out scratch/knots` on CUDA. Checkpoint names are protected against replacement.
