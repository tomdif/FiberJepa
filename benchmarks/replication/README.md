# Does aligning the table help?

Moving a camera can change what an action means in the image. A push along the table's x-axis might look diagonal. Can a controller recover the original axes from the visible edges of the table?

[Protocol](protocol.md) · [Registration](lock.json) · [60 object and camera pairs](settings.json) · [2,400 tasks](cases.csv) · [RGB transform](../../experiments/replication/rectify.py) · [Analysis](../../experiments/replication/analyze.py)

The [first study](../transfer/README.md) tests individual changes and their combination on a fixed set of shapes and views. This independent sample extends the comparison to 60 unfamiliar combinations of shape and camera. Its [protocol](https://github.com/tomdif/FiberJepa/commit/752a5b5) and [sample](https://github.com/tomdif/FiberJepa/commit/ebdfba8) were posted before examining the first study's success rates or scoring this sample.

**The advantage over smooth proposals in the first study did not replicate with raw images.** All three corresponding intervals include zero. Correcting the view from a single RGB goal image raised Fiber from **86 to 1,454 successes**. After correction its paths beat both straightened and smooth controls. The remaining comparison with a simple static conversion does not resolve the contribution of the learned inverse.

![All 60 pairs improve under alignment. With alignment the interval excludes zero against Chord and Smooth.](../../docs/assets/replication.svg)

[Trial outcomes](trials.csv) · [Observations and calibration](observations.csv) · [Run identities](receipts.csv) · [All statistics](summary.json) · [Replay archive](https://github.com/tomdif/FiberJepa/releases/download/research-v1/replication-runs.zip) · [Figure source](../../experiments/replication/figure.py)

## How the correction works

1. Locate gray pixels along the border in **one goal image**. Use their diagonal extremes to get four approximate corners. Fit a line to the middle of each side. Ignore the corner caps.
2. Intersect adjacent lines. Estimate the projective transform between the four intersections and the expected positions of the borders on a square table.
3. Apply that one transform to the goal and each new frame for the rest of this episode. The downstream controller is frozen. If the estimate fails, keep the raw view and count the failure.

The estimator receives only RGB pixels. It assumes the table is square, has visible gray edges at known distances from the sides, and is close enough to upright in the image to tell the corners apart. The fitted matrix never uses the camera parameters stored by the evaluator. The contacts still use the physical shape. The predictor still assumes a T.

## Paired comparisons

The four planners are [Fiber, Chord, Smooth and Static](../transfer/README.md#what-changes-in-this-experiment). Each gets both views on every start. Each uses the same search inputs within an image condition. Each trial includes 25 commands, with ten consecutive steps of stability required. Each of the eight combinations has 7,200 attempts on 2,400 distinct starts. The same three frozen fits repeat every start.

The comparison of **Fiber against the other planners** measures the choice of proposals within an image condition. The comparison of **raw and rectified Fiber** measures the complete image transform, including interpolation. The latter does not isolate a planning improvement.

| Inputs | Fiber | Straightened (Chord) | Smooth | Static conversion |
| --- | ---: | ---: | ---: | ---: |
| Raw | 86 (1.19%) | 71 (0.99%) | 103 (1.43%) | 103 (1.43%) |
| Aligned | **1,454 (20.19%)** | 871 (12.10%) | 1,058 (14.69%) | 1,399 (19.43%) |

All 57,600 planned attempts ran and replayed. The [locked analysis](../../experiments/replication/statistics.py) resamples 60 whole shape and camera pairs 50,000 times. Each sampled pair keeps all 40 starts, all three training fits, both input conditions and all four planners. The percentile intervals have nominal coverage of 99.286% per comparison after a Bonferroni correction for seven comparisons. Reported changes are in percentage points. Wins and losses count paired attempts. The final column counts pairs where the first condition had more, equal or fewer successes out of 120.

| Comparison | Change | Interval | Wins / losses | Pairs + / = / − |
| --- | ---: | ---: | ---: | ---: |
| Raw Fiber − Chord | +0.21 | [−0.25, +0.68] | 66 / 51 | 19 / 27 / 14 |
| Raw Fiber − Smooth | −0.24 | [−0.79, +0.29] | 63 / 80 | 16 / 23 / 21 |
| Raw Fiber − Static | −0.24 | [−0.76, +0.25] | 61 / 78 | 15 / 24 / 21 |
| Aligned Fiber − Chord | **+8.10** | [+6.40, +9.88] | 862 / 279 | 58 / 2 / 0 |
| Aligned Fiber − Smooth | **+5.50** | [+3.61, +7.40] | 778 / 382 | 50 / 2 / 8 |
| Aligned Fiber − Static | +0.76 | [−0.50, +2.03] | 529 / 474 | 32 / 6 / 22 |
| Aligned Fiber − raw Fiber | **+19.00** | [+16.06, +22.04] | 1,399 / 31 | 60 / 0 / 0 |

### What changed, and what still fails?

- **Coordinate error.** Before moving, the estimated change in object position missed the true displacement by a median of 72.18 table pixels. After correction this fell to 0.28 pixels. The count above 20 pixels fell from 2,286 of 2,400 starts to zero. The transform fit all 2,400 images with a worst corner error of 0.122 pixels or less. A visible, high-contrast square board makes this unusually tractable.
- **Reaching the goal.** Even on aligned inputs, 3,427 of 7,200 Fiber attempts never entered tolerance. Another 2,281 first entered too late to finish the hold. Of the 1,492 that entered by command 16, 38 failed to hold. More accurate sensing still leaves the problem of moving an unfamiliar shape quickly.
- **Variation across fits.** For seeds 0, 42 and 3072 the aligned Fiber counts were 467, 493 and 494 out of 2,400. Static scored 484, 459 and 456. Its lead on one fit and the interval above argue for caution when attributing the remaining difference.
- **Scope.** These results apply to this sampler and the three trained models. The controlled task is planar with matched friction, known wall dimensions and limited camera rotation. New rooms, arbitrary shapes or a physical robot require new evidence.

## Reproduce

To check the published results from a fresh checkout, use the [development installation](../../README.md#try-it-on-cpu). The first command verifies the compact tables. The next two retrieve the command archive and recompute the grades from the poses.

```bash
python -m experiments.replication.analyze
python tools/artifacts.py fetch replication-runs
python -m experiments.replication.analyze --traces results/replication
```

Use the [Pro setup](../../docs/push-t-pro.md#2-prepare-a-linux-environment). A new local output directory keeps the registered public records available for comparison. Preflight checks use 16 separate development settings and never select a model.

```bash
source scripts/pro_env.sh
python tools/fetch_pro.py
python -m experiments.replication.preflight
python -m experiments.replication.run run --root results/my-replication
python -m experiments.replication.run replay --root results/my-replication
python -m experiments.replication.analyze --traces results/my-replication --out reports/my-replication
```

Each trial records all commands, the pusher and block trajectories, visual observations, target, search scores and brake overrides. The rectified trials also retain every fitted matrix and any failed calibrations. All arms replay in the same physics kernel before the runner saves each record. The separate analysis checks the hashes and timestamps, recomputes success from the saved poses, verifies the ten-step holds in a second way and verifies paired observations across planners.
