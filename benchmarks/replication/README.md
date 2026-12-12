# Does aligning the table help?

Moving a camera can change what an action means in the image. A push along the table's x-axis might look diagonal. Can a controller recover the original axes from the visible edges of the table?

[Protocol](protocol.md) · [Registration](lock.json) · [60 object and camera pairs](settings.json) · [2,400 tasks](cases.csv) · [RGB transform](../../experiments/replication/rectify.py) · [Analysis](../../experiments/replication/analyze.py)

The [first study](../transfer/README.md) tests individual changes and their combination on a fixed set of shapes and views. This independent sample extends the comparison to 60 unfamiliar combinations of shape and camera. Its [protocol](https://github.com/tomdif/FiberJepa/commit/752a5b5) and [sample](https://github.com/tomdif/FiberJepa/commit/ebdfba8) were posted before examining the first study's success rates or scoring this sample.

## How the correction works

1. Locate gray pixels along the border in **one goal image**. Use their diagonal extremes to get four approximate corners. Fit a line to the middle of each side. Ignore the corner caps.
2. Intersect adjacent lines. Estimate the projective transform between the four intersections and the expected positions of the borders on a square table.
3. Apply that one transform to the goal and each new frame for the rest of this episode. The downstream controller is frozen. If the estimate fails, keep the raw view and count the failure.

The estimator receives only RGB pixels. It assumes the table is square, has visible gray edges at known distances from the sides, and is close enough to upright in the image to tell the corners apart. The fitted matrix never uses the camera parameters stored by the evaluator. The contacts still use the physical shape. The predictor still assumes a T.

## Paired comparisons

The four planners are [Fiber, Chord, Smooth and Static](../transfer/README.md#what-changes-in-this-experiment). Each gets both views on every start. Each uses the same search inputs within an image condition. Each trial includes 25 commands, with ten consecutive steps of stability required. Each of the eight combinations has 7,200 attempts on 2,400 distinct starts. The same three frozen fits repeat every start.

The comparison of **Fiber against the other planners** measures the choice of proposals within an image condition. The comparison of **raw and rectified Fiber** measures the complete image transform, including interpolation. The latter does not isolate a planning improvement.

## Evaluation status

The registered run is in progress. The analysis keeps every set of 40 starts and three fits together when resampling its shape and camera pair. We will report all seven comparisons using the [locked analysis](../../experiments/replication/statistics.py).

## Reproduce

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
