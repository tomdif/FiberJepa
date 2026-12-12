# Do contact paths transfer to new shapes and views?

A model learns to push a T while looking straight down. We put a different block on the table and move the camera. Can the same model still choose a useful route to the object?

![The first registered task shown with each of the four shapes and three cameras. The colored block starts on the right, the dashed outline marks the goal and a blue circle represents the pusher.](../../docs/assets/transfer.svg)

*Diagram of [task 0](cases.csv) generated from the registered geometry. The policy gets two RGB images. This illustration places the goal on the same diagram as the start and omits the goal-image pusher.*

[Prospective protocol](protocol.md) · [Frozen inputs](lock.json) · [240 paired starts](cases.csv) · [Planner implementations](../../experiments/transfer/planners.py) · [Offline analysis](../../experiments/transfer/analyze.py)

## What changes in this experiment?

The task asks the pusher to move and turn a rigid block. There are only **25 commands**, including ten consecutive steps inside the target tolerance. The block must arrive by command 16 to have a chance. Each trial lasts 2.5 simulated seconds.

Each controller uses the same encoder, motion predictor, training trajectories, visual measurements, score, search budget and refinement. The only experimental change is how to propose the first 144 of the 192 candidate sequences. There are 48 warm starts and a second round of 192 candidates. The controller always scores 384 plans per step, including when the common braking rule takes precedence.

- **Fiber** plans approaches around and into the object. It uses the learned response to convert an entire path to commands.
- **Chord** shares the same predicted endpoint under free motion. Averaging the first 12 commands while keeping the last two removes most of the route information. The [protocol](protocol.md) explains the equality.
- **Smooth** proposes smooth random commands. It has the same learned evaluator and subsequent refinement.
- **Static** draws the same approaches as Fiber and converts them to commands with a single gain matrix. It tests how much the history-dependent inverse adds.

All fits learned from the same original T play data. The new mallet, elbow and step have the same area as the T but different footprints, centers of mass and moments of inertia. [Rendering and collision](../../experiments/transfer/scene.py) use the same two rectangles per body. The planner remains unaware of the change. It still scores contact using its original T geometry.

The two new cameras change rotation, perspective, magnification and position. The new view is the same across current and goal frames of each task. The policy receives no calibration information. This makes the conversion from visual displacement to table motion a potential failure point. We measure it directly from the initial images.

## Results

**Camera changes wiped out most of the successes.** Keeping the same tight budget, Fiber solved 52.22% with the original shape and view, 16.94% with new shapes alone, 4.79% with new views alone, and **2.89%** when both changed. The primary test covers the last condition. The study has 240 independent starts, repeated across 12 conditions, 3 trained models and 4 planners. All 34,560 trials passed command replay, with no exclusions.

![Rates and counts for the four controllers. Every one falls below three percent when the shape and view change together.](../../docs/assets/transfer-results.svg)

[Download the interactive trial explorer](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-transfer.html) · [Every first entry and hold](trials.csv) · [Visual estimates](visual.csv) · [Replay receipts](receipts.json) · [Statistics](summary.json) · [Raw commands and poses](../artifacts/transfer-runs.json)

Open the downloaded HTML file in a browser. It contains all four paths for every trial and runs offline. Try the mallet in view A with training seed 0. On task **013** only Fiber completes the hold. On task **097** only Fiber misses. Switch to the overhead view to see how the block really moved. The pose display is rounded. The green streak markers use the original precision.

### What did the routes buy us?

| Planner | Joint successes | Rate | Fiber advantage in percentage points | Fiber alone / other alone in each pair |
| --- | ---: | ---: | --- | ---: |
| Fiber | 125 / 4,320 | 2.89% | Reference | — |
| Smooth | 86 / 4,320 | 1.99% | +0.90 [0.21, 1.64] | 92 / 53 |
| Chord | 58 / 4,320 | 1.34% | +1.55 [0.83, 2.34] | 98 / 31 |
| Static | 110 / 4,320 | 2.55% | +0.35 [−0.19, 0.88] | 74 / 59 |

The two [registered primary comparisons](https://github.com/tomdif/FiberJepa/commit/3db30bb) use paired 97.5% bootstrap intervals, resampling whole starts and preserving all six joint conditions and all fits. Both clear zero. The improvement over Smooth fell from 20.14 points on the original condition to 0.90 points under joint change. The exploratory comparison to Static uses a 95% interval. The data support proposing contact paths on this panel. They leave the contribution of the history-dependent inverse uncertain. Only three new outlines and two new cameras enter the primary test.

### Where did Fiber fail?

Of the 4,320 attempts, **3,921 never reached the pose tolerance**, 268 got there too late, six arrived in time but lost the hold and 125 succeeded. Even a perfect hold after each timely arrival would add just six successes. The block center never entered the 20-pixel radius in 3,631 attempts. At least one brake occurred while still outside tolerance in 392 attempts, compared with zero of 720 in the original setting. The brake flag refers to the pose before the command, up to first success. These overlapping [diagnostics](diagnostics.json) are exploratory. A brake can be useful while in motion.

| Outline | Original view | View A | View B |
| --- | ---: | ---: | ---: |
| T | 376 | 57 | 12 |
| Mallet | 215 | 43 | 14 |
| Elbow | 15 | 13 | 2 |
| Step | 136 | 38 | 15 |

Counts are successful holds per 720 attempts. The pusher can be accurately located in the image even when its movement on the table is misjudged. On the T, median pusher localization error stayed below 0.1 image pixel. The median error in the required block displacement grew from 0.19 table pixels to 45.3 in view A and 80.7 in B. For the elbow, even the original view produced rotation errors above 20 degrees on 107 of 240 starts. These measurements identify different possible failure mechanisms. The [independent study](../replication/README.md) tests an RGB-only camera correction on new drawings and new starts.

## Check the published results

The first command uses only the compact records in the checkout. Downloading the archive adds a full regrade of every pose, extra diagnostics and regeneration of the offline viewer.

```bash
python -m experiments.transfer.analyze
python tools/artifacts.py fetch transfer-runs
python -m experiments.transfer.analyze --traces results/transfer
python -m experiments.transfer.diagnostics
python -m experiments.transfer.viewer
python -m experiments.transfer.results_figure
```

## Reproduce the experiment

Use the [Pro Linux and CUDA setup](../../docs/push-t-pro.md#2-prepare-a-linux-environment) and the released weights. No play data or retraining is needed for evaluation. The existing lock identifies the model files, code and task table.

```bash
source scripts/pro_env.sh
python tools/fetch_pro.py
python -m experiments.transfer.preflight
python -m experiments.transfer.run run --root results/my-transfer
python -m experiments.transfer.run replay --root results/my-transfer
python -m experiments.transfer.analyze --traces results/my-transfer --out reports/my-transfer
```

The preflight uses a separate development seed. It compares original-T states against the upstream active-contact solver, checks the renderer and projection, pushes each physical shape and verifies the matched endpoints. The evaluator runs all four methods on the same scenes and random stream. It records 25 commands even if a trial succeeds earlier. Completed cells are checked before resuming. Each cell is replayed in the same Warp kernel before its records are accepted.

The Python analysis recomputes all successes from center and angle errors and checks each ten-step streak with two algorithms. It pairs trials on the base task. To regenerate the geometry illustration, run `python -m experiments.transfer.figure`.

This is a custom transfer experiment in simulation. It uses [JEPA Dojo](../../THIRD_PARTY.md) for the contact solver and source-pixel renderer. The original Push-T Pro task retains its own [grader and results](../pusht-pro/README.md).
