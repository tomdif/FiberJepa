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

## Evaluation status

The [registered comparison](https://github.com/tomdif/FiberJepa/commit/3db30bb) is in progress. Each of 240 base tasks recurs across four shapes, three views, three fitted models and four planners, for 34,560 trials. The main analysis includes the six conditions where both shape and view change. We will report results after all command streams have been replayed and checked.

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
