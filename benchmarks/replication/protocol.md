# Replication on sampled shapes and views

**Plan recorded during the [fixed-panel study](../transfer/protocol.md), before examining its outcomes or scoring any replication task.** This study has its own task and search seeds. It leaves the first experiment and both of its primary comparisons unchanged. It tests a specific idea about a shared weakness. If the camera moves, an apparent movement to the right in the image might correspond to motion down and to the right on the table.

## Which claims can the experiment support?

1. How often do the contact proposals help across a larger sample of shapes and cameras?
2. Can estimating the board coordinates from its visible edges improve transfer, with the model and command budget fixed?
3. Does a different proposal with the same predicted endpoint work just as well? How much does the learned temporal inverse add on top of path geometry?

Pair all four [registered planners](../transfer/protocol.md#four-planners-one-scoring-model) with two ways to present the same images. The **raw** condition is a direct replication. The **rectified** condition uses the gray walls visible in the goal image to estimate the four corners of a square table. A planar perspective transform maps both the current and goal frames into the nominal overhead frame. Estimate the transform separately for each episode. No camera parameters, object identity, subsequent frames or simulator coordinates are available to the estimator. Assume known board dimensions, visible gray borders and modest camera roll so the four edges can be ordered. Use the identity map on a failed fit and count it. Report rectification errors against the known camera after scoring.

The comparison between planners always uses identical preprocessing. The rectification comparison measures a change to preprocessing, including the effects of interpolation. It is separate from the proposal comparison. No planner receives ground truth. No learning, adaptation of the contact model or post-selection of tasks is permitted.

## Inputs and sampling

Use the three original frozen Pro checkpoints, trained on 380,000 T transitions, and the exact [controller](../../experiments/transfer/planners.py) from the fixed-panel study. Use the same active contact solver, render pipeline, 224 × 224 inputs, T-based contact predictor and 42-pixel moment filter. Use the same 384 scored proposals per action, 14-step horizon, 25 commands at 10 Hz and first ten consecutive observations within 20 table pixels and 20 degrees. Record all 25 steps even after success. An early entry alone is insufficient.

Draw **60 new shape and camera pairs** using PCG64 seed 92360174. For each pair draw **40 new tasks**. Keep the 2,400 tasks fixed across all methods, preprocessors and model seeds. Each pair has its own motion-planning random seed. Match the entire stream across the eight systems and three fits within that pair. Check that the raw goal and starting images match across all 24 runs. Check processed inputs, estimated transforms and visual estimates across all planners and fits within each preprocessing condition. Each condition has 7,200 measurements. There are 57,600 trials in total.

- **Shape.** Uniformly sample a feasible integer tuple for two touching rectangles. The upper width is 80–132 in increments of two, height 24–48. The lower width is 24–68 in increments of two and height 40–108. Require area 6,300. Sample the horizontal offset uniformly among integers with a shared edge of at least 14 pixels. Exclude the four previous shapes and any duplicate. Recompute the center of mass and inertia at unit mass. This is a limited family of flat, two-part shapes.
- **Camera.** Draw roll magnitude 5–30°, tilt magnitude 8–30°, independent uniform signs, tilt axis 0–179°, optical distance 1,250–2,200 and two shifts in −12…12. Draw the scale from 0.630…0.900 in steps of 0.001. Sample these integer grids uniformly and reject any view that clips the board or leaves less than 10 source pixels of margin. Retain the first admissible unique camera. The margin requirement changes the realized distribution.
- **Tasks.** Draw the pusher and center of mass independently for initial and goal states, conditional on valid clearances for that shape. Use the [fixed-panel rejection rules](../transfer/protocol.md#matched-tasks-and-analysis) for the start-to-goal separation. Check that the tasks differ from the original 240. Use disjoint seed 45038793 for engineering checks only.
- **Integrity.** Publish the task, source and model registry before scoring. Replay every action stream and require the same states. Report technical problems and missing runs. Do not replace failed outcomes. Keep every numerical command, pose, visual reading, hold time and fitted transform.

## Scoring and uncertainty

The estimand is average held success over this sampler and the three particular training fits. Average over all 40 tasks and three fits **within each shape and camera pair** before inference. Use 50,000 paired bootstrap resamples of the 60 pairs, PCG64 seed 17140723. Preserve all 40 starts, three fits, both image conditions and four planners within a resampled pair. The 57,600 individual measurements do not constitute independent replicates. Resampling estimates variation across the sampled pairs including their finite sets of starts. It cannot cover other contact physics, unobserved types of sensor noise or new training sets.

Use the same draws for **seven two-sided contrasts**. Compare Fiber to Chord, Smooth and Static separately on raw and rectified inputs. Also compare rectified Fiber to raw Fiber. Report the differences in percentage points, matched wins, losses and ties, and percentile intervals with coverage 1 − 0.05 / 7 per contrast. Regard a positive lower bound as evidence for an advantage in that comparison. Report every contrast, including negative results. A confidence interval containing zero does not establish equivalence.

First entry, attainment by command 16, cases that enter and then leave tolerance, per-fit success, distribution across shape and camera pairs, and changes in other planners under rectification are descriptive. The images describe a perfect planar simulator with a high-contrast square border. A benefit from rectification here does not imply that the same image processing will work in a real room.
