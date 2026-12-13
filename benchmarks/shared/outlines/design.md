# New outlines and camera poses

## Purpose

Check whether the improvement in [local contact prediction](../rollout/README.md) survives a different way of creating goals. Then change the camera while holding physical goals fixed, and test other rigid bodies. Keep one checkpoint per fit, one proposal budget and one policy across all five tasks. Keep the earlier Combined study and its data separate. This is a local simulation test. None of the new draws may be used to choose a policy.

## Pushes

Use [this generator](../../../experiments/shared/outline_cases.py) and seed 17439916. Each goal is the native outcome of 25 bounded motor requests. The paths contain one smooth loop with a nonlinear clock, a lateral excursion and a smaller second harmonic. This differs from both the [waypoint](../combined/design.md) and [long sweep](../turn_return/README.md) generators. Use separate RNG streams for each body and motion. Take the first qualifying samples in stream order. A verified solution is required for each task. The planner gets none of the commands, timestamps, hidden poses, contact information, variation identifiers or camera parameters.

| Native body | Variation | Translation | Rotation | Translation and return | Rotation and return |
| --- | --- | ---: | ---: | ---: | ---: |
| T | Standard | 256 | 256 | 256 | 256 |
| Short T | `small_tee`, scale 24 | 128 | 128 | 128 | 128 |
| L | `L`, scale 24 | 128 | 128 | 128 | 128 |

Keep the unmodified stable-worldmodel collision bodies and native success test. Set the standard scale option to its default 40. This simulator builds the standard T at an internal fixed scale of 30. The other two bodies use the supplied scale. They differ in size, appearance, center of gravity and inertia. These are transfers to two specified body configurations. Success differences between rows also depend on task distributions and cannot be attributed to silhouette alone. Other work in this repository has explored different shapes. Do not interpret this as the first study of alternate objects.

Translation requires at least 100 units of object motion and at most 60° of rotation. Rotation requires at least 120° on the standard T and at least 90° on the two smaller bodies. The fingertip ends at least 140 units from its start, or within 15 on the return cases. Check the endpoint margins, require contact in the witness, reject initial contact and verify the final state on a second reset after installing the goal. Record the first successful move and hashes of the initial and final images. Audit distinct native and transformed images against the other generated PushT sources.

Before deciding the generation rule, we tested how often the simulator produced valid goals with seed 381542045. At the default variation scale and 120° the short T yielded no large turns in 30,000 draws in either return condition. The L yielded two in each. We checked turn ranges at scales 24, 31 and 40. We chose 24 and 90° for the new bodies, then verified eight pilot cases per cell. These generator pilots use no policy scores. Their images can test camera geometry and implementation. They remain outside the study.

## Camera

Present each physical draw twice. One presentation uses the native images. The [second](../../../experiments/shared/outline_camera.py) uses a fixed projective view throughout the episode, including both input images and all subsequent feedback. Camera seed 90413357 is independent of path sampling. Balance clockwise and counterclockwise rotations in each cell. Choose absolute tilt uniformly from 12° to 28° in thousandths, projected bounding width before the depth change from 85% to 92% of the native frame, shifts up to two pixels per axis and two perspective coefficients in [−0.014, 0.014]. Keep all four board corners in frame. Use white padding and bilinear interpolation with a 1/32-pixel coordinate grid. The world, action coordinates and success condition stay fixed. A matched pair identifies the effect of the entire imaging change, including reduced resolution. The board edge remains a useful cue. Test raw and visually registered inputs separately.

## Other skills

Use a further 512 new episodes in each of TwoRoom, FourRoom, Cube and Reacher. Use the [earlier eligibility and routing rules](../combined/design.md) with new random streams. For the two archives also exclude the entire earlier 512-case draw by source episode, still requiring unique initial families. For the rooms use four route groups of 128 each. Require a stable witness in a second simulation and check for duplicate image pairs within each study and across draws. These are new instances in familiar environments.

## Model choices before testing

The most important new comparison changes only the local predictor, using the selected `restart_extra` fit. For the joint candidate use the preselected [proposal training and duration](../continuation/README.md), [local predictor](../rollout/README.md) and the estimator chosen by the [online calibration rule](../adaptation/design.md). Use the existing visual [board estimator](../../../fiber/contour/board.py) when a reliable transformed square is visible. Apply the same check in every environment. Test learned and geometric path construction, exact command-sum projection, the local score and visible registration with explicit controls. Account separately for additional training, timing and planning cost. Publish an exact analysis rule, input hashes and runnable code before computing any policy results on these draws. The preselected model remains the study subject even if a simpler component wins.
