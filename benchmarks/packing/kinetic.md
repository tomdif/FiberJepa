# Can a multimodal model take the place of the specialized hand model?

The [sparse controller](chunks.md) used a local dynamics model trained on three-cube play. Here the control network is a [shared seven-system extension](../multimodal/motor.md) of the released [thirteen-source checkpoint](../multimodal/thirteen.md). The packing tasks never enter the training set. Of the cube sources only the original **single-cube** demonstrations train these weights. The same simulated arm recurs. This is transfer to another object count, with explicit object state and a manually designed planner.

## How it acts

Load the same 5,244,250-parameter file at all five sizes. Give the motion model the measured wrist position, yaw, opening, six joint positions, contact signal and two previous actions. Mask the gripper velocity, which is missing from the official state. At each observation form one context. Branch from it to evaluate alternative actions without changing the history. Apply three rounds of inverse correction for each command. Advance the recurrent forecast with only the selected command. Repeat until eight commands are committed. Use the previous controller's command caps to initialize and scale the correction. If an object decision is due within a burst, finish with zero commands.

The higher-level [transport policy](../../experiments/packing/transport.py) sees the whole state and goal table, chooses the object, checks clearances and decides when to open or close the gripper. It still has explicit knowledge of the task. There are no cameras, microphones or speech prompts in this test. [The planner](../../experiments/packing/kinetic.py) loads no specialized cube weights. [Tests](../../tests/test_kinematics.py) compare the incremental calculations with the full public forecasting path.

## Development

Use group 42, development index 6 and all five tasks. Joint passed all five each at two, four, eight and sixteen cubes. The total commands by size were 672, 1,367, 2,614 and 7,121. It detected two missed grasps across the twenty episodes. No further adjustment to inverse correction followed this pilot. Earlier results from the independent [controller study](chunks.md) were available when designing this one.

## Registered comparison

Test Joint, Numeric and Physical at motor seed 0. The controls use exactly the same planner, draws, sensors and recurrent architecture. Numeric receives no observation embedding and no embedding prediction loss. Physical receives the observation embedding but has no embedding prediction loss. No action from another policy enters the trajectory. Use the existing 400 sparse-feedback starts at each of the five sizes so all systems can be compared episode by episode. Replay every command from reset with the policy absent. On the first group also reconstruct every complete proposal from the saved observations, even the unused actions beyond the first goal hit.

**Primary measure** is commands saved by Joint relative to Numeric on the 320 full sixteen-cube rearrangements (tasks 2–5). Charge timeouts all 3,000 commands, show success counts alongside, use 20,000 paired resamples stratified by task and report a two-sided 95% percentile interval. Attribute a benefit only if command use drops with an interval excluding zero and the observed count of successes does not fall. This safeguard cannot establish identical underlying success probabilities. Report differences against Physical, the specialist and the linear controls as secondary comparisons. Use the same first-hit convention throughout. No score in this study tests release at rest.

[Locked sources and weights](kinetic.json) · [Run and replay](../../experiments/packing/kinetic_study.py) · [Common network](../../fiberjepa/kinematics.py)

## Two and four cubes

The three new systems solved every start at these two sizes. The two smallest sizes already show a distinction between gaining from a learned response and gaining from the additional embedding objective. We changed nothing in the high-level planner. All 491,108 commands from the three new systems were replayed in the simulator. For 300 of these 2,400 episodes we additionally reconstructed every proposed action, including unused suffixes.

| Cubes | Model | Successes | By half budget | Commands | Observations | Detected misses |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | Joint | 400 | 400 | 51,855 | 6,633 | 0 |
| 2 | Numeric | 400 | 400 | 51,641 | 6,612 | 0 |
| 2 | Physical | 400 | 400 | 51,864 | 6,629 | 0 |
| 4 | Joint | 400 | 399 | 112,037 | 14,172 | 54 |
| 4 | Numeric | 400 | 399 | 111,947 | 14,166 | 65 |
| 4 | Physical | 400 | 400 | 111,764 | 14,142 | 48 |

Against the earlier [GripJEPA controller](chunks.md), Joint saved 2.78 commands [2.45, 3.12] per start at two cubes and 3.21 [1.47, 4.60] at four. The hand-designed high-level rule was common to both. Against Numeric, Joint used **0.54 extra** [0.33, 0.75] at two cubes and 0.23 extra [−1.02, 1.32] at four. The second result is inconclusive. Neither difference against Physical excluded zero.

[Two cubes](kinetic2.json) · [Trials](kinetic2.csv) · [Data](../artifacts/packing-kinetic-2.json) · [Four cubes](kinetic4.json) · [Trials](kinetic4.csv) · [Data](../artifacts/packing-kinetic-4.json) · [Weights](../artifacts/multimodal-motor.json)

## Eight cubes

| Model | Successes | By half budget | Commands | Observations | Detected misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Joint | 400 | 394 | 211,308 | 26,590 | 65 |
| Numeric | 400 | 396 | 211,877 | 26,671 | 71 |
| Physical | 400 | 394 | 211,661 | 26,631 | 51 |

The shared model saved 7.99 commands [4.98, 10.96] per start compared with the three-cube specialist and 188.06 [174.87, 201.55] compared with the fitted linear response. The advantage fell to 1.42 [−2.57, 5.57] against Numeric and 0.88 [−2.82, 4.60] against Physical. Both of those intervals include zero. All 634,846 commands were replayed. The additional reconstruction check covered 150 episodes.

[Report](kinetic8.json) · [Trial records](kinetic8.csv) · [Inputs, proposals and replay receipts](../artifacts/packing-kinetic-8.json)

## Twelve cubes

| Model | Successes | By half budget | Commands | Observations | Detected misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Joint | 400 | 397 | 363,263 | 45,623 | 8 |
| Numeric | 400 | 399 | 359,557 | 45,166 | 4 |
| Physical | 400 | 397 | 361,565 | 45,406 | 4 |

Joint saved 15.90 commands [12.51, 18.87] per start versus the three-cube specialist. **Numeric saved 9.27 [6.29, 12.64] versus Joint** and Physical saved 4.25 [0.62, 7.92]. The more accurate eight-step prediction on the [fixed FIR trajectories](../multimodal/motor.md#transfer-to-sixteen-cubes) did not translate into faster control here. These 1,200 trials account for 1,084,385 replayed commands and another 150 reconstructed episodes.

[Report](kinetic12.json) · [Trial records](kinetic12.csv) · [Inputs, proposals and replay receipts](../artifacts/packing-kinetic-12.json)
