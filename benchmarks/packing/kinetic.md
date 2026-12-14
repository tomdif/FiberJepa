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

## Sixteen cubes

The three shared controllers all completed 400/400 starts at this size. Every comparison includes 320 full rearrangements plus 80 easier starts. The easier task has fewer objects to move. The harder tasks leave little slack for an inefficient controller.

| Model | By 1,500 | Full rearrangements by 1,500 | Commands, all 400 | Arm observations | Detected misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Joint | 200 | 120 | 567,510 | 71,117 | 7 |
| Numeric | 202 | 122 | 563,569 | 70,627 | 5 |
| Physical | 202 | 122 | 565,858 | 70,892 | 3 |

**The primary comparison failed.** Joint needed 11.77 more commands per full rearrangement than Numeric [8.98, 14.67]. Joint also used 4.90 more [2.49, 7.39] than Physical. The same Joint system saved 28.96 [25.74, 32.26] relative to the three-cube specialist, 656.34 [627.93, 685.14] relative to the fitted linear response and 782.69 [753.37, 811.28] relative to the static gain. The last three comparisons change more than the loss. The first two give no evidence here for extra efficiency from predicting a joint embedding.

[Detailed results](kinetic16.json) · [All 1,200 trials](kinetic16.csv) · [Full traces and verification records](../artifacts/packing-kinetic-16.json) · [Reproduction](../../docs/packing.md#shared-motor-transfer)

## Five sizes together

| Motor model | First hit | By half of the budget | Total commands | Observations |
| --- | ---: | ---: | ---: | ---: |
| Joint | 2,000/2,000 | 1,790 | 1,305,973 | 164,135 |
| Numeric | 2,000/2,000 | 1,796 | 1,298,591 | 163,242 |
| Physical | 2,000/2,000 | 1,793 | 1,302,712 | 163,700 |

All 3,907,276 commands were replayed through the simulator. All proposals, including unused suffixes, were separately reconstructed on 750 episodes. On [400 of the eight-cube starts](recovery.md#results), moving a placed cube at command 200 tested the need for feedback. Both live methods restored every placement. Blindly replaying Joint's original actions restored none.

[W0's published logs](https://github.com/Skalvv12/w0/tree/bc42ea1298456a30eeb7e9664aea786e4ac87869/results) give **348/400 at eight and 108/400 at sixteen**. This project uses W0's public twelve- and sixteen-cube environments, the same first-hit goal convention and the same deadlines. We cannot replay W0's policy or reconstruct its evaluation starts from those logs. Explicit object handling, the grasp routine, training sources and search differ. The local controls isolate the motor objective more closely than that comparison.

## Eight-action planner latency

| Cubes | Parameters in checkpoint | Calls | Median ms | p95 ms | Mean ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 | 5,244,250 | 704 | 3.608 | 4.087 | 3.614 |
| 16 | 5,244,250 | 1,879 | 3.638 | 4.162 | 3.651 |

These are **full planning calls** for one robot on one Apple M3 Max CPU thread, using PyTorch 2.8.0. Each call starts with the current numeric state and goal, runs the high-level logic and returns eight proposed commands plus forecasts. Timings exclude loading, simulation, image processing and execution. The network uses a subset of the checkpoint for this task. The observations come from all ten Joint episodes on task 3, group 42, after warming up with the first two episodes. Every call is included, even when the final commands are unused. Maximum absolute deviation from the original Linux proposals was under 0.000005 per action coordinate. Replaying logged inputs measures latency and numerical agreement at those inputs. A separate physics run would be needed to assess drift over an episode.

[Every duration and input hash](planner_latency.json) · [Measurement script](../../experiments/packing/planner_latency.py) · [Measurement instructions](../../docs/packing.md#timing-the-state-planner)
