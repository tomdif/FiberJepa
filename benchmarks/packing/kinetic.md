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
