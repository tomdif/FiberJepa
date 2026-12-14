# New draws for testing the local contact model

Can a shared controller improve on smaller bodies without losing its other skills? Separate the effects of reading the angle, more steps, different examples and two signed features. Use the [fixed training procedure](training.md) and the same deployment settings at both observation intervals. The `signed` continuation is the primary experimental policy. Report it even if another policy does better. Earlier experiments on these kinds of objects motivated this work.

## Physical tasks

Use a fresh draw of the [25-command generator](../outlines/design.md) with seed 673104826. Use the first qualifying samples in order, with independent streams by body and motion. Repeat each solution after restoring the goal, requiring that it hits by 25 and that its final state agrees. Preserve initial exclusions, bounds, the four motion categories, the angles, the position thresholds and the built-in collision shapes. These are new tasks in familiar object families. The added practice includes related bodies with continuously varied dimensions, and therefore cannot establish generalization to wholly new shapes.

| Object | Translate | Turn | Translate and return | Turn and return |
| --- | ---: | ---: | ---: | ---: |
| Standard T | 256 | 256 | 256 | 256 |
| Short T | 128 | 128 | 128 | 128 |
| L | 128 | 128 | 128 | 128 |

Expose each task in the native view and the same physical scene in a [changed camera view](../../../experiments/shared/outline_camera.py). The camera uses the original generator with a body index offset of 10 to draw different poses. Retain the entire board. Check for repeated images against the earlier generated sources and against the other draws in this study.

Present each L task once more reflected left to right. Flip the goal, initial and subsequent images exactly by reversing the image columns. Negate horizontal commands in the environment before the physics step. A mirrored copy of the witness must then produce the same native states. This changes how a corner and its movement appear while holding the underlying problem fixed. The controller never sees the transformation, a camera matrix, a simulator position, an identity, a time limit or a contact flag. A difference in success also depends on proposals and visual features. It cannot be attributed solely to the contact model.

## Other skills

For each archive use 512 more episodes with unique initial families outside the earlier [Combined](../combined/design.md) and [outline](../outlines/design.md) samples. Preserve the original eligibility and difficulty definitions. Draw the difficult half first so that uncommon qualifying cases cannot be depleted by ordinary sampling. Randomly order all eligible difficult episodes, take the first 256, and choose a qualifying start uniformly within each episode. Then randomly order the unused episodes and select 256 with a random 25-command span. Use seed 543106674 for Cube and 863512269 for Reacher. Check episode, row and initial family against the previous draws.

Use the same [route generator](../../../experiments/shared/combined_rooms.py), with 128 draws in each of four groups, in each of TwoRoom and FourRoom. Use seeds 541507960 and 623170974 respectively. Check that the supplied route can still solve the task in a second simulation. No route or commands from a source file are sent to the policy.

The resulting 4,096 physical tasks include 2,048 pushes, 1,024 routes and 1,024 archive cases. There are 2,560 additional presentations of the same pushes. Lock the exact draws, inputs, weights, methods, clocks, thresholds and analysis before any policies operate on the new cases. Only full data enter the report.
