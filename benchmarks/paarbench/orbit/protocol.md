# Can a pusher plan for a rotation that it cannot see?

## Question and scope

A square looks identical after a quarter-turn. The [PAARBench evaluator](https://github.com/ThomasWalker1/PAARBench/blob/0695d8e0649575ecc025a802a4ba0c9de0da4824/env/pusht/pusht_wrapper.py) still compares the two stored angles modulo a full turn. Can visiting several visually equivalent poses improve success, without feedback from that evaluator?

This is an independent controller study using the PushObj and PushObj Shift tasks and grading code. The controller uses its own model, observations, optimization and proposals. The [adaptation study](../adapter-protocol.md) is the comparison that holds the upstream checkpoint and solver fixed. No external submission is planned.

## What we knew before testing

The earlier [Covered](../frozen-protocol.md) and adaptation studies used these environments and test cohorts. We know the aggregate results, segment identities and reference records. Orbit development used the regular selection draws only. We examined misses with the simulator, including hidden poses after scoring, and changed our policy. The [development ledger](development.csv) includes shorter integration checks and complete 200-case pilots. No Orbit test-cohort rollout or scored Orbit rollout on I, small tee or square precedes this registration. This is prospective for Orbit on a previously used public suite.

The [image tracker](../../../fiber/orbit/vision.py) knows seven possible silhouettes, including the three test silhouettes, their coordinate conventions and rotational symmetries. It estimates the label from pixels. The [training loader](../../../experiments/orbit/data.py) verifies five files in the upstream multishape training release. We use supervised states, commands, velocities and shape labels from T, L, Z and + only. No image or action from a test trajectory is used for training. These are new dynamics examples with **known outlines**, a different question from generalizing to entirely new outlines in the [camera transfer study](../../tempo/protocol.md).

## Fixed procedure

1. Use the exact upstream checkout, simulator, target files, index, cohort seeds 100, 200 and 300 and original target replay. Keep all 50 scheduled segments per shape and seed, including duplicates. Initiate each scene from the upstream reset and reconstruct the goal by applying the reference trajectory in the simulator process. Check initial and goal RGB hashes against the earlier controller.
2. Send only 224 × 224 RGB start and goal images and subsequent current images to the controller. No proprioception, shape name, target actions, hidden state, event flag or clock from the simulator enters the policy. The controller can count its own commands. Advance all scenes for exactly 100 actions. Limit each component of the relative commands to [−1, 1]. Replan every command, even after an observed or recorded hit. Reset all memory between batches.
3. Test three training seeds 0, 42 and 3072, each with a planning generator initialized to 1900 per 50-scene batch. Use two rounds of 192 ten-command forecasts at every decision. Execute only the first command. All arms evaluate proposed paths with the same forecast count. The final controller and matched controls also predict the next pose once to unwrap the next image. This extra one-step prediction is not an additional action candidate.
4. Grade every fifth post-action state. The **first** joint positional error below 20 and angular error below π/9 is a hit, through command 100 inclusive. Joint error here means the Euclidean norm of four coordinates, two for the fingertip and two for the object origin. An earlier hit persists. Also report first-hit curves including the diagnostic count by 25. This task has no required hold.
5. Replay every sequence from the same reset. Require exact equality of every recorded image hash, command, upstream score and error and an independent implementation of the success predicate. Archive commands, state distances, image hashes and receipts. Do not distribute source images, state trajectories or upstream data. A pre-scoring process failure can be retried unchanged. Retain completed results. Stop and disclose an inconsistent replay or a missing test row before aggregation.

## Controllers and schedule

- **Orbit (`rim`)** estimates the target pose from the image, chooses a nearby equivalent rotation, and can try the remaining rotations. It uses the expected angular change from the last push when unwrapping new observations. For fourfold symmetry, a plausible moment from the fingertip and object displacement can set the visit order. It can reposition away from a stalled contact. The score accounts for the projected corners at the board edge.
- **Fixed rotation (`locked`)** uses the same planner, input stream, predictor and budget throughout. It keeps the initial choice among equivalent targets. It still unwraps each new image. On asymmetric objects the target rule is identical in the two arms.
- **No embedding loss (`motion`)** runs the full Orbit controller with matched separately trained models. The only training change is a zero coefficient on the future embedding prediction loss. Supervised motion targets and representation regularization remain active.
- **Initial version (`standard`)** uses the original search and measured-image unwrapping, including visits to equivalent targets. This comparison combines multiple changes.

Use the [registered schedule](lock.json) for all four methods. There are 450 Shift draws and 600 regular draws per fit, 12,600 scored trials in total. Fits, planners, checkpoints and replays do not create additional independent puzzles.

## Analysis

The single primary comparison is Orbit minus Fixed rotation on **PushObj Shift at 100 commands**. For each scheduled draw average success over the three fits before differencing. Within each of I, small tee and square resample source episodes with replacement, retaining all sampled offsets and repetitions. Compute the difference in each shape's mean and average the three differences. Report the 2.5th and 97.5th percentiles of 20,000 draws with PCG64 seed 492317. A lower bound above zero supports an advantage of testing multiple equivalent rotations on this panel. Failure to separate does not establish equivalence.

Record paired gains and losses over individual trials. Report each shape and fit, comparisons to the training control, the initial version, Covered and the published Frozen and AdaJEPA v2 rows. Also report the regular panel and the sensitivity excluding sources shared with selection. These analyses are descriptive. The intervals condition on these particular shapes, training runs and planning seed. They do not measure uncertainty over additional object families. Performance in these simulator tasks cannot establish physical robot reliability.
