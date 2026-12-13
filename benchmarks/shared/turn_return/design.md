# Can the model place the object and still come home?

In [114 missed pushes](../diagnosis/README.md), the fingertip got near its own target 98 times, but both positions met the combined limit in just nine attempts. We test whether judging the intermediate motion of the object helps. A second objective is to make a hard, reachable test of contact control that has no previous solutions in the training videos.

## New cases

[Generation code](../../../experiments/shared/turn_return.py) uses a stationary start, an approach lasting 12 commands, a 45-command arc and an 18-command exit. The native simulator determines the final pose. Retain only trajectories with contact, two distinct images and a reproducible first hit after step 25 and by step 75. Each solution is a witness of feasibility. Its length need not be minimal. A model can solve a case earlier. No policy chooses which cases to include.

Cross two outcomes with two fingertip displacements, in equal numbers.

* **Translate** requires the block to move at least 100 units and turn at most 60°.
* **Turn** requires a rotation of at least 120°.
* In each group, the fingertip must finish either at least 140 units from its start or within 15 units of it. In the latter group the net pointing direction is a poor guide to the required motion.

The simulator board spans 512 units. Goals must keep the center of the block in [114,398] on each axis and the fingertip in [25,487]. Initial layouts, arcs, angles and exits are sampled independently per group. The public cases include the simulator reset, path, goal, hashes of both images, contact count and time of first witness success. The policy receives the initial and goal RGB images and then fresh observations and action history at its usual interval. The evaluator alone has access to hidden poses, commands used to generate the goal and the native termination flag.

A feasibility probe used seed 9938012 and 12 examples per stratum. It did not evaluate a model. We increased the generation attempt ceiling from 500 to 1,500 per requested case to allow for the less common large rotations with return. Keep the first 64 accepted cases per stratum with seed 62102763 for practice. Keep the first 256 per stratum with seed 89760116 for an independent check. Reject any overlap in start or goal hashes across these two sets. This tests combinations in the same simulator with the same object. It cannot establish camera, object or hardware transfer.

## First development screen

Use the same 3,588,993-parameter Unified policy, 641 candidates, 90 commands and five-command image feedback for all tasks. Compare [16 scoring options](../../../fiber/placement.py), including unchanged Unified. Keep the same goal features, training, proposal generator, observation schedule, action projection and number of candidate rollouts. Each variant uses the intermediate states that the learned local predictor already visits. A rule may prefer an early placement, penalize disturbance on the way back, penalize excursions beyond the image, recognize a good joint pose before the end of the plan, or combine these terms. An optional delay starts the rule after 25 commands.

Run each setting on the [128 archive practice episodes](../transfer/practice-distance.csv) and all 256 new practice scenes with fits 0, 42 and 3072. Retain every trial. To rank them, give the two panels equal weight and give success at command 90 double the weight of success at 75. That is, sum the success counts at 75 plus twice the counts at 90, counting the smaller archive panel twice. Break ties by lower total capped cost, counting the smaller panel twice, then by name. The baseline is eligible. A disappointing screen can motivate later development on the same practice sets.

The independent cases remain outside tuning. Freeze the final model, controls and analysis before evaluating any policy there. Keep all results separate from the original studies.
