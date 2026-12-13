# Can the robot free an L from a corner?

The original [25-command study](../protocol.md) samples ordinary starts. A single difficult development example motivated a separate question. How well can a controller move a long L that starts against two walls? This is an additional stress test of recovery under a longer time allowance. The original budget and study stay unchanged.

## What we know before testing

We studied one wedged object in the ordinary development set, including a privileged search for feasible paths. We then collected the eight pilot groups from seed 1611173, tested candidate policies and ran separate physics probes from known contacts. These pilots influenced all choices here. We picked the `clear` variant to combine the high 80-command success of a longer slide with earlier release. This choice was made after inspecting many alternatives. The new starts and settings have been generated and checked for validity. No arm has produced a scored trajectory on the new panel at registration.

## Sampling

- Sample 64 new pairs of a shape and a camera with 40 starts each. Draw seed 51175291 is the first proposed seed. Reject repeats of published shape parameters, camera parameters, planning seeds or exact start and goal rows from earlier comparison panels or our development draws. The [generator](../../../experiments/tempo/corner_panel.py) reruns those checks. The shapes share a family with prior training and testing. Their individual dimensions can recur in different combinations.
- Use the same two rectangles, total area 6,300, radius-15 fingertip, action limits, warped 224 × 224 RGB views and contact solver as before. Restrict the top width to at least 96, its height to at most 40, the other width to at most 48 and its length to at least 70. Offset the second rectangle far enough to form an L with at least 14 units of overlap along the common edge. See the [exact sampler](../../../experiments/tempo/corner_set.py).
- Place both arms along adjacent walls with independently uniform gaps of 3 to 16 table units, an angle within four degrees of the corner and a random quarter turn. Draw a legal fingertip start and an ordinary random goal. Require at least twice one target tolerance between the start and goal. A target constrains object position and angle only. The fingertip can finish anywhere.
- Keep all 2,560 starts for each of the three existing model fits 0, 42 and 3072. The [settings](settings.json) and [cases](cases.csv) include the initial conditions for independent reproduction. They are hidden from the controller. Each policy receives only the current RGB image and the goal image, uses the existing board alignment and resets its history for each group.

## Five arms

The shared Tempo planner scores 384 trajectories at each decision, executes a command and replans. All five arms use the original learned weights and the same schedule. Plan for first entry by move 16. Thereafter use a 14-step rolling target, capped at move 71. The recovery rule can replace a planned action after the normal search and clears that row's warm starts when it does so. It uses image-derived shape and pose estimates. Its extra operations are outside the base search.

| Arm | First opportunity to override | Rule |
| --- | ---: | --- |
| `renew` | Never | Continue planning |
| `early` | 1 | Existing [Ratchet](../../../fiber/tempo/ratchet.py) corner routine |
| `clear` | 1 | New [Sweep](../../../fiber/tempo/sweep.py) corner routine |
| `ratchet` | 17 | Existing corner routine after the nominal entry deadline |
| `sixteen` | 17 | Same Sweep parameters as `clear` after the nominal entry deadline |

The original routine nudges a face and tries to turn around a tip. Sweep estimates the opening at both ends, prefers an uninterrupted face, presses while sliding, and moves around the other arm when the gap is large enough. It resumes planning once the gap opens or the attempt runs out of time. All constants, triggers and limits are in the [controller settings](../../../experiments/tempo/corner_trial.py). Neither method sees whether a hold was accepted. Continue for all 80 commands even after success and score only the first completed hold.

## Endpoints

1. **Primary** success by 80 for `clear` minus `early`. Both may intervene immediately. A success requires ten consecutive post-command measurements within 20 table units and 20 degrees of the goal, inclusive. The 38,400 trajectories represent 2,560 puzzles. Average the paired binary differences over the 40 starts and three fits within each pair. Resample 64 pairs with replacement 50,000 times with NumPy PCG64 seed 8710653. Use the two-sided 95% percentile interval in percentage points. A positive lower endpoint supports improvement on this sampling distribution, conditional on these predictors.
2. Report all five success curves by 25, 30, 35, 40, 50, 60, 70 and 80 commands. Report gains and losses on identical starts and fits, pair counts, total overrides, and mean completion time with misses assigned 81. Compare `sixteen` and `ratchet` with identical first 16 actions. Treat all secondary comparisons as descriptive.
3. Separately report whether either wall gap reaches a fingertip diameter. For this diagnostic take the minimum distance from any object corner to either wall on each axis, then the larger of the two values. This statistic uses true poses after execution. A diameter of clearance need not imply a correct solution.
4. Replay each action sequence from its initial state and check exact agreement of the fingertip position, velocity and object pose. Keep the results of every completed cell. A restart must validate its completed cells before resuming the missing ones. Do not change the scoring rule, parameters or panel in response to outcomes.

This is an image-driven controller with a hand-written corner routine in simulation. Its score measures a deliberately narrow family of hard starting conditions. It cannot estimate how often such a condition occurs in ordinary use or whether a physical robot can execute the same maneuver.
