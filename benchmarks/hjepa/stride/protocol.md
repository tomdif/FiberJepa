# Can a faster pickup retain the full-budget score?

**Main test.** Compare the original and retimed Fiber controllers on 100 reserved starts drawn from the same pickup task family as [H-JEPA’s Cube evaluation](../README.md). Run the released H-JEPA L4 and LeWM planners on the same starts. Report the 50 public tasks separately. This is a custom extension and an earlier-deadline analysis, without a claim to an official 15-step score.

[Panels](panels.json) · [Development](development.json) · [Registration](lock.json) · [Controller](../../../experiments/stride/phase.py) · [Controls](../../../experiments/stride/policies.py)

## Before the comparison

The 50 public cases produced 150/150 at 30 commands but only 4/150 by 15, versus 79/150 for the released H-JEPA planner at 15. We knew those results. We tried 16 timing rules with one model fit on 40 different starts, all outside the training, public, audit and extra episodes for this task. The released solvers also had a two-row plumbing test on this development panel. No validation outcomes informed those changes.

The chosen rule, **clasp5**, solved 38 of 40 development cases by 10 and all 40 by 15. Its mean was 9.325 commands with failures charged 30. We preferred this rule to the slightly quicker dwell4 because it avoids an extra stationary phase. We retained both. All of these are exploratory observations.

The first sweep used a working copy of the controller. We compared the executable inference statements against the published implementation and reran the chosen rule twice from that source. The same weights, source rows and first hits occurred in all three runs. Ten of the five-axis command values differed, on command 11 of cases 0 and 22 only, with maximum absolute change below 0.000083. Those differences recurred even between the two public-source runs. See the [full comparison](development.json). The registered evaluation uses the public code and archives every action. Its interpretation does not require identical floating-point values across devices.

## Sampling and grading

Start from the OGBench single-cube expert archive. The [selector](../../../experiments/stride/panel.py) locates first lift above the initial height by 2 cm. Trace back to the start of the uninterrupted contact run at or before lift using a threshold of 0.5. Take 20 frames beginning ten steps before contact. The two images are frame zero and frame 19, as in the [upstream sampler](https://github.com/kevinghst/H-JEPA/blob/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7/h_jepa/scripts/generate_dataset_eval_trajs.py#L226-L294) and evaluator. The upstream offset label is 20.

The reserve pool contains archive episodes 9800 through 9999, excluding the published 50 and the [existing public exclusions](../../../fiber/data.py). Permute with NumPy seed 810237 and take the first 100 eligible episodes. One task per episode. Published indices are relative to 9800. The selector checks the first and last images, cube positions, quaternions, joint positions and velocities against all 50 public files' entries. The [registry](panels.json) records the exact endpoint hashes. Simulator information selects and resets tasks and supplies the grade. Each Fiber policy gets images and its own past controls. No episode number, contact, state, first-hit value or segmentation mask enters the policy.

Use upstream Stable WorldModel at [3cae9e3](https://github.com/kevinghst/H-JEPA/tree/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7). The environment reports first success when the center of the cube enters a sphere of radius 4 cm around the target. There is no hold or release requirement. Run to termination or 30 commands. Report first hit by 10, 15, 20, 25 and 30. Report mean commands with failures charged 30. This task always concerns a pickup. Neither a different manipulation skill nor a real arm is covered.

## What varies

Fiber observes a fresh image every 10 commands. It receives no dataset history. At the first decision the full model predicts a 20-command path in four blocks of five, then corrects the endpoint twice in the learned controllable coordinates. The timing intervention resamples the cumulative translation and yaw separately on each side of command ten. Within each part, it distributes saturation error over steps with available actuator range. The gripper values are sampled at interval midpoints and scaled. No command leaves the normalized range. Clasp5 compresses the two halves to five and six commands and multiplies the gripper action by 1.8. Only ten commands execute before new feedback. Replanning uses two blocks at step 10 and four at 20.

| Rule | Difference |
| --- | --- |
| original | Original four-block forecast at all decisions, no time compression |
| count3 | Forecast three, two and four blocks at successive decisions without resampling |
| split5 | Same two phases and clock as clasp5 with unit gripper gain |
| clasp5 | Chosen timing on the full model |
| dwell4 | Four-command approach, one pause, six-command lift with gripper gain 2 |
| no_project | Same timing and full weights, zero endpoint corrections |
| aligned | Same timing and zero corrections, model trained without explicit state and embedding tracking losses |
| inverse | Same timing and zero corrections, additionally remove the displacement alignment objective |
| same_image | Current image also occupies the goal input |
| fixed | One action sequence per fit for every reserve and public case. Average the first plans on the 40 development pairs, then repeat only the final vertical and gripper components |

The two retrained [controls](../../cube/README.md) retain the action loss and feature regularization. These comparisons change multiple components when stated. The direct test of projection is clasp5 versus no_project. The gain of clasp5 over original measures a timing and horizon change on identical weights.

Fiber uses seeds 0, 42 and 3072. The released H-JEPA L4 and LeWM settings use weights and planner seeds 42, 43 and 44. The [runner](../../../experiments/stride/reference.py) keeps the upstream solvers, one-case chunks, preprocessing and normalizers, changing the path to the input cases and their count. Only the two frame endpoints are materialized. Previously released [public reference records](../reference-first.csv) are reused. Rerun every Fiber condition on both panels. A difference on the original public baseline must be reported. The compute, training sets and architectures differ by system.

## Decision rules

Before running either new evaluation, publish this design, the source and task digests, the model identifiers and the development results. Keep the reserve and public analyses separate. Do not tune on either evaluation panel.

For each comparison, calculate the success fraction across three fits per task, then subtract the competing fraction from clasp5. Resample 100 complete source episodes together across all conditions, 50,000 draws with NumPy PCG64 seed 401738. Report two-sided 99% percentile intervals over tasks for the following five planned differences, conditional on the chosen fits. Use percentage points and require the lower bound to exceed the stated margin.

| Comparison with clasp5 | Deadline | Margin |
| --- | ---: | ---: |
| Original | 15 | +20 |
| H-JEPA L4 | 15 | 0 |
| Fixed sequence | 10 | 0 |
| Inverse | 10 | 0 |
| Original | 30 | −5 |

Additionally require the one-sided 99% exact upper confidence bound for the rate of episodes losing any originally successful fit at 30 to be below 5% before claiming preservation. This avoids inferring universal success from a degenerate bootstrap. The first, second and last tests together define a speed improvement with retained final success. Superiority over a simpler trained approach requires the fourth. A failure to separate from fixed motion precludes an image-dependence claim on this test. All other contrasts are descriptive. Publish every result regardless of the direction.
