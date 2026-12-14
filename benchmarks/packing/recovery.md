# Can Fiber fix a placement after a surprise?

An eight-cube rearrangement can fail even when the arm seems to have recovered. Picking up the displaced cube solves only part of the problem. The robot still has to return it to the correct place and finish all the other placements before time runs out.

## What the public demonstration does

We use the [W0 perturbation helper at a pinned revision](https://github.com/Skalvv12/w0/blob/bc42ea1298456a30eeb7e9664aea786e4ac87869/sim_envs.py#L582-L619). It picks a cube, looks for a clear new spot at a nominal 15 cm offset within reach, places the cube directly on the table and zeros its velocity. Clipping at the edges changes the actual distance. This is a sudden edit to the simulator state. No moving finger applies an impulse.

There are two notions of a solved cube here. Stock OGBench 1.2.2 permutes cube identities on reset. Its success test uses the assigned physical targets and a 40 mm radius. The demo helper reads the original task list, uses 45 mm and falls back to the closest cube. In [custom scenes](https://github.com/Skalvv12/w0/blob/bc42ea1298456a30eeb7e9664aea786e4ac87869/sim_envs.py#L496-L518) the permutation can be disabled. The two lists can differ in our official environment. We found this by comparing the task list to simulator targets before running the disturbances.

The [upstream report](https://github.com/Skalvv12/w0/blob/bc42ea1298456a30eeb7e9664aea786e4ac87869/results/ablation_dqc_object_encoder.json) gives 20/20 displaced cubes restored and 16/20 full completions for W0. Model-free DQC had 19/20 and 6/20. Its DQC section specifies a minimum step of 200. We do not have the authors' original rollout code and starts for this test. The demo helper is public. Assuming that it generated those published results would be unwarranted.

## Registered protocol

Use the [400 previous eight-cube runs](kinetic.md#eight-cubes) of the single released Joint system. All previously solved by 1,500 commands. The shortest lasted 256. Reconstruct the first **200 commands** and all planner memory from the episode's original observations. All 400 prefixes appear to have a placed cube at this boundary in the saved observations. Check the exact success predicate in the simulator before intervening. Count each command against the original cap. Use one observation per eight commands with unchanged goals. Give the controller no warning, cube ID, displacement or reset.

1. **Verified placement.** Draw uniformly from the cubes that are currently successful under the simulator's predicate. For the selection step only, pass the helper a view of the assigned scoring goals where ineligible cubes are outside its search radius. Check that every selected cube goes from successful to unsuccessful. Use the original helper's direction choice, clipping and physics update unmodified. Use the demo's generator seed of episode seed plus 1,337.
2. **Demo.** Run the unmodified helper with the environment directly on the same prefix and random seed. Record whether the chosen cube was actually at its assigned target and whether it left the target. Report all episodes, plus that stricter subset separately.

Use Joint with ordinary feedback on both variants. Add two controls on the verified placement. **Tape** blindly repeats the unperturbed commands after the intervention, then issues zeros until the original deadline or success. **Numeric** receives the same live observations and policy memory as Joint, replacing only the motor head from command 201 onward with its matched numeric control. Use the same disturbance state and the same two preceding commands in all three arms.

**Primary measure** is full first-hit success on the verified placement, Joint minus Tape, across all 400 paired starts. Use 20,000 paired resamples within task and a two-sided 95% percentile interval. Also show the Joint count with a Wilson interval, successes and commands versus Numeric, actual displacement, time to restore the chosen cube, time to completion, and the change in commands versus the undisturbed episode. Report both time to first return and whether the cube remained successful at the end. Timeouts cost the cap. Replay every action stream and reproduce every disturbance with the policy absent.

These are the same previously studied layouts and weights with a new intervention. A difference versus Tape tests whether feedback matters. It cannot identify which part of a feedback policy supplies that benefit. The planner has explicit object positions, a hand-written rule for allocating moves, and a learned local motor response. It never receives the simulator's per-cube scoring mask.

### Validation amendment

The [initial check](https://github.com/tomdif/FiberJepa/commit/74db890) assumed clipping could never lengthen the offset. It stopped after 30 of the 160 ten-episode blocks. On task 3, group 100, index 8 in the demo condition, the cube started at x = 535.929 mm, outside the helper's destination rectangle. A 150 mm y offset also moved x by 0.929 mm, for a horizontal distance of 150.00288 mm. We now check that the endpoint is in the rectangle and the distance is at most 150 mm plus the start's distance from that rectangle. The 80 mm minimum is unchanged. We restart from the beginning and compare the original 30 blocks against the rerun. Selection, motion, endpoints, scores and comparisons are unchanged. [Revised lock](recovery.json) · [Runner](../../experiments/packing/recovery.py)

## Results

**Joint restored the displaced cube and solved all eight placements on 400/400 trials** (95% Wilson interval 99.05% to 100%). Replaying the same originally successful actions solved 0/400. The median horizontal displacement was 140.41 mm. The shortest and longest were 84.94 and 150.72 mm. All 400 selected placements went from successful to unsuccessful at the intervention.

| After command 200 | Moved a placed cube | Chosen cube returned | All eight solved | Median to first return | Mean to finish |
| --- | ---: | ---: | ---: | ---: | ---: |
| Joint | 400 | 400 | 400 | 141 | 412.78 |
| Numeric | 400 | 400 | 400 | 141 | 408.46 |
| Tape | 400 | 0 | 0 | — | 1,300.00 |
| Joint with unmodified demo | 223 | 400 | 400 | 134.5 | 374.62 |

Times count commands **after** the intervention, with timeouts charged at 1,300. The full task cost Joint an additional **84.51 commands** [80.29, 89.03] over the undisturbed runs. Its completion advantage over Tape was 100 percentage points [100, 100]. Every pair had the same sign and magnitude, so that bootstrap interval cannot quantify uncertainty outside these runs. **Numeric was 4.33 commands faster** [1.17, 7.72] with the same success count. Feedback and replanning matter. Either learned controller supplies them.

On three Joint trials the cube briefly left its target again after first returning. All three recovered by the simultaneous first hit. The score allows a moving or held cube. Joint first returned in 43 to 700 commands and finished in 113 to 892.

The unmodified helper actually broke an existing placement on **223 of 400** starts. Joint completed 223/223 on that subset. On the other 177 the chosen cube was already outside its target. We keep these in the demonstration total and exclude them from the verified comparison. This observation applies to the public helper in our environment with permuted identities. It does not identify which assignments the W0 evaluation used.

All 1,600 action streams and interventions were replayed independently. The 30 ten-episode arrays saved before the validation correction were byte-identical to the new arrays. Every result and interval was also regenerated from the published archives.

[All trials](recovery_results.csv) · [Counts by task and intervals](recovery_results.json) · [Actions, object traces and replay records](../artifacts/packing-recovery.json) · [Reproduction](../../docs/packing.md#displaced-cubes)
