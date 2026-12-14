# When a camera loses an object

On [three twelve-cube starts](seam_counts.md#when-an-accurate-placement-disappears), a hand carried a cube to the right place and the camera lost it. The planner kept trying to pick it up from the last observed position. We ask which part of a measured wrist path moved the object. A follow-up question is whether learning that relationship beats simply trusting the planned motion.

## What the model knows

Use the [same motor checkpoint](../multimodal/motor.md), eight-command bursts, arm channels, calibrated two-view image goals, filtered detector and handwritten planner as before. The new [3,875-parameter module](../../fiberjepa/coupling.py) estimates a past displacement between image requests. The combined parameter count is 5,248,125. The optical detector and discrete planner remain separate. This module was trained after studying earlier trials, with **additional eight-cube data**. Its result cannot be credited to the original single-cube transfer model alone.

At each interval the module predicts three numbers from zero to one. Multiply the wrist's horizontal displacement, height change and turn by those fractions, sum the contributions and add them to the previous estimate. The inputs include the last object's optical pose and the intervening wrist positions, wrist rotations, finger opening and touch samples. They exclude the planned endpoint, task, identity, new image and simulator object state. The two neighboring intervals on each side can help infer whether the object moved. All samples precede or coincide with the camera request. This estimates an unseen effect of an action already taken.

The same horizontal fraction multiplies both planar coordinates. Its inputs include distances, the amount of rotation, heights and contact information. Shifting or rotating the entire scene on the table thus shifts or rotates the answer in exactly the same way. This structure is built in. The learned fractions have no contact labels and need not equal physical attachment probabilities.

## Training and selection

Start with the 400 previously published eight-cube [four-camera episodes](../artifacts/packing-cameras-8.json) and take every pair of successive scans where both measurements of the selected object have direct top evidence. This yields 2,580 examples. Train the [predictor](../../experiments/packing/coupling_fit.py) against a fixed optical embedding of the new pose. It contains XYZ and a sine and cosine of four times the angle to account for a square's symmetry. No simulator poses, rewards, goal images or planned destinations are read during fitting.

The [other eight-cube starts](../artifacts/packing-seams.json) provided 2,532 development examples. For initial seed 0, 2,479 estimates were within 10 mm of the new camera estimate. The median error was 2.04 mm and the maximum was 175.08 mm. These numbers refer to visible endpoints. Across 20 fits, occasional training failures affected all four sensor combinations. We retained the first full-input fit, seed 0, for all closed-loop comparisons. [Weights for all 80 runs](../artifacts/packing-coupling.json) include the poor fits.

On the previously identified four timeouts spanning three starts, the new estimate was within 4.15 to 5.46 mm of the simulator position immediately after the missed observation. The requested destination was within 1.82 to 3.15 mm. Both updates recovered all four episodes without a missed grasp. These diagnostic cases informed this test.

## Frozen comparison

Evaluate 400 new starts on each of twelve and sixteen cubes, 80 per task, resetting independently between conditions. No additional optimization. Keep original timeouts and all attempts. Match initial states, goals, images and scoring sites. All cameras that are present take precedence over predictions when the detector sees the object or assigns it to a support. Only the previously picked object is eligible for a motion update. Others retain the previous optical fallback.

| Rule | If the last selected object has no estimate | Scan periods |
| --- | --- | --- |
| Still | Keep its old pose | 1, 4 |
| Intent | Move it to the requested pose even if the grasp failed | 4 |
| Checked | Trust the request unless the original controller counted a missed grasp | 1, 4 |
| Full | Predict from the measured path | 1, 4 |

Period 1 supplies every requested image. Period 4 supplies the initial scene and every fourth request after that, with black images between them. The goal image is always supplied. Missing scenes are withheld for every object and both cameras. This is a custom observation constraint. The number of requests can differ once decisions diverge.

**Primary at each size** is commands saved by Full over Checked at period 4, charging all timeouts at the cap. Record success alongside it. The main secondary comparison is Full minus Still in success points at period 1. Include all controls and tasks, camera counts, immediate prediction errors against simulator positions, grasp misses, and paired 95% intervals from 20,000 within-task bootstrap replicates. Check no seed or start overlaps the previous same-size camera tests. Report the sizes separately.

Replay the full action streams with the policy removed, regenerate every delivered image and recalculate priors, support estimates and object assignments. Reconstruct complete proposed bursts and intended poses independently in the first group. Only the evaluator reads actual cube positions.

[Registration](memory.json) · [Observer](../../experiments/packing/object_memory.py) · [Execution and replay](../../experiments/packing/memory_study.py)

[Stability study with 240 fits](height.md#fresh-results) · [Inspect the model](../../fiberjepa/attachment.py)

## Changing the frame of reference

We checked whether another choice of table coordinates changes the update. For each of the 2,532 development records, rotate the wrist trajectory, wrist heading, source and target poses together by multiples of 15° from 15° to 345°. Repeat with a simultaneous translation of (−410, +180) mm. Also apply a pure translation of (+710, −230) mm. Do this after fitting the model, with no change in weights. Compare to transforming the original predicted pose by the same rule.

Across **119,004 transformed inputs**, the largest absolute difference in a learned fraction was 0.00000316. The largest position discrepancy was 0.000244 mm and the largest orientation discrepancy was below 0.000001 radians. The comparison checks numerical consistency under a coordinate transformation. Actual errors relative to observed outcomes are much larger. This check reuses the same physical movements and leaves the camera calibration problem untouched.

[All 47 transformations](reference_frame.json) · [Code](../../experiments/packing/reference_frame.py)

```bash
python tools/artifacts.py fetch packing-coupling packing-seams
python -m experiments.packing.reference_frame
```

## Twelve cubes

The learned update saved **2.94 commands per attempt** compared with Checked under sparse observation. The paired 95% interval [−1.47, 9.06] leaves the primary comparison unresolved. With all frames, Full gained 0.25 success points [0.00, 0.75] over Still. Intent had the highest sparse success count. The gap between Full and Intent was −0.50 points [−1.25, 0.00].

| Scene frames | Update | Solved /400 | By 1,250 | Commands | Missed grasps | Delivered scenes | Updates used |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | Still | 397 | 394 | 366,472 | 72 | 4,701 | 68 |
| All | Checked | 398 | 395 | 365,118 | 47 | 4,676 | 43 |
| All | Full | 398 | 395 | 365,558 | 55 | 4,684 | 50 |
| Every fourth | Still | 381 | 82 | 610,889 | 4,692 | 2,625 | 7,064 |
| Every fourth | Intent | 399 | 391 | 367,304 | 11 | 1,311 | 3,388 |
| Every fourth | Checked | 396 | 391 | 369,333 | 103 | 1,322 | 3,453 |
| Every fourth | Full | 397 | 392 | 368,159 | 106 | 1,320 | 3,438 |

A delivered scene contains two RGB views. Counts exclude the two goal views. An update is used when a subsequent request provides neither a direct reading nor a support estimate for the previously selected cube. Of Full's 3,438 sparse updates, 3,415 came from missing images and 23 from a missing estimate in a delivered scene.

Full gained **4.00 success points** [2.25, 6.00] over Still with sparse observations and saved 606.83 commands [586.67, 626.61]. Checked saved 603.89 [583.13, 624.54]. Almost all the gain can be achieved by remembering where the controller tried to place the object. Replay verified all 2,812,833 commands and the proposal checks passed.

### Same hand movements

On each of four sets of recorded trajectories, give all four estimators the exact same starting estimate, request and sensor history. Score their predictions immediately before the camera can correct the result. Include every adjacent pair of requests, including cases that a delivered image would override. This is an additional analysis after the main trials. It isolates local prediction error from the longer-term effects of choosing different actions.

| Recorded controller | Pairs | Still mm | Intent mm | Checked mm | Full mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Still, all | 4,301 | 242.08 | 3.97 | 5.14 | 5.30 |
| Checked, sparse | 4,351 | 240.36 | 5.72 | 5.33 | 5.45 |
| Full, sparse | 4,335 | 240.30 | 6.36 | 5.18 | 5.31 |
| Intent, sparse | 4,299 | 241.73 | 2.71 | 2.68 | 2.81 |

The table weights each interval equally. Giving each episode equal weight, Full's mean error exceeded Checked's by 0.17 to 0.18 mm on the four sources. Each paired interval excludes zero. The gap runs the other way on the 106 intervals flagged by the Full controller as grasp misses. Full averaged 110.98 mm, Checked 115.94 mm and Intent 164.24 mm. A controller flag is an imperfect measurement. These intervals are rare, depend on the policy and can repeat within one failure. Further improvement will need to handle the common successful transports as well.

[2,800 trials](memory12_results.csv) · [Per-task results and intervals](memory12_results.json) · [Matched errors](updates12.json) · [Per-episode totals](updates12.csv) · [Action and scan archive](../artifacts/packing-memory-12.json) · [Reproduction](../../docs/packing.md#missing-camera-observations)

## Sixteen cubes

Under sparse observation **all three motion updates solved 400/400**. Keeping the old position solved 275/400. Full gained 31.25 success points [28.50, 33.75] and saved 697.09 commands [678.85, 715.22] compared with Still. The registered comparison against Checked was inconclusive. Full saved **−0.68 commands** [−2.61, 1.37]. With every image available all three methods also solved every attempt. This result has a ceiling at the standard 3,000-command limit. Even the fastest condition by half-budget success solved fewer than half by command 1,500.

| Scene frames | Update | Solved /400 | By 1,500 | Commands | Missed grasps | Delivered scenes | Updates used |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | Still | 400 | 180 | 567,306 | 16 | 7,251 | 8 |
| All | Checked | 400 | 180 | 567,306 | 16 | 7,251 | 8 |
| All | Full | 400 | 180 | 567,047 | 11 | 7,246 | 3 |
| Every fourth | Still | 275 | 82 | 847,104 | 5,624 | 3,453 | 9,788 |
| Every fourth | Intent | 400 | 182 | 568,512 | 56 | 1,925 | 5,372 |
| Every fourth | Checked | 400 | 181 | 567,996 | 55 | 1,918 | 5,370 |
| Every fourth | Full | 400 | 180 | 568,267 | 55 | 1,919 | 5,370 |

All sparse updates for Full, Intent and Checked came from entirely missing frames. Still had 105 additional misses in delivered scenes. The initial views, target images, physical start positions and first proposals matched. Replay verified 4,253,538 commands. The planner reconstruction checks passed.

### Matched movements with sixteen cubes

| Recorded controller | Pairs | Still mm | Intent mm | Checked mm | Full mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Still, all | 6,851 | 242.37 | 2.28 | 2.61 | 3.02 |
| Checked, sparse | 6,888 | 241.04 | 4.05 | 2.63 | 3.09 |
| Full, sparse | 6,889 | 241.05 | 3.89 | 2.60 | 3.07 |
| Intent, sparse | 6,897 | 240.82 | 4.23 | 2.83 | 3.27 |

The learned update again had higher average error than Checked on the same movements. With equal episode weights, its excess was 0.29 to 0.35 mm across the four sources. Each paired interval excludes zero. On the 55 flagged misses in Full's sparse histories the corresponding interval-weighted errors were 38.45 mm for Full, 48.97 for Checked and 211.17 for Intent. In contrast, Intent had the smallest error on the 16 flagged intervals in Still's full-camera histories. A grasp flag alone cannot reliably select the best estimator.

[2,800 trials](memory16_results.csv) · [Per-task results and intervals](memory16_results.json) · [Matched errors](updates16.json) · [Per-episode totals](updates16.csv) · [Action and scan archive](../artifacts/packing-memory-16.json) · [Reproduction](../../docs/packing.md#missing-camera-observations)
