# Does braking by the direction of rotation transfer?

**Primary comparison**. Spin versus Grace, success by command 30. The hypothesis is that preserving marginal holds and braking more firmly during outward rotation improves the rate of completed ten-command holds. Both methods were developed after inspecting misses on two earlier draws. Their difference at 30 was just two episodes there. A narrow effect may be undetectable here.

This is a new experiment in the local shape-transfer simulator. The original limit remains 25. Results at 30 and 40 are separate budget sensitivities.

## Before running

Commit the protocol, [draw](settings.json), [start and target poses](cases.csv), [runner](../../../experiments/tempo/extension_panel.py), [analysis](../../../experiments/tempo/extension_report.py) and [checksum record](lock.json) before evaluating any controller on this draw. Use the first eligible draw at or after 93518337 from the replication generator. Check exact body, camera, random stream and float32 pose overlap against the panels enumerated in `corner_panel.prior` plus the independent corner challenge. The exclusion check does not rule out similar shapes or accidental overlap with model training.

The unit of sampling is a joint draw of one shape and one camera. There are 128 pairs, 40 start and goal tasks per pair, and three fixed model fits (0, 42 and 3072). Each of the six controllers plays all 5,120 tasks for each fit. This gives 15,360 outcomes per controller, 92,160 trajectories overall. Repeated fits share their starts. No model training, task deletion, per-task controller choice or changes to the evaluation rule are allowed after registration.

## Common inputs and scoring

At each move the policy sees an RGB image and uses the target image, calibrated from the visible edges of the board. It never receives the true pose, contact state or score. The object must finish ten consecutive post-command observations within both 20 world units of target center and 20° of target rotation. The finger position does not enter this grade. Record 40 actions without early stopping. Compute all endpoints from prefixes of that same trajectory. Report the first entry and first completed hold, using −1 for missing events. First entry at 16 is the latest possible opening for a 25-command finish. It is 21 for a 30-command finish and 31 for 40.

Every controller uses the same pretrained models and two rounds of 192 length-14 candidates at every move. The early switching rules add calls to the learned timing predictor. Equal candidate counts do not imply equal latency. Verify target features, geometry, camera estimate and initial observation across all arms. Verify identical actions through move 16 for the first four. Replay each action sequence through the simulator and verify recorded states and events. Interrupted jobs can resume with complete files after replay. Keep all paired results regardless of direction.

| Arm | Decision |
|---|---|
| strict | Keep the original Tempo objective through move 25. Extend with the standard continuation, without the specialized corner maneuver. |
| recovery | Reopen the search after move 16 and allow the corner maneuver. |
| grace | Protect a possible hold. For a distant object after move 16, aim to enter by 21, then use a rolling horizon. |
| spin | Same decisions as Grace with a wider margin on brake release and extra initial braking near the angular limit when turning away. |
| rare | As Spin, with early permission to aim five moves later if predicted timely entry probability falls below 0.002. |
| check | As Spin, with a 0.03 trigger. Switch the second round only if no top-eight plan predicts an early close approach and none of their first commands leaves a predicted timely chance of at least 0.10 with time remaining. |

## Inference

For each contrast, subtract the second arm's binary success from the first on the same start, fit and pair. Average over starts and fits within pair and then over pairs. Resample whole pairs with replacement 100,000 times with PCG64 seed 74062439. Use two-sided percentile 95% intervals. Support the primary claim only if its lower endpoint exceeds zero. A zero-width interval for an observed tie does not establish equivalence. Report counts of wins and losses, including the number of pairs with positive, zero and negative changes. Show a two-sided exact sign test for direction among non-tied pairs as context. It is a different quantity from the average gain.

For transparency, report Spin minus Grace, Recovery and strict, plus each early-switch policy minus Spin and strict at 25, 30 and 40. Only Spin minus Grace at 30 is primary. All other intervals are exploratory and unadjusted. Include the cumulative completion curve, outcomes by fit, number of starts that all fits succeed or fail on, and the numbers that never enter, enter too late, or enter on time without finishing. Intervals condition on these model fits and this task generator. They do not measure transfer to a physical robot or another benchmark.

## Verify

```bash
python -m experiments.tempo.extension_panel verify
# In the simulation environment with model bundles installed
python -m experiments.tempo.extension_panel run
python -m experiments.tempo.extension_panel replay
```
