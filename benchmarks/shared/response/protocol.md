# Can a controller notice when its commands change?

A measurement error and a control error can look alike. The image might place a corner a few pixels from its true location. Or the fingertip might move a little sideways every time the controller asks it to go forward. Test the two remedies separately and together, keeping the image encoder, action bounds, fitting data, forecast count, feedback interval and scorer inputs fixed within each direct comparison.

## Independent sample and practice rules

Use the [fresh draw](cases.md) of 1,024 cases, with a 75-move solution from the simulator and the same four motion groups as [the earlier study](../turn_return/design.md). Include every case in every condition. The [controller input](../../../experiments/shared/response.py) is RGB, the requested action history and the new-stream indicator. The evaluation wrapper alone transforms the requests and sees the applied inputs. Start the history at zero, reset model memory and the fitted response between trials, and use the first native success in 90 commands. Success requires joint position error under 20 board units and orientation error under 20° at the same step. Charge misses 90 for mean cost and keep their outcomes at zero in the ledger.

* `nominal` applies requests unchanged.
* `gain` uses uneven axis strengths of 1.2 and 0.8.
* `rotation` rotates a request by 12° either way.
* `shift` starts with both a 12° rotation and gains of 1.15 and 0.85. Both changes reverse starting with command 41. A case may finish before the change. The primary test includes those successes. Report both policies' results on starts where neither finished by 40 as a separate, selected subset.

Preserve the [balanced sign assignments, saturation and inverse solutions](../../../experiments/shared/actuation.py). Test the selected `pose` score from [the sensitivity screen](../uncertainty/README.md) and the single highest ranked estimator from [the calibration screen](design.md). If `original` wins the second screen, record that decision and use `joint` as a named experimental control. Keep that fallback regardless of the other ranks. Publish the full practice tables, draw, analysis and [registration](lock.json) before any model runs on the new cases.

## Twelve fixed variants

Use the same 3,588,993-parameter checkpoint per training fit (0, 42 and 3072), 641 path forecasts per decision, batch size 16, CPU and two PyTorch threads. Score all 12 × 4 × 3 × 1,024 = **147,456 trials**. There is no change of weights or policy on detection of a task. Sensitivity checks use some forecasts for repeated predictions. They leave fewer candidates for the final refinement. The online estimate reads the image features again. Equal forecast counts do not imply equal computation.

| Five moves per image | Ten moves per image | Intervention |
| --- | --- | --- |
| `unified` | `early` | Ordinary search |
| `wide` | `visible10` | Add a cost for leaving the image |
| `calibrate5` | `calibrate10` | Ordinary search and response correction |
| `pose5` | `pose10` | Boundary cost plus eight variations for each finalist |
| `adaptive5` | `adaptive10` | Same variations plus response correction |
| — | `rolling` | Previous ten-command schedule |
| — | `late` | Later completion schedule from the first practice screen |

Use five-move Unified and the ten-move `long25` schedule for the first five rows. The last two reproduce the previous [schedule comparison](../turn_return/protocol.md). No extra final observation at 85 is allowed here. These are comparisons of search and control within the same model. There are no external policies in this test.

## Sixteen primary contrasts

The [ordered list](../../../experiments/shared/change_lock.py) fixes direction and deadlines. Report differences in percentage points. Include every result even if the confidence interval is wide or favors the comparator.

1. At each camera rate, compare `adaptive` with `pose` by 90 for the four conditions above, in order. For nominal response, ask whether the lower adjusted limit exceeds −2 points. This is the maximum loss we would tolerate for adding calibration. For gain, rotation and shift, ask whether the lower bound exceeds zero. These are eight comparisons.
2. On nominal trials, compare `pose5` with `wide` by 25, then by 90. Compare `pose10` with `visible10` by 25, then by 90. These four contrasts isolate the last search round.
3. On nominal trials, compare `pose10` with `late` by 25 and 90, then with `rolling` and `pose5` by 90. These four contrasts include changes in scheduling or feedback rate.

A positive effect requires an adjusted lower bound above zero, even if a smaller loss is acceptable. A negative upper limit indicates a loss. Treat an inclusive zero as unresolved. A faster solution alone cannot establish superior final success. All other comparisons and subgroups are descriptive.

## Verification and inference

Before looking at grades, verify the entire grid. Save every requested command through the first hit or limit. Hash the original float32 requests padded to 90 and the effective float64 commands without padding. Independently reconstruct both streams, enforce bounds, replay the effective controls without the policy and require the same first hit. Resume from validated files only. Check all source, code, practice and weight hashes. No tuning or selection uses these outcomes.

Average all three fits per case. Resample paired starts within the 16 equally represented combinations of motion group and case index modulo four. This retains the actuator signs, motion difficulty and three fixed fits. Compute 100,000 resamples via multinomial counts of per-case differences from −3 through 3, with NumPy PCG64 seed 67028216 in the contrast order above. Use linear percentile interpolation. Report 95% and two-sided Bonferroni 99.6875% intervals, with the latter used for all 16 decisions. The model fits and simulator are fixed. This experiment cannot establish tolerance to human contact, physical actuators, camera changes or real-world delay.
