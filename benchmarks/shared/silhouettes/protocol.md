# Does anticipating contact on varied objects improve control?

A shape feature is useful if it changes which path the robot chooses and helps it achieve the goal. It is possible for a predictor to arrive closer to the true final state of a known path and still choose poor paths in a search. We test these questions separately. The [pilot](README.md) measures forecasts on fixed actions. This experiment measures the outcome of actions freely chosen by the robot on a [fresh draw](design.md).

## One controller across five skills

The primary experimental controller is **signed**. For each training seed, run the same weight file on all five skills, all camera views and both feedback intervals. Do not replace the primary policy after seeing results. The 96 practice pushes helped shape these hypotheses. Do not include them in this evaluation or train on evaluation attempts. The [additional practice distribution](experience.md) contains related outlines with continuously sampled dimensions. This is a transfer test within a family of shapes.

| Controller | Angle convention | Extra training steps | Extra batch slots | Context for contact |
| --- | --- | ---: | --- | --- |
| `v2` | Original | 0 | None | Original |
| `reader` | Corrected | 0 | None | Original |
| `repeat` | Corrected | 16,384 | Original examples | Original |
| `varied` | Corrected | 16,384 | Varied examples | Original |
| `signed` | Corrected | 16,384 | Same varied examples | Directional object features |

[Weight preparation](training.md) · [Angle rule](../../../fiber/harmonic.py) · [Directional features](../../../fiber/morphology.py) · [Exact policy construction](../../../experiments/shared/silhouette_models.py)

Each model has 3,588,993 learned parameters and 1,464 calibration values. Each decision uses the same 641 forecasts, including pose uncertainty checks. The path proposals, search depth, response correction, visual registration, score and memory rules are those of [Unified v2](../outlines/protocol.md). Use fixed training seeds 0, 42 and 3072. Use CPU inference, batches of 16, and reset all memory at the start of each task. No initial action history. The policy receives current and goal RGB, the actuator count, prior requests, a first-observation indicator and the fixed feedback interval. It has no access to physical state, identity, future camera images, demonstration commands, success signals for search, or remaining time. Stop at first success or the task limit. A failure uses the full command budget when reporting means.

## Exact allocation

| Presentation | Physical tasks | Controllers | Trials over three fits and two intervals |
| --- | ---: | ---: | ---: |
| T, native camera | 1,024 | 5 | 30,720 |
| Short T, native | 512 | 5 | 15,360 |
| L, native | 512 | 5 | 15,360 |
| The same L, mirrored | 512 | 5 | 15,360 |
| The same three shapes, changed camera | 2,048 | 2 | 24,576 |
| TwoRoom, FourRoom, Reacher and Cube | 2,048 | 2 | 24,576 |
| Total | 4,096 distinct | | 125,952 |

Run both `v2` and `signed` everywhere. Where there are five policies, also run `reader`, `repeat` and `varied`. A native image, its camera variant and any reflection belong to the same physical case. The [evaluator](../../../experiments/shared/silhouette_panels.py) mirrors the columns of each RGB image and changes the sign of each requested horizontal movement before simulation in the reflection condition. It records separate hashes for requested and applied actions. Every result must replay to the same first hit from a fresh reset. Never give a policy a second attempt to improve its score.

## Primary comparisons

Use the same 28 contrasts at each camera interval (5 or 10 commands). Evaluate the 25-command deadline from the same trajectory as the 90-command deadline, including when an interval straddles a deadline. The smaller bodies (`small`) are the short T and L with equal weight. The changed camera version is `tilt_small`.

* Compare `signed` with `v2` at commands 25 and 90 separately in seven presentations. These cover native T, short T, L, the smaller bodies together, mirrored L, and both the T and pooled smaller bodies with changed cameras.
* For the smaller bodies together and the mirrored L, test four successive changes at command 25. In table order, compare each row with its immediate predecessor.
* At command 25 test the isolated reader change on short T and the isolated feature change on native L.
* In each of the remaining skills compare `signed` with `v2` for preservation. Require the adjusted lower bound to exceed −2 percentage points by 90 commands for TwoRoom, 210 for FourRoom and 50 for Reacher and Cube. Where there are no observed losses, also require the one-sided exact upper bound for a loss in any fit of a case to be below two percent, using the adjusted tail probability.

Require an adjusted lower bound strictly above zero for an improvement. A failure to establish preservation is inconclusive unless the data also establish a loss. Report the 56 comparisons, any losses, first-hit counts, results for each fit, motion groups and descriptive differences between native and reflected presentations. Compare methods within each view. A change in sensitivity to reflection can have several causes, including feature extraction and proposal geometry.

## Inference and verification

Pair on case and training seed. Use the [same resampling estimator](../../../experiments/shared/combined_report.py) for all comparisons. Keep the three fixed fits of each case together. Sample cases with replacement within each body and motion or skill group, retaining stratum sizes. Use 100,000 draws from PCG64 seed 784551006 in the [registered order](../../../experiments/shared/silhouette_lock.py). Report percentage point differences, ordinary 95% and two-sided Bonferroni percentile intervals for a family of 56 (tail probability 0.05 / 112). These intervals are conditional on the fitted weights and the task generator. They cannot establish performance on unseen domains or physical robots.

[Runner](../../../experiments/shared/silhouette_run.py) · [Analysis](../../../experiments/shared/silhouette_report.py) · [Tests](../../../tests/test_silhouette_study.py)

The registration must identify all 204 files, 30 policy configurations, 12 distinct checkpoints, inputs, source code and comparisons before starting the evaluation. Require complete replay receipts and archive verification before reporting results.
