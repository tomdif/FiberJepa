# Does one controller handle long pushes and barriers?

**Registered before scoring.** The [Unified policy](../unified.md) and all three complete fits were released in [02a12ca](https://github.com/tomdif/FiberJepa/tree/02a12ca) and [8a03873](https://github.com/tomdif/FiberJepa/tree/8a03873). At design time we knew the earlier systems' public results, the route development results, case identities and source statistics. We had tested all code paths on practice cases. We had no test results for these long panels or the supplementary short comparison.

The question concerns a fixed system in simulation. The candidate count, demonstration windows and control procedure are different from [Shared](../policy.md). Matched controls separate the contributions of search, the learned prior, the retry and the route computation. The goal is a positive gain on **each** long panel over Shared. A separate check measures short-task regressions. A win on the public boards alone cannot establish transfer.

## Inputs

Use each ordered row of [distance.csv](distance.csv) and [breadth.csv](breadth.csv) once for each registered method and training fit. No exclusions after scoring. The only inputs to the policy are the current and goal RGB arrays, the last five commands and its own recurrent history. Actuator width is used at the interface. Start with zeros and reobserve every five commands. Keep the weights, thresholds and settings unchanged across tasks. The agent gets no task identifier, deadline, terminal bit, simulator state, solution, initial velocity history or future observations. The evaluator stops at native first success. No resetting, branching, retries from a saved state or adjudication by visual similarity.

| Panel | Cases | Offset | Limit | Batch | Reset seed plus zero-based index |
| --- | ---: | ---: | ---: | ---: | ---: |
| Long PushT | 1,024 | 75 | 90 | 16 | 585681513 |
| FourRoom between opposite quadrants | 512 | 75 | 210 | 10 | 42 |

**Long PushT.** Apply the existing [sampler](../../../experiments/shared/distance.py) to the complete LeWM archive. Use one window per selected episode, beyond the fitting prefix. Exclude all training reset families, the earlier short practice and reserved episodes, and every family in the separate [128 routes](practice-distance.csv) used for long development. A family is an exact recorded episode-initial vector, which can precede the starting image by many steps. The 1,024 episodes represent 108 such families. Of these, 811 episodes share a family with earlier short practice. Report the remaining 213 episodes across 23 families separately. All 108 families occur in the earlier short reserve. The studies are related. Neither test set informed model choice.

All 1,024 frame pairs differ. Current images repeat at indices 133 and 625, and 12 and 760. Current image 980 also appears at index 989 in the short later panel. No endpoint is shared with long development. Keep these cases and report a sensitivity check dropping 625, 760 and 980.

**FourRoom.** Apply the existing [sampler](../../../experiments/shared/breadth.py) to the archive of 3,750 episodes. From episode 950 onward, choose distinct episodes in which both coordinates cross the center between the starting and goal frames, then choose a qualifying window. Keep 512 after the [64 practice episodes](practice-breadth.csv). Use the authors' simulator fork, door and single moving distractor. Copy the distractor positions at every reset and verify the rendered frame matches the saved image. There was no FourRoom training for either shared policy. We used this environment in earlier specialist research and in route development.

Use native simulator state only for selection, reset, verification, scoring and analysis. Rebuild the endpoint hashes and the reset arrays from the source files. The [draw script](../../../experiments/shared/transfer_draw.py) can also cache these privately. Do not redistribute source images or states. The two panels use different simulator installations. Run each comparison on a single GPU type per panel with full float32 matrix precision, no graph replay, separate fits 0, 42 and 3072 and matched batches throughout. Allow numeric differences across hardware. Retain every command and replay the whole sequence on fresh simulators without the controller.

## Eight paired primary comparisons

For each row, estimate left minus right in percentage points for success by the **final** deadline. Every fit is a separate training run. Treat the three fits as paired repeated measures on the same cases.

| Panel | Left | Right | What changes |
| --- | --- | --- | --- |
| PushT | unified | shared | Complete system, 641 versus 225 paths |
| PushT | unified | geometric | Learned samples replace 64 proposals, identical 641 paths and retry schedule |
| PushT | unified | short | Broader 40-command retries begin after command 50 |
| PushT | lean | lean_geo | Learned samples replace 80 proposals in an alternative 225-path search with temperature 0.8 |
| PushT | short | short_geo | Learned samples replace 64 proposals in 641-path search with 25-command cycles throughout |
| FourRoom | unified | shared | Complete system |
| FourRoom | unified | straight | Route around obstacles versus aim directly at the goal, preserving fitted calibration |
| FourRoom | unified | unmapped | Enable all route guidance, keeping the same learned prior and search |

The [method definitions](../../../experiments/shared/transfer_methods.py) use one of two released files per seed. Disabling proposals keeps the full checkpoint in memory. Retain the original population size, geometric search, refinement steps, objectives and feedback cadence for each matched comparison. Give the same weight to each case within a panel.

For uncertainty, average over all three fits at each case and draw **100,000** paired bootstrap resamples of whole reset families (PushT) or episodes (FourRoom) with replacement. Sample as many clusters as observed. Divide by the actual number of cases in each resample. Use NumPy PCG64 with seed 165278504, draw PushT then FourRoom, sort cluster identifiers ascending and use the same draws across all methods on a panel. Quote percentile intervals with linear interpolation, unadjusted 95% and Bonferroni two-sided 99.375% for eight comparisons. Require a strictly positive adjusted lower bound for a supported improvement. A zero-width interval for identical outcomes cannot establish equivalence. Intervals are conditional on the fitted models, sampled families and simulator.

Report absolute counts by fit, successes by command, mean commands with misses charged the full limit, discordant paired outcomes, per-case results, and which methods lose before or at command 75. Compare the executed prefixes of unified and short through command 50. Report any differences. These diagnostics and the two PushT sensitivities are descriptive. Do not suppress losses or select new deadlines. The route study totals 27,648 attempts. Finish and verify this complete ledger before grading it. Keep any correction or interruption visible.

## Regression check on shorter tasks

Without changing the [original Shared protocol](../confirmation/protocol.md), run only Unified on all 5,376 of those exact cases with its three fits. Wait for the original weight lock before running the additional 16,128 attempts. Use the same inputs, batch size 16, simulator installation, reset seeds, five-command cadence, no prior history and 50-command limit. Verify and report this as an additional ledger after the original study, with differences from Shared at 25 and 50 by panel and combined. The new ledger is descriptive. The original primary comparisons and their multiplicity correction stay separate. Earlier exposures in the original study also apply here.

We will report the [familiar short](../familiar.md) and [public H-JEPA](../horizon.md) regressions separately. The latter reference controllers use ten-command feedback. Their numbers are context for the complete controllers under different search and observation costs. The new panels here have no official leaderboard and cannot establish performance on physical robots.
