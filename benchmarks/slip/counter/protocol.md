# Can one attempt tell us which other push to try?

A robot watches one push from start to finish. Suppose the scene could be reset exactly, including the surface. Can the robot predict which other path would work? This is an offline test of forecasting and choice. It uses previously collected simulated practice, with no live replanning and no claim about physical deployment.

[Forecasting model](../../../experiments/counter/model.py) · [Estimator](../../../experiments/counter/analysis.py) · [Training groups](../../artifacts/slip-practice.json) · [Contact labels](../../artifacts/counter-sectors.json) · [30 trained networks](../../artifacts/counter-models.json) · [Development results](development.json)

## What is known before scoring

The [practice generator](../../../experiments/tempo/tournament.py) recorded eight command sequences from each of 24 initial conditions per outline and camera. All came from an earlier policy at nominal grip. We replayed those fixed commands at coefficients 0.025, 0.125, 0.30, 0.55 and 1.05. The five settings share the same starts, goals and commands. Changing grip changes the resulting pictures and simulation states. All command options are supplied by this procedure, so the test says nothing about generating them unaided.

The [earlier memory study](../swap/README.md) already used the 64 groups numbered 960–1023. Their general difficulty, the effect of friction and the importance of matched memories were known. Those groups were outside fitting for the memory and all new predictors. The other 256 groups supplied training for visual adaptation, including the 32 selected here for development. The new predictor heads use groups 0–223 for training, 224–255 for development and 960–1023 for this extension. The study fixes the new contrasts before computing the extension. These are reused practice groups, with no claim of independent replication or transfer to new physics.

Development used fit 0 of each method. At command 21, 16,289 of the 30,720 choices included a successful alternative. The earlier visual memory selected 13,739 hits, the new joint model 13,866, its motion-only control 13,868 and the absolute triplet control 13,924. The joint model reduced simulated pose error from 18.07 to 13.22. We chose the horizon and hypotheses knowing these results. [Every development cell](development.csv) and [raw predictions](../../artifacts/counter-dev.json) are available.

## Input boundary

1. Pick one recorded route as the observed attempt, called the witness. Read only its visual measurements through command 3, 6, 9, 12, 16 or 21. Estimate a 16-number memory from the discrepancy between observed and predicted movement. The frozen [visual model](../../../experiments/slip/model.py) never receives friction values or contact impulses.
2. Start over from the initial image measurements with the same estimated memory. Simulate the witness and each alternative in the learned predictor. Plans identical to the witness through the chosen horizon are ineligible, including the witness itself. Other repeated commands retain their recorded order. A shared prefix shorter than the horizon is fully observable from the commands.
3. A small network can compare the observed attempt and both predicted paths. It learns how much of the witness error to carry to another action, in the initial object's coordinate frame. It separately gates translation, rotation and finger displacement. The visual target has 64 values, comprising the endpoint and mean predicted features. Subtracting the same measured code from target and prediction leaves their difference unchanged. Only the triplet study introduces a loss between two distinct unseen alternatives.
4. A goal-independent model first estimates each alternative's final pose. The selector minimizes the larger of estimated center error divided by 8.75 image pixels and wrapped angle error divided by 20 degrees, using the **measured** goal. Resolve ties by the earliest eligible index. Reconstruct eligibility independently from the commands when grading.
5. The grader uses the simulator's unrounded center coordinates on the 512-unit board and wrapped angle. A hit requires distance at most 20 units and angle at most 20 degrees at that command. This instantaneous predicate differs from the ten-sample hold on the transfer test. The selected alternative is scored even if the witness succeeded. Separately report recoveries when the witness failed and at least one eligible choice worked.

The 24 starts, five grips, eight witnesses and six times are correlated. In particular, a single successful alternative can solve several different choices. Each of the 64 groups is one resampling unit. At the last horizon there are at most 61,440 choices from 1,536 unique starting puzzles.

## Models and controls

Every new fit uses the same 297,194-parameter [head](../../../experiments/counter/model.py), 80,741-parameter frame model and 93,647-parameter memory model. That is **471,582 loaded parameters** per neural configuration. We give each fit 10,000 AdamW updates, 2,048 predictions per update, seeds 0, 42 and 3072. Compare training objectives within a row family. For each seed the batch schedule is shared within each family.

| Method | What changes |
| --- | --- |
| stay, observed | Use the starting object or final witness pose for every choice, yielding the first eligible option |
| cold, translate | Zero memory. Translate also adds the measured witness discrepancy to the alternative, wrapping the angle |
| memory, carry | As above, using the frozen visual memory for both rollouts |
| solo | Train on the alternative's calibrated forecast with the witness-specific comparison features suppressed. The memory still encodes the witness |
| motion, joint | Full witness input. Motion fits visual displacement and angle. Joint adds a loss on the future visual code |
| total, sector | Joint also predicts contact impulses and signed moment, summed or separated into eight angular sectors |
| mechanics | Sector labels and motion, without a direct code loss |
| absolute | Sample a witness and two distinct alternatives. Fit motion and visual codes separately |
| relative_pose, relative_code, both | Same triples as absolute, with an additional loss on the direction and magnitude of the separation in pose, visual code, or both |

Pair training has 8,871,580 eligible ordered comparisons. Triplet training draws from 26,355,870 eligible combinations. The [contact meter](../../../experiments/counter/meter.py) runs a duplicate of the instrumented contact calculation. The unchanged solver supplies the movement. All 6,451,200 replayed commands agreed on physical evolution and aggregate impulses. Contact measurements are training targets and retrospective strata. Forecasts and decisions have no access to them. These are simulated impulses in solver units.

[Counterfactual World Models](https://arxiv.org/abs/2611.24778v1) motivated the additive residual baseline. [ContactWorld](https://arxiv.org/abs/2606.13877v3) motivated testing local contact information. The [paired displacement implementation](https://github.com/zuxinrui/sigma-lewm/blob/0ff8fb40568c1d124c48d79138ad0011cdf04639/slewm/objectives/paired_delta.py#L159-L216) motivated a separate comparison between alternatives. The equations and experiment here are specific to Fiber.

## Registered comparisons

Use all five grips and command 21. For error, average over every eligible ordered pair. The combined error is the Euclidean norm of center error in 224-image pixels and wrapped angle error in radians scaled by 24.5. Report percentage reduction from control error. For choice, report the change in hits divided by the total number of eligible witness choices, in percentage points. Average the three seeds inside each group before resampling. The deterministic baselines have one shared contribution.

| Candidate | Control | Outcome | Threshold for the lower endpoint |
| --- | --- | --- | ---: |
| joint | memory | Error reduction | 10% |
| joint | carry | Error reduction | 0% |
| joint | memory | Choice gain | 0 points |
| joint | motion | Choice gain | 0 points |
| sector | total | Error reduction | 0% |
| relative_code | absolute | Choice gain | 0 points |

Resample 64 complete outline and camera groups 60,000 times with replacement, using PCG64 seed 7410256. Use common draws and two-sided 99.1667% percentile intervals, with tail probability 0.05/12. Recompute the pooled ratios within each draw. Require the lower endpoint to strictly exceed the threshold. Results are conditional on the fixed models and controller's practice distribution. A reduction in error alone cannot establish better choice. A benefit of explicit visual-code prediction for selection requires the joint versus motion comparison. Other horizons, splits, contact strata, grips and recovery results are descriptive. Report all outcomes.
