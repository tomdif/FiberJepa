# Does the shared policy fix contact failures on new episodes?

We chose [one policy](../policy.md) on [development data](../discovery.md) and fixed it in [e1046ac](https://github.com/tomdif/FiberJepa/tree/e1046ac/fiber/shared) before rerunning familiar public starts. At design time we know all of the development results and some public scores. We have seen the [reset audit](../families.md), the generated tasks, their solutions and the distributions of heights and elbow angles. We have no rollout scores from this confirmation panel. The data are public and reproducible. They are withheld from our model selection process.

## Data and outcomes

The evaluator reads the [ordered draws](draws.csv). Match hashes of the two 224 × 224 RGB frames for every task before scoring. Keep every listed case even if its reset family occurred in training. We will report all arms, all three training seeds (0, 42, 3072), and all eight panels. The unit of task difficulty is a case. A training repeat is paired with the other two at that case.

| Panel | Cases | Sampling |
| --- | ---: | --- |
| Reserved sources, one panel per task | 4 × 64 | [Split preserved before training](../design.md). One random valid start per episode. Equal task weights. |
| Later PushT | 2,048 | [Beyond the fitting prefix](../../../experiments/shared/offprefix.py), after removing the first 256 draws used for development. |
| Generated PushT | 1,024 | [Verified new scene pairs](../arrangements/README.md) with a feasible 25-command witness. Translation, rotation, return, avoidance with 256 each. |
| Reacher | 1,024 | [Later sources](../../../experiments/shared/strain.py), 512 random and 512 with absolute recorded goal angle of joint two above 2.845 radians. Disjoint from the 256 practice episodes. |
| Cube | 1,024 | Later sources, 512 random and 512 whose block height starts at or below 0.025 and ends at or above 0.10 in the recording. |

All archive panels use one random window per selected episode, with the goal 25 commands later. For lifting and extreme angles draw uniformly over qualifying episodes followed by a uniform qualifying window. See the [sampling implementation](../../../experiments/shared/sampling.py) for exact PCG64 seeds and draw order. State, offset, reference plans, group, environment reset seed and success information are evaluator-only. Exclude episodes used in any of the matched training pools. Earlier specialists and broad feasibility fits used other pools and are ineligible.

For every controller start with zero prior commands, reobserve after each block of five moves, and stop at the first native success or after 50 commands. Keep the native simulator action handling and record each applied request. For Fiber require commands in [−1, 1]. Check and report any larger requests from INTACT without changing its commands. Score by the first successful command, using zero in the ledger for a miss. The primary endpoint is success by 50. Also report time to success charging misses 50, all 50 cumulative deadlines, and a separate 25-command endpoint. No Fiber controller sees an environment identifier. The reference actor uses the authors' PushT head.

## Controllers

Use each rule unchanged across every applicable task. The same [three global fits](../../../experiments/shared/fit.py) underpin `paths` and every standard tracker. For each training seed assemble the final networks exactly once, verify the component tensors, record all digests and publish the lock before scoring any of these cases. Do not replace weights or parameters after seeing test outcomes.

| Name | Difference from `shared` |
| --- | --- |
| `shared` | The released [3,008,653-parameter controller](../../../fiber/shared/policy.py). One search setting on every task. |
| `paths` | Earlier global model alone, 41 candidates. This is the primary comparison with the former system. |
| `simple` | Earlier 2,655,791-parameter `bare` model with no alternative-path search. |
| `smooth` | Replace the initial detours and approach paths with smooth bends. Retain suffix reuse, local scoring and the 225-candidate budget. |
| `clip` | Replace every bounded equal-sum projection of search alternatives with actuator clipping alone. Includes the suffix and refinements. The original proposed changes can still have zero sum. |
| `no_motion` | Omit the local movement forecast from the score. Retain the learned regions, geometric proposals, correction and other visual score. |
| `no_late` | Disable the two late error corrections. Command schedules and observation times stay identical. |
| `no_local_code` | Train local motion without the local future-code loss or its variance regularizer. Retain measured pose targets. |
| `no_global_code` | Train the global network without explicit future-state and future-representation losses. Retain action alignment, inverse prediction, latent regularization and action supervision through the predictive network. |
| `no_codes` | Apply both training controls. The predictor still receives gradients through action prediction. |
| `e5` | [INTACT E5 Direct](../peer.md) with the same five-command visual feedback. **Generated PushT only.** It has a different training set, a task-specific head and no matched search budget. |

These are comparisons of control outcomes. Comparing `paths` or E5 with `shared` changes compute and multiple design choices. The eight tracker arms use 225 forecasts per decision but differ in the work per forecast. All Fiber sources are [here](../../../experiments/shared/controls.py). Exclude the paired-intervention variant from this demonstration-only experiment.

## Eight primary contrasts

Each difference is `shared` minus the named control in percentage points at command 50. Require a strictly positive lower bound for evidence of improvement and report negative differences too. The eight contrasts form one family.

| Panel | Control | Question |
| --- | --- | --- |
| Four reserved panels combined | `paths` | Does the change improve the matched mixture? |
| Later PushT | `paths` | Does it repair the largest weakness on new episodes? |
| Generated PushT | `e5` | Does the complete controller beat the reference here? |
| Generated PushT | `no_motion` | Does ranking paths by predicted local motion help? |
| Generated PushT | `smooth` | Do targeted approaches help beyond smooth alternatives? |
| Generated PushT | `clip` | Does enforcing the common sum help beyond the proposal geometry? |
| Later PushT | `no_codes` | Do the extra predictive training objectives together help? |
| Extreme elbow angles | `no_late` | Do late control corrections improve recovery? |

Use 100,000 paired percentile bootstrap draws, PCG64 with seed 98557031, and two-sided 99.375% intervals (Bonferroni over eight). Resample original reset families on archive PushT, keeping the draws within a family intact and recomputing the episode-weighted difference. Resample independent episodes on other archive tasks and independent scenes within each of the four generated groups. Preserve the three fits, both methods and every deadline within a resampled case. Average the four task rates equally for the reserve and the four scenario rates equally for generated PushT. Estimate paired differences directly. This bootstrap describes variation across the sampled cases conditional on three particular training fits. Near ceiling, an interval can collapse when there are no discordances. A zero-width empirical interval does not establish equivalence or perfect population performance.

Also show wins and losses, per-fit results, equal-weight summaries, the later PushT subset with no reset in training or either development panel (320 cases in 23 families), random and stress strata, and every other comparison as descriptive evidence. No subgroup can rescue an unsuccessful primary contrast. No pooling across public draws, generated scenes and archive tests to claim an overall leaderboard rank.

## Verification

Save every requested action at float32 precision, its hash after zero padding and the first success. Test the data boundary and controls separately on synthetic examples. Verify completed files against the lock before reuse. Each file uses a fresh simulator pool and consistent case order. Physically replay every file from reset and check the first-hit record. Report any interruption, replay inconsistency or predeclared rule change. Inspect only completion and error status until the collection is complete. Run any later failure analysis as a separate diagnostic. Keep the original results intact.
