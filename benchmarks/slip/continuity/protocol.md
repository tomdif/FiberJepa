# Can evidence from one job help on the next?

The robot finishes a job. Its next job starts with a different object, target and camera. Sometimes the new object has the same contact grip. Sometimes grip changes without any visible warning. Can the robot gain when its old estimate is useful and limit the damage when it is stale?

Before the first trial we publish this protocol, [all settings](settings.json), [positions](cases.csv), [grip pairs](grip.json), the [runner](../../../experiments/slip/continuity.py), [analysis](../../../experiments/slip/continuity_report.py) and [input digests](lock.json). The [first pilot](../calibration/) and [second pilot](../compatible/) were exploratory. We examined partial counts and the distribution of visual summaries on those development jobs before choosing these rules. We have no outcome data from this panel at registration.

## Information and cost

- Each job starts from scratch and lasts 25 commands. The first job uses the visual controller with fit 0. Its first 12 executed commands and 13 image-derived observations, including the opening observation, plus visible geometry are the only source of transferable information. Each target predictor encodes the same log in its own coordinates. The memory is 16 accumulated values plus an observation weight. The previous goal, pose, controller state, grade and true coefficient are excluded. No extra calibration actions are available. A pair costs 50 commands if collected from scratch. A dedicated 12-command probe plus the target alone would cost 37.
- Compare nine conditions per target and fit. **Reset** clears all previous evidence. The four other rules each receive either the same-grip history or the one generated on the other grip. The suffix `_wrong` marks a changed grip. This choice is made by the evaluator. The policy sees the evidence, never the indicator. Each prior is reused for both possible target grips. A previous task with little observed motion stays in the study.
- **Carry** adds the full previous sum to the new one. **Fade** limits the old weight to three observations, then multiplies it by exp(−0.90 w) where w is accumulated new evidence. **Late** limits the old weight to four observations and multiplies it by min(1, 2w). **Agree** uses this same rule with one extra factor, sigmoid(12 (c − 0.38)), where c is cosine similarity of the two 16-dimensional sums. [The code](../../../experiments/slip/compatible.py) defines the behavior near zero. The two waiting rules must match reset on the first command. Carry and Fade can use old evidence immediately.
- All target controllers use the same [image-only visual model](../design.md) within a fit, the same base Tempo model and the [same planner and grading rule](../transfer/protocol.md). No fitting, stretching the deadline, physical state input, force measurement or extra view is allowed. Every move uses 192 proposals and 192 refinements of length 14. The first command is executed. The same planner randomness does not guarantee identical proposals after refinement. The binary endpoint requires ten successive post-command poses within 20 board units and 20 degrees by command 25.

## Fresh draws

Use the first eligible draw from 786037846 onward under the [timing sampler](../../../experiments/tempo/clock_panel.py), including the timing and grip transfer panels in the exclusion list. The accepted seed is 786037860. The 256 settings have distinct outlines, camera parameters, planning seeds and five-coordinate start and target poses within this study and relative to the covered earlier evaluation schedules. This concerns exact identities, with no guarantee of large geometric distances or novelty relative to every training example.

For j from 0 to 127, pair group j with group j + 128. Keep row i of 40 fixed across both groups. Draw two coefficients per pair with PCG64 seed 732115691, one uniform from 0.04 to 0.24 and the other from 0.40 to 0.95. Cast to float32, excluding duplicates and coefficients in practice, development and the registered grip transfer panel. Each applies to fingertip and wall contact throughout a job. No grip-dependent appearance changes. Use both directions of each grip change. Conditions share the goal, opening view, camera, start and planning seed for a given job. Check that the first action at fixed prior is identical across target grips.

There are 128 × 40 × 2 = 10,240 previous jobs. Each of the nine target conditions uses 10,240 targets per visual training seed (0, 42, 3072). This gives 276,480 target runs and **286,720 total runs**. Counting both ways of using a prior does not double the reset trial count.

## Five primary comparisons

Pool lower and higher target grips equally. For each comparison take binary success of the first policy minus that of the second. Average within each pair of groups over 40 tasks, two target grips and three fits. For the final comparison also average both previous-grip assignments for each target, using one shared reset reference. This is an equal mixture of persistent and changed grip, not a measured rate of change in a deployment.

| First | Second | Evidence sought |
| --- | --- | --- |
| `carry` | `reset` | Old evidence helps under stable contact |
| `agree` | `reset` | The selective rule keeps some benefit |
| `agree_wrong` | `late_wrong` | Agreement helps beyond waiting when grip changes |
| `agree_wrong` | `reset` | The loss in changed grip is bounded within one percentage point |
| Equal mixture of `agree` and `agree_wrong` | `reset` | Net benefit with a 50% chance of change |

Resample the 128 complete pairs of groups jointly with replacement 100,000 times using PCG64 seed 337876352. Use two-sided percentile intervals at 99% per comparison, a Bonferroni family of five. Require a lower endpoint strictly above zero for a gain. The fourth comparison uses a prespecified lower bound strictly above −1.00 percentage point, a design tolerance of one lost solve per hundred attempts. This permits a small loss and cannot establish zero harm. Interpret the rule as useful under the equal mixture only if that mixture shows a gain and the changed-grip comparison meets the tolerance. All inference is conditional on these fits, the simulation, grip ranges and job generator.

Publish the entire table, successes by fit, paired wins and losses, failed entries, and direction by pair of groups. The additional comparisons in the lock, individual grip ranges and 95% intervals are descriptive. An action replay must recover poses, fingertip trajectories, velocities and grade exactly. The runner checks the encoding of each previous job against the stored prior. Only progress counts and exit status will be read until completion. If interrupted, resume under the same lock and replay existing records. Disclose discrepancies before interpretation.

```bash
python -m experiments.slip.continuity verify
python -m experiments.slip.continuity run
python -m experiments.slip.continuity replay
```
