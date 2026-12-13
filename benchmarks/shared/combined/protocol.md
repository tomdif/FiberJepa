# One checkpoint under a short deadline, without losing the other skills

**Question.** Does the combined policy solve more of the verified 25-move pushes by that deadline? Second, can it keep longer-horizon performance, recover under a new coupled input response, and preserve the earlier model's other abilities?

This is a new local test of simulated image control. The individual mechanisms were motivated by earlier experiments. Selection uses only [practice data](design.md), including the [additional training](../hindsight/README.md) and [path refinement](../secants/design.md) rules. No model may run on these draws until the exact methods, data and analysis have been registered. Generator checks with physical solutions and implementation checks using different images are allowed. The [sampling rules](design.md) include both positive and negative cases of prior exposure. Publish all choices and outcomes.

## Interface and budgets

Use each of the three fitted checkpoints (seeds 0, 42 and 3072) on all cases. At each camera rate the same model, horizon rule, scorer, candidate budget, uncertainty check, response estimate and retry schedule apply in every environment. Start with zero past controls and reset policy memory. The controller receives RGB, the width of the interface, its own recent requests and whether a stream has just started. No commands, clocks or weights are selected based on the environment name. The same weight file handles both camera rates.

Use CPU inference, two PyTorch threads, highest float32 matmul precision, batch size 16, native physics and the first native success. Stop each rollout immediately at a hit. A miss stays at zero in the ledger and costs the whole budget in the mean. Each request must be finite and bounded within `1.000001`. The observation spacing is exactly five or ten commands, with no extra final look. Success during a ten-command block counts at the physical command on which it happened. The controller receives no intermediate measurement. Log every command through termination, hash both the padded requests in float32 and unpadded effective controls in float64. Recreate each trajectory in a separate set of native simulators and require exact agreement on the first success.

| Panel | Cases | Maximum commands | Comparison |
| --- | ---: | ---: | --- |
| New 25-move pushes | 2,048 | 90 | Six variants |
| Same pushes with axes coupled | 2,048 | 90 | Earlier, selected without correction, combined |
| TwoRoom, different wall orientations and openings | 512 | 90 | Earlier, combined |
| FourRoom, three doors to an adjacent room | 512 | 210 | Earlier, combined |
| Reacher, later sources | 512 | 50 | Earlier, combined |
| Cube, later sources | 512 | 50 | Earlier, combined |

This gives **135,168** control attempts and a further independent replay of each one. The two push panels use the same start and target pairs. There are **4,096 distinct cases** across the experiment. Repeated training fits and actuator conditions are related measurements.

## Variants

Use 641 forecasts for every decision by every policy. The number of unique paths is smaller in methods that reserve 128 forecasts for pose checks. CPU time and prior training cost can differ. Report full curves and latency separately.

1. `earlier` is the previously released [Unified](../unified.md) at five commands per image, and [its original sparse version](../interval/README.md) at ten.
2. `pose` uses the original proposals, a cost for predicted moves beyond the image and the selected pose checks. Use the original wider retry schedule at five and the `long25` schedule at ten, which fits a first 25-command attempt into three camera intervals.
3. `curves` replaces 32 initial paths by curved approaches with the pose checks unchanged.
4. `trained` uses this same search and the additional simulated training outcomes selected by the [practice rule](../hindsight/design.md).
5. `steered` additionally uses the [selected forecast direction](../secants/design.md). If unchanged search wins, use `four` for this experimental arm only. The policy selected without input correction is `trained` in that event and `steered` otherwise.
6. `combined` adds the earlier [outgoing-only response estimate](../response/practice.md) to the selected policy. It estimates the action mapping from the images while acting. It must start with no evidence in every trial. The uncorrected comparison on coupled controls has identical training and search.

## Paired decisions

For each of the two camera intervals, use these **eleven comparisons** in order for a total of 22. Interpret each separately. A single gain cannot establish universal improvement.

1. Combined versus earlier, nominal pushes by 25. Test for gain above zero. This is the main success criterion.
2. Same pair by 90. Test for preservation within two percentage points.
3. Curves versus pose, nominal pushes by 25. Test for gain.
4. Trained versus curves, nominal pushes by 25. Test for gain.
5. Steered versus trained, nominal pushes by 25. Test for gain.
6. Combined versus the selected uncorrected control on coupled pushes by 25. Test for gain.
7. Same pair by 90. Test for gain.
8. Combined versus earlier on TwoRoom, by 90.
9. Combined versus earlier on FourRoom, by 210.
10. Combined versus earlier on Reacher, by 50.
11. Combined versus earlier on Cube, by 50.

For decisions 8–11 test for preservation within two percentage points. This is an engineering tolerance set in advance for this simulation suite. Report the paired difference in percentage points, individual gains and losses, both a 95% and a Bonferroni-adjusted 95% family interval. The latter uses a two-sided tail probability of `0.05 / 44` at each end. Use a strictly positive adjusted lower endpoint for a gain, or a lower endpoint above −2 for preservation. A negative adjusted upper endpoint indicates a decline even if it falls within tolerance. Any interval containing zero leaves the sign unresolved.

Resample whole cases with all three fits together. Preserve the four motion groups and case index modulo four for both push panels, the four groups and alternating direction for both room panels, and both sampling groups for the joint-control panels. In each stratum sample the empirical signed difference in successes (−3 through 3) via multinomial counts. Use NumPy PCG64 seed 52864771, 100,000 replicates, ascending case order, five before ten, and linear quantiles. The bootstrap measures sampling variation over cases for fixed fits. If a pair has no individual losses, also show a conservative one-sided bound on the chance of **any** loss across the three fits. With `n` independent cases the bound is `1 − (0.05 / 44)^(1/n)`. A zero-loss preservation decision additionally requires this bound below 2%. Perfect observed scores cannot imply a zero error rate.

Report all other groups, deadlines and comparisons descriptively. The additional data, environment-specific source archives, fixed simulator versions, programmatic route search and conditional sampling limit interpretation. No comparison here establishes performance on physical hardware or superiority to systems evaluated under other protocols.
