# How quickly can the policy solve the original T?

## Question and scope

We use the unmodified [Push-T Pro grader](https://github.com/halcdev/jepa-dojo/tree/24f06e93ef572a6c72ff5e7ee66b9609aec57e1b/jepa_dojo/pusht_pro) for a transfer check. The moving part is a standard T in this test. The camera looks straight down. The new controllers were developed on varied shapes and cameras in the same simulator family. Each receives only goal and current RGB images and its own history. The controller cannot inspect the evaluator, use the simulator to plan or read a task index.

Both public task sets have been used previously by this project. We know the [earlier scores](../pusht-pro/README.md). This study checks whether the new short-budget behavior carries over to the standard T. Its results are descriptive. There is no unseen-test claim or leaderboard submission.

## What is fixed before grading

- Use the released `dev` and `test` arrays, 500 tasks in each, unchanged. The expected digests are `a59d7b7b2901` and `3ccbb0b6d3c8`. Run each panel once per configuration. Keep even the most difficult starts.
- Use the four controllers and three fits in the [registry code](../../experiments/tempo_pro/design.py). Fit 0 is primary. Fits 42 and 3072 test sensitivity to training. Use each fit on every task. No model or option selection will follow development grading.
- **Contour** uses the earlier calibrated model, geometric planner and action schedule. **Tempo** uses the subsequent clock, action flow, route construction and contact predictor. **No routes** disables both intermediate waypoints and predicted-state branches within Tempo. **Pose only** replaces only the contact predictor with one trained without either embedding loss or the spread penalty. Its action and time networks share Tempo's teacher history.
- For each controller use its normal RGB interface with board detection. Use 384 motion forecasts per command and a 14-command horizon. Each invocation receives all 500 scenes in the same batch. The first 25 actions use the short controller. Afterward [the same wrapper](../../fiber/tempo/recovery.py) permits rolling replanning and a corner response until the last possible entry at 291. Once solved, the grader replaces the task's commands with zero.
- Freeze source, weights, grader and task digests in the registration before starting. A preflight may use the two archived engineering images and synthetic inputs for interface checks. Keep the original outputs, report errors and resume only missing runs. The first numeric output of a completed run cannot be replaced.

The [training protocol](../tempo/protocol.md) specifies synthetic play, additional closed-loop practice and visual timing labels. This is a different training budget from Pro's original play-only fits. The original fits also used a different planner. We will show their archived results separately as historical context.

## Measures

The **official measure** is success by 300 commands. Report the grader's Wilson interval, step median among successes and difficulty categories separately by split and fit. A valid hold requires the center within 20 simulator pixels and the angle within 20 degrees on ten consecutive post-command samples. The pusher has no target. Every action lasts one tenth of a simulated second.

As a **secondary speed measure**, report success by command 25 using the grader's first completed holds. Show the other caps listed in the registry and the first hold time for every task. Report paired differences at 25 between Tempo and each of the three contemporaneous controls, including wins and losses. Give descriptive nominal 95% percentile intervals obtained by sampling the 500 task indices with replacement 50,000 times using PCG64 seed 81393. Keep all fits of a task together. Report counts for every fit, the primary fit and the equal-weight mean. No threshold or fitted model is selected on these results.

## Integrity checks

Keep the unmodified JSON lines from the grader. Require zero privileged imports and nonfinite actions, standard time limits and no premature termination. Require the two starting image digests and the measured initial geometry to match across controllers and fits within a split. Archive each proposed action, controller state, fitted outline, braking and recovery flag. After policy execution, independently replay the recorded actions from the public starts with the original Warp simulator. Require the official rate, interval, step median and breakdowns to match. Record the executed commands, simulator states and first hold command for each task. Any incompatible run is disclosed separately.
