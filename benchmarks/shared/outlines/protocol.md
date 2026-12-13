# Performance and mechanism tests on new goals

## Question

Can the new contact fit improve 25-move success by itself, and can the complete model retain that advantage with the other skills intact? Test how much of its performance depends on the way paths are constructed, exact projection, scoring contact and estimating the camera. This is a prospectively specified, local simulator study. Earlier papers use different tasks and resource budgets.

The [draw](design.md) contains 2,048 native pushes with 25-command solutions, one further presentation of each with a changed camera, and 512 cases in each of four other domains. That makes 4,096 distinct physical tasks. Treat the two presentations and the three fits as repeated measures. The ordinary T and the two new configurations differ in sampling thresholds. Each has its own results. “Novel” combines the two smaller bodies with equal weight. It refers to the new physical configurations for this checkpoint.

## Fixed controls

Use [the same controller](../../../fiber/unified_v2.py) for every task, with the settings selected on previous [practice](design.md#model-choices-before-testing) alone. One weight file per fit serves both intervals, all goals and all task families. Initialize with zero commands, no observation history and no calibration history. Supply only current and goal RGB, the number of actuators, requests already sent, whether this is the first image and the fixed interval between images. Every model uses 3,588,993 learned parameters and 1,464 other calibration values. An early success ends a trajectory immediately. Means charge the full budget on failure. No command on the way to a later success can retroactively count toward an earlier deadline.

All searches use 129 initial forecasts, three rounds of 128 further forecasts and 128 predictions of 16 finalists under eight small pose changes. The initial pool comes from an estimated endpoint, alternative bends, moving contact points and learned paths. The score combines a global comparison, a predicted local interaction cost and regularization. The projected total is an approximation to a common fingertip endpoint under the fitted free-motion response. It imposes no equality on actual endpoints after contact, clipping, motor correction or replanning. A refined option can be selected even if it differs from the initial proposal.

| Method | Difference | Where it runs |
| --- | --- | --- |
| `previous` | [Combined](../combined/controller.md) with hindsight paths and ordinary online correction | All |
| `contact` | Replace only the previous local predictor with [restart training on extra images](../rollout/README.md) | Native pushes |
| `v2` | Joint fit with [finish proposals](../continuation/README.md), matched durations, selected response correction and automatic visual registration | All |
| `geometric` | Replace the 64 learned proposal slots with the remaining geometric candidates from the preexisting bank, including retries | Native pushes |
| `smooth` | Use the inverse plan and 128 matched smooth bends. Retain previous suffix reuse when eligible. Keep projection and all scoring and refinement | Native pushes |
| `clamp` | Replace projection to a common command sum everywhere in active proposals and updates with independent clipping at the motor bounds | Native pushes |
| `global` | Give the local forecast term zero score weight. Keep the global term and regularizers. Pose and interaction measurements can still enter proposals | Native pushes |
| `aligned` | Previous model with the same goal-derived registration used by v2 | Tilted pushes |
| `raw` | Joint model without registration | Tilted pushes |

The four component removals all start from v2. No control changes the number of forecasts. The geometric and smooth controls bypass parts of proposal generation. The local-score control still computes the forecasts. These are matched counts, with different runtime costs. Even the clipping control retains endpoint-informed proposals and approximately zero-mean perturbations. It measures the incremental value of enforcing the sum. It does not remove all endpoint information. [Per-instance interventions](../../../experiments/shared/outline_methods.py) use private method bindings. [Projection check](../../../experiments/shared/v2_check.py) exercises complete 90-command schedules on practice frames.

The visual estimator fits four visible border lines from the first goal image. If it fails, the image is outside the expected format, corners would be too far outside the image, or corner displacement is under two pixels, pass the pixels through exactly. Use a fixed map for each stream. The renderer alone knows the true camera pose. The estimator presumes a visible reference square. The extra resampling can degrade detail even when this geometry is correct.

## Accounting and integrity

| Presentation | Cases | Methods | Commands | Attempts |
| --- | ---: | ---: | ---: | ---: |
| Native pushes, three bodies | 2,048 | 7 | 90 | 86,016 |
| Same pushes, changed camera | 2,048 | 4 | 90 | 49,152 |
| TwoRoom | 512 | 2 | 90 | 6,144 |
| FourRoom | 512 | 2 | 210 | 6,144 |
| Reacher | 512 | 2 | 50 | 6,144 |
| Cube | 512 | 2 | 50 | 6,144 |
| **Total** | | | | **159,744** |

Each cell includes three fits (0, 42 and 3072) at both observation intervals (5 and 10). Use CPU, two PyTorch threads, highest float32 matmul precision and batches of 16. Use the original native simulator grade for every episode. Do not give the controller a final image at 85 when using ten-command intervals. Store bounded float32 requests through the first hit or limit. Hash the zero-padded requests and unpadded effective float64 commands. Reset independently, recreate the images, replay each action sequence and require agreement on first hit. All runs must be accounted for, including failed tasks. Reject nonfinite commands, partial ledgers, changed hashes and numerical failures. Do not select settings on partial results.

## Thirty-six primary comparisons

At each interval use the following list in order. A positive number favors the first method. For each group that contains multiple bodies, stratify by both body and motion. The primary training comparison is `contact` against `previous`. The primary deployment comparison is `v2` against `previous`.

1. On the standard T, then on both new bodies together, compare contact training by command 25. In each group also compare complete v2 with previous by commands 25 and 90. Six comparisons.
2. On the native standard T by 25 compare v2 with geometric, smooth, clamp and global in that order. Four comparisons.
3. On the tilted standard T, then on both tilted new bodies, compare v2 with raw and with aligned by 25. Four comparisons.
4. At the final budget compare v2 with previous on TwoRoom, FourRoom, Reacher and Cube in that order. For each, require the adjusted lower bound to exceed −2 percentage points for preservation. Four comparisons.

At both intervals, every other directional improvement requires an adjusted lower bound above zero. A negative upper bound indicates a loss. A change can lie within the tolerance for preservation while favoring the earlier model. Report every primary result, including unresolved effects. All other comparisons and disaggregated results are descriptive.

For each comparison, average over all three fits per task, preserving their pairing. Within each motion or source stratum, draw with replacement from tasks, with the original number of tasks per stratum. Use 100,000 samples via multinomial counts of each possible paired difference summed over fits. Use NumPy PCG64 seed 183042848 in [contrast order](../../../experiments/shared/v2_lock.py), five-command comparisons before ten. Use linear interpolation at both ends. Report 95% intervals and two-sided Bonferroni intervals (family error 5%, 36 tests). Use the latter for decisions. When no paired losses occur, also require the exact one-sided upper bound on the probability of a case with any loss to be under two points at the same per-tail error for a preservation claim. The fixed training fits and simulated task distribution limit generalization.
