# DROID offline evaluation

[Scores](summary.json) · [Every window](windows.csv) · [Pre-evaluation registry](lock.json) · [Weights](https://github.com/tomdif/FiberJepa/releases/download/research-v1/droid-models.zip) · [Actions and checks](https://github.com/tomdif/FiberJepa/releases/download/research-v1/droid-runs.zip)

[Full comparison with released optimizers](references.md) · [Per-clip head-to-head data](reference-clips.csv)

## Results

On the 16 curated clips the three full fits have mean Fréchet skills **0.5586, 0.4953 and 0.5391**. Their average is **0.5310**. All 48 fit-by-clip scores are positive. Averaging fits per clip before comparing, the full prediction beats its straight-path control on 14 clips and loses on two. It beats the separately trained aligned control on nine and loses on seven. The sample is small, deliberately selected and public.

The larger uniform group exposes an important failure. **The untrimmed full score is −3.1570.** Eight of 1,343 recordings have less than 5 mm of reference motion. The minimum nonzero displacement scale is just 8.37 micrometers. An error of a few centimeters divided by that scale can produce a large negative number. Every score remains in the table. The evidence-based gate chose to stay still on ten windows, improving the mean to 0.4855. Its decision uses the two images. A retrospective restriction to actual motion of at least 5 mm would give 0.4880 for the full model, but requires knowledge of the demonstrated path.

| Sample | System | Mean skill | Median | Pooled skill | Mean distance, m | End XYZ L1, m | Positive / defined |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Curated | Full | 0.5310 | 0.5936 | 0.5350 | 0.1799 | 0.0972 | 48/48 |
| | Straight | 0.3530 | 0.3588 | 0.3917 | 0.2354 | 0.0972 | 45/48 |
| | Aligned | 0.5172 | 0.5662 | 0.5131 | 0.1884 | 0.1038 | 48/48 |
| | Gated | 0.5310 | 0.5936 | 0.5350 | 0.1799 | 0.0972 | 48/48 |
| Uniform confirmation | Full | −3.1570 | 0.5555 | 0.5526 | 0.1380 | 0.1038 | 3,773/4,029 |
| | Straight | −1.9824 | 0.4661 | 0.4828 | 0.1596 | 0.1038 | 3,657/4,029 |
| | Aligned | −8.9589 | 0.5461 | 0.5518 | 0.1383 | 0.1034 | 3,790/4,029 |
| | Gated | 0.4855 | 0.5555 | 0.5531 | 0.1379 | 0.1036 | 3,771/4,029 |
| Gripper-closing confirmation | Full | 0.4875 | 0.5397 | 0.5449 | 0.1344 | 0.0937 | 3,252/3,393 |
| | Straight | 0.3906 | 0.4214 | 0.4455 | 0.1638 | 0.0937 | 3,090/3,393 |
| | Aligned | 0.4908 | 0.5386 | 0.5450 | 0.1344 | 0.0943 | 3,248/3,393 |
| | Gated | 0.4875 | 0.5397 | 0.5437 | 0.1348 | 0.0942 | 3,237/3,393 |

The median uses the mean of the three scores on each clip. Pooled skill uses the ratio of sums defined below. Positive counts use individual fit-by-clip scores. The motion gate triggered on zero of 16 curated clips and eight of 1,131 gripper-closing confirmation windows. There were no undefined scores. Relative to 1,536 allocated confirmation episodes, 193 lacked a uniform window and 405 lacked an eligible gripper-closing window. All 1,131 episodes in the latter group contribute to the former. Do not add the group sizes. The corresponding development groups contain 1,319 and 1,122 episodes. Gate decisions there affected 15 and four windows respectively.

### Recompute the measurements

The compact check uses NumPy, the published model identities and clip records. The full check also reconstructs every straight and gated control, remeasures distances from XYZ increments, and checks agreement with the official per-clip metrics. No video download is required for either check.

```bash
python -m experiments.droid.analyze
python tools/artifacts.py fetch droid-runs
python -m experiments.droid.analyze --traces results/droid/panel
```

The [registration](https://github.com/tomdif/FiberJepa/commit/9364d7e) covers the seven checkpoint hashes, split membership, input manifests and evaluator. The following protocol was [recorded before scoring](https://github.com/tomdif/FiberJepa/commit/06706e3). The restriction by observed motion above is a diagnostic added afterward.

## Question

Can two exterior-camera images predict the path a human demonstrator took between them? The endpoint alone is ambiguous. Different paths can reach the same position, and multiple grasps can be valid. This evaluation measures agreement with the recorded action sequence. It cannot tell us how often a real robot would complete the task.

## Protocol fixed before scoring

The primary test follows [H-JEPA](https://github.com/kevinghst/H-JEPA/blob/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7/docs/RESULTS.md) on its 16 curated waypoint clips. Use the public v2 file with 36 action increments at 5 Hz, the authors' reader and center crop, the left exterior view and no earlier actions. Use only the first and last images for inference. The model outputs one deterministic sequence of 36 seven-dimensional pose and gripper increments. No feedback is available.

- **Primary.** Use the raw full model. Correction 0, scale 1, no image augmentation at inference, no abstention. Use the final parameter average at step 24,999, without selecting among training snapshots.
- **Straight path.** Replace only XYZ with the mean predicted XYZ increment repeated at every step. This control preserves the predicted destination, rotation commands and gripper sequence. It tests whether the path shape helps.
- **Training control.** Apply the same evaluation to a separate aligned model trained without the forward coordinate tracking and latent prediction terms. Its inverse prediction, visual displacement, path, endpoint and representation regularization objectives remain. Removing both terms does not isolate the embedding loss alone.
- **Motion threshold.** Separately apply a single evidence network trained to estimate peak motion from the two images. Hold all actions at zero if its score for movement above 5 mm is below 0.5. Report how many windows trigger this decision. Include every stationary prediction in the evaluation. This choice used development observations.

Use training seeds **1, 1000 and 10000** for the full and aligned models. Use one shared motion classifier trained with seed 400. The deterministic Fiber path has no planner seed. Report per-seed and per-clip results. Treat the fits as repeated measurements on each clip. Reference runs use the published model seeds and the authors' three planner seeds separately. Any discrepancies with the paper must remain visible.

## Reference solver settings

The primary reference follows [the authors' shell script](https://github.com/kevinghst/H-JEPA/blob/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7/h_jepa/scripts/eval_droid.sh) and [its YAML defaults](https://github.com/kevinghst/H-JEPA/blob/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7/h_jepa/config/eval/droid_l2.yaml). LeWM uses a learning rate of 0.01. HWM and H-JEPA each use 0.01 at the first level and 0.3 at the second. A [source comment](https://github.com/kevinghst/H-JEPA/blob/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7/h_jepa/droid_eval.py#L10-L17) gives 0.01 at the second level for H-JEPA. We include this as a separate sensitivity check on the same clips and seeds. The default remains primary regardless of which performs better.

## Data separation

Use the [H-JEPA DROID distribution](https://huggingface.co/datasets/jepa-world-models/h-jepa#droid) with the 16 evaluation episodes removed. The authors disclose that 62 of 64 monitoring paths also occur in their training CSV. We therefore create independent development and confirmation groups from the 74,896 unique training-list paths. The [cache builder](../../scripts/cache_droid.py) uses permutation seed 932835. The first 1,536 episodes are for development, the next 1,536 for confirmation and the remaining 71,824 for training. Both exterior cameras of a source episode stay together.

A training example consists of RGB observations at the start, an intermediate time and the end, plus 36 logged action differences. The [sampler](../../scripts/train_droid.py) chooses the intermediate time during training. Usable windows require a full 36-action span. Evaluation of the larger confirmation group reports one uniform left-camera window per eligible episode and a separate sample with positive gripper closure. The two groups may contain episodes in common. Show the eligible window counts, missing windows and undefined scores for each.

## Measures

Let $D$ denote discrete Fréchet distance between the two cumulative XYZ paths including the origin. Let $R$ denote the maximum distance of the recorded path from the origin. The upstream score is $1-D/R$. Perfect path agreement gives one. A stationary prediction gives zero for a moving reference. An error larger than the reference motion produces a negative score.

The primary statistic is the untrimmed arithmetic mean over all defined clip scores, as in [the released metric](https://github.com/kevinghst/H-JEPA/blob/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7/h_jepa/traj_metrics.py). The only exception is the upstream rule for $R$ at or below $10^{-9}$. Very small movement can make the mean unstable. Report the median, $1-\sum D/\sum R$, mean distance, net translation L1 error and the number of positive scores as diagnostics. These quantities must remain separate. A high median cannot replace a negative primary result.

## Attribution

DROID, Alexander Khazatsky and colleagues, [Robotics: Science and Systems 2024](https://arxiv.org/abs/2403.12945). H-JEPA, Wancong Zhang and colleagues, [2026](https://arxiv.org/abs/2610.06805). DROID is provided under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [the changes and attribution details](../../THIRD_PARTY.md).
