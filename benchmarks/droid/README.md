# DROID offline evaluation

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
