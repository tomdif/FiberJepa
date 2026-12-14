# Can predictive learning work without contrastive negatives?

The standard recipe asks a prediction to find its partner among other examples in a batch. Some of those examples could be equally good partners. Scoring every pair also builds a matrix that grows quadratically in the number of examples for one-to-one matching. This follow-up replaces that objective throughout the eleven-source model. It changes no inference operations.

## Two ingredients

1. Align corresponding predictions and independently encoded targets. Average their cosine similarity over matched pairs. Keep the existing label table when more than one recording has the same word.
2. Encourage a range of directions on the unit sphere on each side separately. A model that always gives one answer can achieve perfect agreement but has no predictive value.

[LeJEPA](https://arxiv.org/abs/2511.08544) uses random projections and a characteristic function test against a Gaussian. Fiber already emits unit vectors. Here we use the finite-dimensional distribution of a projection of a uniformly distributed unit vector. We make no claim that this choice is optimal for semantic or physical targets.

For dimension $d$, choose 64 independent random unit directions each training step, with a separate random generator keyed to seed and batch number. For each direction $v$, measure the empirical characteristic function of $\sqrt{d} z^\top v$ at eight frequencies from 0.5 through 4.0 in increments of 0.5. Average the squared complex discrepancy from the reference, with weights proportional to $\exp(-t^2/2)$, and average across projections. To compute the real reference, use the cosine series with even moment ratio $m_{2k+2}/m_{2k}=d(2k+1)/(d+2k)$ and $m_0=1$. The imaginary reference is zero. The [implementation](../../fiber/multimodal/training/spherical.py) uses 48 recurrence steps.

The loss is four times one minus the mean paired cosine, plus twelve times the mean of the two discrepancies. Evaluate the diversity term once per target prototype for a label table. Both branches receive gradients. The replacement scales linearly in batch size with fixed dimension, directions and frequencies. It may have a higher constant cost at small batches. Other supervision, including numeric forecasts, paired physical interventions, labels and inverse control, stays in place. The resulting experiment is not fully self-supervised.

## Registered comparison

Keep [the original schedule](README.md#training-on-eleven-sources), including batches of 128, 26,624 updates and 4,436,016 weights. Use the final checkpoint in every case. Before fitting we tested plumbing on a short 78-update run. The existing benchmarks and original scores informed this follow-up.

| Name | Seed | Training option | Reference |
| --- | ---: | --- | --- |
| sphere_s0 | 0 | `--alignment sphere` | unified_s0 |
| sphere_s42 | 42 | `--alignment sphere` | unified_s42 |
| sphere_s3072 | 3072 | `--alignment sphere` | unified_s3072 |
| sphere_mix0 | 0 | `--alignment blend` | unified_s0, sphere_s0 |

The blend averages the entire original and replacement alignment losses equally. In sphere-only training traces, matching statistics show paired cosine, so they are not classification rates. Use the common galleries at evaluation.

The primary comparison is 35-way word retrieval from spoken clips, top one on the original test split for seed 0 against its reference. Repeat at the two other seeds, and compare against the blend at seed 0. Include phone and watch activity prediction, spoken decisions, intervention order, physical errors and all other original measures. Check the effective rank of the centered speech-to-word predictions and of the predicted and target state codes in CRIA. For each matrix use the exponential entropy of the normalized squared singular values. A high rank alone does not imply useful prediction. Check for non-finite updates, changes in gradient norm, memory and throughput. Concurrent jobs can affect training speed.

[Training identity checks](../../experiments/multimodal/freeze.py) · [Tests](../../tests/test_multimodal_spherical.py)
