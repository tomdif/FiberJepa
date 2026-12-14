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

## Results

**Keep the original loss for the shared predictor.** Removing all contrastive negatives reduced 35-way word recognition from 10,294 to 8,004 correct out of 11,005 clips. The primary difference was −20.81 percentage points [−21.89, −19.73]. The two additional seeds lost 21.09 and 18.44 points. The blend recovered most of the difference but had no clear advantage over the original on this question, at −0.45 points [−0.95, +0.05].

[Plan and weights](frozen/sphere.json) · [Results](scores/sphere.csv) · [Repeat variation](scores/sphere_seeds.json) · [Primary comparison](scores/paired/sphere_s0_vs_unified_s0.json) · [Blend vs original](scores/paired/sphere_mix0_vs_unified_s0.json) · [Sphere vs blend](scores/paired/sphere_s0_vs_sphere_mix0.json) · [External motion](scores/external_sphere.json)

| Test | Original, seed 0 | Sphere, seed 0 | Blend, seed 0 | Original, three-seed mean | Sphere, three-seed mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Isolated word | 93.54% | 72.73% | 93.09% | 93.35% | 73.24% |
| Spoken path choices | 98.24% | 87.30% | 99.02% | 98.34% | 92.97% |
| Familiar LIBERO descriptions | 95.47% | 77.19% | 95.16% | 95.89% | 80.63% |
| Phone activity | 17.25% | 19.72% | 17.05% | 17.44% | 19.95% |
| Watch activity | 16.42% | 17.44% | 16.79% | 16.62% | 17.90% |
| SoundAct, mm per recording ↓ | 35.83 | 39.77 | 36.17 | 35.56 | 40.29 |

Phone accuracy increased for each seed. The seed-zero change was +2.47 points [−1.24, 6.02]. On the separate MotionSense collection, mean accuracy fell from 81.68% to 78.02% with five choices and from 55.73% to 52.57% with all 18. The spoken room test gave the blend 1,014 correct decisions out of 1,024 compared with 1,006 for the original. That is a secondary comparison on familiar interventions using one seed.

### Numerical stability and useful information

| Seed 0 | Effective rank of word predictions | CRIA predicted rank | CRIA target rank | 99th percentile gradient norm | Largest sampled relative change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 14.34 | 15.59 | 16.70 | 15.39 | 0.107% |
| Sphere | 5.97 | 5.94 | 5.95 | 23.35 | 0.116% |
| Blend | 9.51 | 10.16 | 10.13 | 18.79 | 0.100% |

All four additional fits ran through update 26,624. Every step used gradient clipping. A finite optimization trace did not prevent the held-out representation from concentrating in fewer directions. This result concerns our formulation on a unit sphere, the specified weights and this mixture of objectives. No published LeJEPA checkpoint was evaluated here. [Gradient and memory measurements](training/sphere.csv) include concurrent wall times. [The large-gallery implementation](gallery-memory.md) offers a separate way to reduce memory while retaining negatives.

[Download weights and predictions](../artifacts/multimodal-sphere.json) · [External predictions](../artifacts/multimodal-sphere-external.json)

```bash
python tools/artifacts.py fetch multimodal multimodal-development multimodal-interventions
python tools/artifacts.py fetch multimodal-controls multimodal-size multimodal-shared multimodal-external
python tools/artifacts.py fetch multimodal-sphere multimodal-sphere-external
python -m experiments.multimodal.tables sphere
python -m experiments.multimodal.stability sphere --verify-traces
python -m experiments.multimodal.external_more sphere
```
