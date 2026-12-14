# An additional size study on the full data mixture

This is an extension to the [eleven-source plan](protocol.md). The primary model remains Small, seed 0. We chose the additional runs while the original training was in progress and before scoring any eleven-source checkpoint. We already had the earlier [development results](interventions.md). No new data enter this study.

**Question.** If we keep the source schedule, sample identities and interventions fixed, does a wider and deeper model improve predictions across modalities, and at what cost?

Use one A100 and the same seed, 42, for the four rows. Reuse the already declared Small repeat. Request 26,624 updates with batch size 128. The model sees 3,407,872 sampled examples, including repeated windows and structured groups. It sees the same sequence of batches as each other size. The larger learning rates are reserved for the two smallest models. Training is BF16 with FP32 parameter storage, clipping at 1, a relative update measurement every 64 steps, reciprocal prediction, ordered commands, signed areas, the shared response readout and file-backed media.

| Size | Width | Slot layers | Slots | Decoder layers | Latent dimensions | Parameters | Peak learning rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Micro | 96 | 2 | 8 | 2 | 96 | 1,035,048 | 0.0004 |
| Small | 192 | 4 | 12 | 2 | 128 | 4,436,016 | 0.0004 |
| Base | 320 | 8 | 16 | 3 | 192 | 17,086,608 | 0.0003 |
| Large | 512 | 12 | 24 | 4 | 256 | 56,327,584 | 0.0002 |

Use the [training command](README.md#training-on-eleven-sources) with the corresponding `--name unified_micro42`, `--name unified_s42`, `--name unified_base42` or `--name unified_large42`. Change `--seed` to 42 and set `--size` and `--lr` as above. To reproduce source digests use [64c8d45](https://github.com/tomdif/FiberJepa/tree/64c8d45). For Large only, apply [this one-line preset](large.patch) with `git apply --unidiff-zero`. The preset is also in the current model registry.

Compare development curves, actual parameter changes, training memory, held-out performance and test-time cost. Use the same tasks, transfer partitions and measurement definitions as the primary study. Show the best and worst changes across sources. Never pick a different size for each headline score. Retain the primary three-seed analysis separately. Count sampled episodes only once when estimating uncertainty. Repeated subjects, demonstrations and tasks can recur across training runs.

This is a fixed-exposure comparison of four training recipes. Different learning rates, head counts, latent dimensions and work per example all matter. Wall-clock training time includes concurrent jobs on a shared GPU. It does not measure dedicated throughput. Inference is measured separately. These samples cannot establish an asymptotic scaling law.

## Results

**All four sizes finished, but extra capacity had different effects on different skills.** A larger model consistently improved word recognition, predictions of arm displacement on SoundAct and commanded motion on CRIA. The largest model also had the worst DROID position error. For unfamiliar LIBERO task names, performance fell sharply from Base to Large.

[Registered weights](frozen/scale.json) · [New checkpoints, traces and predictions](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-scale.zip) · [Checksums](../artifacts/multimodal-scale.json) · [Small and its repeats](scores/shared.csv) · [Other sizes](scores/scale.csv) · [Large vs Small](scores/paired/unified_large42_vs_unified_s42.json)

| Seed 42, final update | Micro | Small | Base | Large |
| --- | ---: | ---: | ---: | ---: |
| Parameters, millions | 1.035 | 4.436 | 17.087 | 56.328 |
| Spoken words, 35 choices | 89.90% | 93.28% | 93.99% | 94.37% |
| Spoken path decisions | 94.53% | 98.54% | 98.34% | 98.24% |
| Cart order at equal command total | 73.52% | 73.67% | 74.89% | 74.50% |
| Phone activity, 18 choices | 20.68% | 18.46% | 19.67% | 19.23% |
| SoundAct error, mm per recording ↓ | 43.32 | 36.00 | 35.47 | 33.80 |
| CRIA error with commands, mm ↓ | 8.08 | 6.91 | 6.65 | 6.38 |
| CRIA, new tasks, mm ↓ | 9.00 | 8.16 | 7.43 | 7.25 |
| DROID error, cm ↓ | 6.53 | 6.54 | 6.63 | 6.81 |
| LIBERO, 32 familiar descriptions | 94.69% | 96.56% | 95.00% | 95.31% |
| Eight new descriptions alone | 20.96% | 44.64% | 46.66% | 23.84% |
| Same new queries among all 40 | 0.39% | 5.82% | 6.60% | 0.54% |

Moving from Small to Large improved word recognition by 1.08 points [0.56, 1.63]. The mean error difference on SoundAct was −2.19 mm [−3.76, −0.72] and on CRIA it was −0.53 mm [−0.70, −0.35]. Even Large trailed the [CRIA linear control](results.md#where-do-simpler-motion-predictors-win), at 3.74 mm. DROID position error increased by 0.266 cm [0.145, 0.392]. The change in spoken path decisions was −0.29 points [−1.17, 0.49].

The largest decline was on LIBERO's eight-way transfer test, −20.81 points [−26.63, −14.83]. The same model reduced standardized LIBERO state error on those demonstrations by 0.0095 [0.0040, 0.0149]. Learning to forecast the movement did not imply learning its name. Intervals resample matched examples in the [original analysis](results.md#verify-the-evidence), without correction for multiple comparisons. They are conditional on these eight new tasks and the single seed. The choice of learning rate also varies with size.

## Stability and cost

| Training or inference measure | Micro | Small | Base | Large |
| --- | ---: | ---: | ---: | ---: |
| Updates with gradient clipping, of 26,624 | 26,603 | 26,624 | 26,624 | 26,624 |
| Median norm before clipping | 5.68 | 4.03 | 3.76 | 3.77 |
| Largest sampled relative weight change | 0.0677% | 0.0990% | 0.1199% | 0.1038% |
| A100 peak training allocation, GiB | 0.96 | 1.85 | 3.88 | 9.22 |
| Single CPU thread, all sensors, median ms | 4.00 | 6.14 | 11.08 | 23.56 |
| Same workload, 95th percentile ms | 4.60 | 6.79 | 11.97 | 25.82 |
| Encode once, score 64 plans, median ms | 1.98 | 3.58 | 8.17 | 20.58 |

A100 memory is per process. The weight change measurements cover 418 probes per run. A successful run under near-continuous clipping leaves sensitivity to the optimizer and data mix open. See the [clipping comparison](limits.md) and [training diagnostics](training/README.md). The M3 Max timings use [fixed synthetic inputs](timing.md) with 100 trials, FP32 and one thread. The all-sensor case is a compute test. It does not measure accuracy when every sensor is present at once.

[Training cost](training/scale.csv) · [Small training cost](training/shared.csv) · [Raw timings](latency/apple) · [Midsize comparison](scores/paired/unified_base42_vs_unified_s42.json) · [Smallest comparison](scores/paired/unified_micro42_vs_unified_s42.json)

```bash
python tools/artifacts.py fetch multimodal multimodal-development multimodal-interventions
python tools/artifacts.py fetch multimodal-controls multimodal-size multimodal-shared multimodal-scale
python -m experiments.multimodal.tables scale
python -m experiments.multimodal.stability scale --verify-traces
```
