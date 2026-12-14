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
