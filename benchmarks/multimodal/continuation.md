# Can one model learn a new collection without losing its older skills?

This follow-up was planned during the [eleven-source work](protocol.md), before fitting a model on [SpokenCOCO](spoken.md). The question concerns both learning and retention. Training only on the latest examples is an important control. A second control separates the effect of revisiting earlier data from the choice of gradient update. This use of rehearsal requires retaining the original training data.

[Download the primary twelve-source weights and training log](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-twelve.zip) · [SHA-256 and contents](../artifacts/multimodal-twelve.json) · [Use as the parent in a recovery test](recovery.md)

Fetch with `python tools/artifacts.py fetch multimodal-twelve`. The final model file is `models/multimodal/shared12_s0.pt`. Its SHA-256 is `bbc8b5d0767c3c0a2332c1e308867d9d2943f4d4969cb29eb511178357ff46be`. This is also the seed-zero starting point for the [joint experiment](integration.md).

## Fixed runs

Start each run with the final weights of the matching `unified_s` parent. Start a fresh optimizer. Select **`shared12_s0` at the last update** as the primary twelve-source model. Evaluate that one checkpoint on all tasks. No teachers, networks chosen at inference, extra trainable layers, task IDs, per-task readouts, best-step selection or post-training correction are used. Training selects input pairs according to the available recordings, and the user specifies the target sensor and delay.

| Fit | Seed | New data | Earlier training windows | Update |
| --- | ---: | --- | --- | --- |
| `shared12_s0` | 0 | All six directions and two-input contexts | Yes | Projected |
| `shared12_s42` | 42 | Same | Yes | Projected |
| `shared12_s3072` | 3072 | Same | Yes | Projected |
| `shared12_sum` | 0 | Same | Yes | Sum |
| `shared12_new` | 0 | Same | No | Captions only |
| `shared12_bridge` | 0 | Photo and speech each paired with text | Yes | Projected |

Each run gets 26,624 caption updates with 256 distinct photographs and distinct normalized sentences per batch. This gives 6,815,744 sampled triples with reuse. Draw recordings uniformly and reject duplicate images and texts within a batch. Use a random 64 × 64 crop with small contrast and brightness changes. Mask one short frequency band and one time span in the log-mel features. No precomputed image, speech or language model supplies a target.

On every rehearsal update, use another 128 samples from one of the original sources. Use 1,024 complete shuffled cycles including the existing interventions, with a new sampling seed. No previous test example is part of that process. The new-only control sees equal exposure to the new material but less total computation. The three seed-zero controls share the primary caption draws and initial weights. All models have 4,436,016 parameters. Use BF16, FP32 optimizer state, AdamW and peak learning rate 0.00025. Use one optimizer step per pair of batches. Report actual finite completion, losses, gradient conflicts, sampled relative updates, held-out results and the differences across seeds.

## What the new loss measures

Encode a picture, a written description and a complete spoken description independently. Each observation predicts the two other embeddings with the same target queries used elsewhere. Add a direct contrastive loss between each pair of observed embeddings. Rotate the sensor to omit on successive updates. Read the other two together and predict the missing one. The missing sensor never appears in its context.

The [loss](../../experiments/multimodal/spoken_objective.py) averages six directed prediction terms, adds one quarter of the mean direct alignment loss and one quarter of the mixed-context loss. The bridge control omits all mixed contexts and all picture/speech pair terms on this source. Its photo and audio examples remain related through their shared text. It also has prior exposure to synchronized video and robot sound. Use both direct retrieval and predictor-based retrieval as checks on this condition.

## Keeping prior skills

The [trainer](../../experiments/multimodal/continual.py) computes gradients for the earlier and newer examples separately. First clip each whole gradient vector to norm 1. When their inner product is negative, remove the component of the new gradient pointing against the old one. Add the two and clip the sum to norm 1. The sum control skips the projection. The captions-only control omits the old gradient. These choices draw on [A-GEM](https://arxiv.org/abs/1812.00420) and [gradient surgery](https://arxiv.org/abs/2001.06782). The projection operates before the adaptive optimizer. It makes no guarantee about future loss or unobserved tasks.

```bash
python -m experiments.multimodal.continual models/multimodal/unified_s0.pt \
  --name shared12_s0 --seed 0 --mode projected
python -m pytest -q tests/test_multimodal_continual.py
```

Use the seed and parent in the table for repeats. The other mode arguments are `sum`, `captions` and `bridge`. Use `--resume` after an interruption. An offline test compares every final tensor across an interrupted and an uninterrupted fit.

## Paired checks

Score the [full caption galleries](spoken.md) and the [previous test and transfer partitions](protocol.md) without changing the eleven-source primary. Keep the earlier and new results in separate columns. Report losses as well as gains. Use the first-stage checkpoint as the reference for retention. Compare with matched caption-only and sum updates. Compare bridge and full models on directed vision-to-speech and speech-to-vision retrieval. For mixed queries replace one observed sensor with a different recording from a different photograph, keeping the original answer. Analyze which input dominates. These are diagnostic mismatches.

Photo recall accepts any one of the associated gallery rows when a photograph is the query. For text and audio as queries, use all 25,035 descriptions and also report the subset absent from training. A query containing both a photo and a description is scored against the exact normalized sentence. When scores tie at the cutoff, use the expected hit rate under a uniform ordering of the tie. No external fine-tuning or adaptation is permitted. The primary score for a modality direction is top-one recall. Preserve top-five and top-ten results. No aggregate across unrelated physical and semantic targets is planned.

## Auditing the gallery

The [grouping check](../../experiments/multimodal/spoken_keys.py) uses the independent source packs. It hashes the mapping from recordings to photographs and to distinct texts, and the overlap flags for text seen in training. The [published hashes](spoken_keys.json) cover both evaluation sets. No model scores enter these checks.

The [analysis](../../experiments/multimodal/spoken_report.py) verifies each rank against the possible number of correct and incorrect candidates. For a random permutation it computes expected recall using the number of correct answers to that query. It preserves all captions for every sampled photograph when forming intervals. The same speaker can appear with many photos. The intervals do not measure variation over new speakers, training datasets or reruns.

For paired changes in the number of inputs, keep the definition of a correct answer fixed. For example, compare a picture plus speech with speech alone when the target is the exact sentence. An image alone has a different set of acceptable answers. Record new sentences and previously seen sentences separately in addition to the full gallery. These subsets concern the queries and always use the full set of candidates.

```bash
# After conversion, verify membership independently of any trained model
python -m experiments.multimodal.spoken_keys
python -m pytest -q tests/test_multimodal_spoken_eval.py tests/test_multimodal_spoken_report.py
```

## Results

**Keeping the old tasks in training made the biggest difference to retention.** With only caption updates, choosing the correct room path dropped from 1,006 of 1,024 decisions to 100. With rehearsal and projection it remained 1,006. Adding the gradients directly gave 1,007. These are separate final checkpoints, each evaluated on every task. The seed-zero comparison below uses an identical parent and the same draws from the new collection.

| Held-out measure | Parent | Caption updates only | Rehearsal, sum | Rehearsal, projection |
| --- | ---: | ---: | ---: | ---: |
| Spoken path choice | 98.24% | 9.77% | 98.34% | 98.24% |
| All four choices at a start | 96.09% | 0.00% | 95.70% | 95.31% |
| Isolated spoken word | 93.54% | 28.84% | 95.06% | 95.03% |
| LIBERO, 32 familiar descriptions | 95.47% | 3.28% | 95.16% | 95.00% |
| LIBERO, eight new descriptions | 40.22% | 7.07% | 23.68% | 21.12% |
| LIBERO, new tasks among all 40 | 1.86% | 2.41% | 2.64% | 2.72% |
| Cart order | 74.40% | 62.76% | 74.84% | 74.79% |
| Cart position RMSE, mm ↓ | 10.72 | 23.81 | 10.28 | 10.27 |
| DROID translation, cm ↓ | 6.55 | 11.41 | 6.42 | 6.43 |
| SoundAct translation, cm ↓ | 3.70 | 15.13 | 3.57 | 3.51 |
| CRIA translation with setpoints, cm ↓ | 0.688 | 1.619 | 0.631 | 0.633 |
| CRIA, passive, cm ↓ | 0.916 | 3.048 | 0.813 | 0.807 |
| Phone activity | 17.25% | 5.78% | 18.35% | 17.25% |

The room score is a controlled choice with one of four familiar spoken words, an image and position, and eight candidate paths. All four at a start means both door positions and both directions. The LIBERO tests measure instruction retrieval from recorded observations. Each physical translation estimate uses four windows per episode at horizon eight. [Definitions and original baselines](results.md)

The projection model improved DROID by 0.123 cm (paired 95% interval 0.065 to 0.185 cm), cart RMSE by 0.444 mm (0.346 to 0.541) and isolated word recognition by 1.49 points (0.91 to 2.11). It still trailed the separate position regression on DROID and CRIA. Its eight-way LIBERO transfer **fell 19.10 points** (14.91 to 23.37 points lost). Seeing all 40 labels exposed poor transfer in both the parent and the new model. The 0.85 point change in that test has an interval from −0.31 to +2.02. A correct familiar instruction does not imply recognition of a new one.

Projection made little difference to most of these comparisons. Relative to projection, summing improved the point estimate for DROID by 0.008 cm (interval −0.010 to +0.025) and familiar instruction retrieval by 0.16 points (−0.63 to +0.94). The [new-only fit](scores/spoken/val.csv) itself learned more of the new task. For example, top-one speech-to-photo recall was 1.88% with only caption updates and 0.80% with the projected update. These retention results establish a tradeoff. The rehearsal conditions also perform more computation. A comparison to the parent includes both new data and additional practice on old data.

### Repeated fits

| Mean across seeds 0, 42 and 3072 | Parent | With rehearsal and projection |
| --- | ---: | ---: |
| Spoken path choice | 98.34% | 98.40% |
| All four choices at a start | 95.83% | 95.83% |
| Spoken word | 93.35% | 94.88% |
| LIBERO, familiar | 95.89% | 95.89% |
| LIBERO, eight new descriptions | 37.24% | 28.39% |
| LIBERO, new tasks among all 40 | 3.47% | 2.33% |
| DROID translation, cm ↓ | 6.54 | 6.44 |
| SoundAct translation, cm ↓ | 3.70 | 3.34 |
| CRIA translation with setpoints, cm ↓ | 0.697 | 0.651 |

The control variants have only one seed. The three projected repeats share their evaluation panels. This table averages metrics with equal weight across fits. It never combines predictions.

### Optimization record

Every fit completed all 26,624 updates. Below are averages of the new-data loss over the first and final 512 batches. For the bridge, the loss omits several terms. Because the new-only run has no rehearsal gradient, its gradient angle is undefined. Other rows count negative inner products before projection. The last two columns are percentages of the parameter norm, sampled at 418 updates per run.

| Fit | Early loss | Final loss | Conflicting steps | Median update | Max sampled |
| --- | ---: | ---: | ---: | ---: | ---: |
| Projected, seed 0 | 8.688 | 3.649 | 10,660 | 0.03243% | 0.06248% |
| Projected, seed 42 | 8.751 | 3.621 | 10,830 | 0.03313% | 0.06061% |
| Projected, seed 3072 | 8.832 | 3.561 | 10,328 | 0.03296% | 0.06071% |
| Sum | 8.675 | 3.646 | 10,772 | 0.03268% | 0.06294% |
| New only | 8.468 | 2.883 | — | 0.03118% | 0.05747% |
| Bridge | 7.107 | 2.379 | 10,590 | 0.03248% | 0.06288% |

The training record shows completion for these seeds, widths and budgets. The frequency of gradient conflict alone is a poor guide to whether projection will beat summing.

### Evidence and replay

[All tasks](scores/continual.csv) · [Three seeds](scores/continual_seeds.json) · [Paired with parent](scores/paired/shared12_s0_vs_unified_s0.json) · [Sum comparison](scores/paired/shared12_sum_vs_shared12_s0.json) · [New data only](scores/paired/shared12_new_vs_shared12_s0.json) · [Other checkpoints and training traces](../artifacts/multimodal-continual.json) · [External phone](../artifacts/multimodal-continual-external.json)

Run the [parent reconstruction](results.md#verify-the-evidence) first, then

```bash
python tools/artifacts.py fetch multimodal-twelve multimodal-continual multimodal-continual-external
python -m experiments.multimodal.tables continual
```

See [spoken captions](spoken.md#results), [Flickr8k](flickr.md#results), the [two-description test](association.md#results) and the [fixed-encoder object probe](teaching.md#held-out-object-probe) for different ways of measuring what the model learned.
