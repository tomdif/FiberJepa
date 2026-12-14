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
