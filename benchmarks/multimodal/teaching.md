# Can training with one sense help another?

**The strongest test here removes the extra input at evaluation.** A photograph might help select a voice when both are present. It is a different question whether having learned from speech lets the same network recognize more objects using only a picture.

This is a follow-up to the [twelve-source study](continuation.md). That study includes the full fits, a text bridge, a sum update and captions without rehearsal. None of those removes all new examples of one sensor. We specified the following comparison after seeing the first development results, before fitting the nine new controls. The earlier eleven-source parents have already seen all three input types.

## Hold the exposure fixed

Start each row from the corresponding `unified_s` parent for seeds 0, 42 and 3072. Use the same 4,436,016 parameters, image crops, utterance masks, indices, learning rates, optimizer, projected gradient update, original rehearsal examples and 26,624 steps of the [full fit](continuation.md). Only the paired caption loss changes. Keep the last weights, including runs with unexpected results.

| Checkpoint prefix | New caption inputs seen by the model | Extra input in the full fit |
| --- | --- | --- |
| `shared12_s` | Image, voice and writing | Reference |
| `omit_audio_s` | Image and writing | Voice |
| `omit_text_s` | Image and voice | Writing |
| `omit_rgb_s` | Voice and writing | Image |

Each step starts with the identical 256 sampled triples. After augmentation discard the indicated input before any model call on the new captions. Matching image and normalized text IDs are still used to avoid ambiguous negatives. On the remaining pair use the average of the two directed prediction losses plus 0.25 times the direct alignment loss. No two-input prediction is left when the gallery has only two sensor types.

This compares the **full learning recipe** with a well-trained pair. Each retained channel sees the same 6,815,744 sampled caption items with repetition and the same older batches. The full model has extra observations, more opportunities to predict missing inputs, more computation and less weight on each individual pair. We cannot attribute any change to one loss term or claim an advantage at equal FLOPs. Earlier rehearsal can still include the omitted type. No new COCO object annotation is used in JEPA training.

## Three primary comparisons

Measure full minus its paired control for each seed. The primary contrast averages these three differences, without combining model predictions. Use the provider's 5,000 evaluation photographs and all 25,035 accompanying caption recordings. Comparisons are separate and two-sided. Show how often the direction repeats. The intervals condition on the training runs, probes and gallery. They do not quantify uncertainty over new training seeds.

1. **Does hearing speech help vision?** Compare with `omit_audio` on 80-class mean average precision for objects in the **image alone**. The frozen representation is the mean of the final memory slots before the key projection. A fixed linear probe gives an independent reading of its content. Neither speech nor writing participates in this forecast.
2. **Does writing help speech?** Compare with `omit_text` on prediction of the corresponding photograph from a voice. Use rank one across all 5,000 images. No transcript enters the query or gallery.
3. **Do pictures help speech and writing?** Compare with `omit_rgb` on the reverse transcription problem, predicting voice from a written caption. Use exact normalized sentence rank one across all 25,035 recordings. No photo enters the query or gallery.

Resample photos with replacement in pairs across all models and seeds, keeping all recordings for each draw. Use 2,000 draws for mean average precision and 20,000 for rank one. Report 95% percentile intervals. Report the individual directions even when they conflict. We make no pooled significance claim across the three questions.

For a second view, inspect the reverse retrieval direction for each retained pair, both image/text directions, transfer to [Flickr](flickr.md), other single-input probes and internal geometry. Use frozen weights and previously specified protocols. The added linear object probes are measurements of the encoders. They must not enter the predictor, select checkpoints or participate in any retrieval score.

## Independent object probe

Use the `instances_train2014` and `instances_val2014` annotations from the [COCO download](https://cocodataset.org/#download) already checked by the [SpokenCOCO converter](spoken.md). Join by integer photo ID before applying the spoken partitions. Count a class as present if any annotation is present, including a crowd annotation. Keep images with no annotations. Categories are in ascending ID order. No caption string is searched for an object name.

Sample 16,384 distinct training photos once without replacement with NumPy `default_rng(313018)`. For speech and writing draw a single uniform recording for each selected training photo using the same generator. At evaluation use one center crop per image or one query per written or spoken description with the photo's labels. An unmentioned object can still be present. This weak labeling particularly affects the language probes.

Read the final memory mean and the projected unit key separately. Center each feature column using training examples, divide by its population standard deviation floored at 0.000001 and center each binary target. Solve independent ridge regressions with diagonal penalty `0.01 × 16,384`, then restore mean target prevalence. Do not tune a threshold or regularization on evaluation data. Use unrounded scores for ranking and group exactly tied scores at the same threshold. Compute class average precision as the sum of precision times recall increments, then average the 80 classes equally. A resampled class with no positives contributes zero. The scores are ranking scores, not calibrated probabilities.

## Reproduce a control

The original model, sampler and optimizer files in [revision 881fd1d](https://github.com/tomdif/FiberJepa/tree/881fd1d38f780a2f4f65683eeae46969e1227134) match the exact 24 training digests recorded for `shared12_s0`. Put the [new trainer](../../experiments/multimodal/withhold.py) in that checkout. Keep prepared inputs and the frozen parent available there. Use the [earlier data](data.md) and [caption](spoken.md) preparation instructions. Run the reports from the current revision.

```bash
python -m experiments.multimodal.withhold models/multimodal/unified_s0.pt \
  --name omit_audio_s0 --seed 0 --withheld audio \
  --sha256 6af3e37e2c3aebc1c820ad62e8059b364dfa0ecdcd6911a87bef3e77e8ca4187 \
  --require-code 72a8e5659b4c82d4cf8debf541f6cbdb96dfcda03bf0c23acfebb9014af74e43
```

Use `rgb` and `text` for the other omissions. Use each seed's own [parent hash](frozen/shared.json). On the current checkout `python -m pytest -q tests/test_multimodal_continual.py` checks exact CPU update parity with the original trainer when all sensors are kept. It checks each omitted stem receives no gradient from the paired loss. The regular rehearsal update is intentionally separate.

## Development check

The image-only probe improved by **20.70 percentage points** on 1,024 development photographs. A paired interval over those photographs was +18.81 to +23.30 points. This compares two stages of training, so it cannot isolate what speech contributed. The three comparisons above use separately fitted controls.

| Input available to the probe | 11 sources, memory | 12 sources, memory | 11 sources, key | 12 sources, key |
| --- | ---: | ---: | ---: | ---: |
| Photograph | 10.73 | **31.42** | 9.28 | 30.47 |
| Written description | 13.31 | **50.23** | 8.62 | 43.49 |
| Spoken description | 6.95 | **36.97** | 6.28 | 33.22 |

Values are 80-category mean average precision in percent. Writing and speech use the same 5,123 descriptions. All classes occur at least once in both panels. These are linear readouts after fitting on independent training examples. They measure the information available about which objects were present. They do not locate those objects, measure unsupervised detection or show that the model can obey an instruction.

### Why look inside the encoder?

If two different scenes always become the same vector, a predictor cannot make different decisions for them. A distinct failure is for most variation to be concentrated in very few directions. We check **both the memory before projection and the final key**, separately for each kind of input. Mixing sensors into a single statistic could hide a model that only distinguishes voices from pictures. This diagnostic draws on the question raised by [Sun et al. in SADL](https://arxiv.org/abs/2611.21596). Fiber uses its own objective. The measurements below do not reproduce that loss.

| Input | Memory variation, 11 → 12 | Memory effective rank, 11 → 12 | Key variation, 11 → 12 | Key effective rank, 11 → 12 |
| --- | ---: | ---: | ---: | ---: |
| Photograph | 64.3% → 49.9% | 37.8 → 22.8 | 85.7% → 54.5% | 15.4 → 10.1 |
| Writing | 47.0% → 58.9% | 27.6 → 33.2 | 56.0% → 93.3% | 12.5 → 21.5 |
| Voice | 40.9% → 61.3% | 26.6 → 41.5 | 47.5% → 93.7% | 13.4 → 21.6 |

No vector was identically zero. The image key used fewer effective dimensions even as recognition improved. Eight directions accounted for 90% of its centered variation. That warrants monitoring as the model grows. A low rank alone cannot tell us which distinctions matter. No conclusion about unseen sensors or every training step follows from these final checkpoints.

For a matrix of features with one row per observation, variation is the fraction of squared energy left after subtracting the mean row. Effective rank is the exponential entropy of normalized centered covariance eigenvalues. Both measures are zero for constant rows by convention. The memory has width 192 and the key has width 128 in these fits. The [streaming implementation](../../fiberjepa/geometry.py) merges centered scatter matrices without retaining features. It also reports pairwise cosine excluding self pairs, leading variance, participation ratio and the dimensions needed for 90% of variance.

```python
import torch
from fiberjepa.geometry import Moments

meter = Moments()
with torch.inference_mode():
    for observations in batches:
        memory = model.observe(observations)
        meter.update(memory.slots.mean(1))
print(meter.report())
```

Use a fresh meter for each sensor or view and comparable sets of observations. Each call takes a nonempty floating matrix. The example assumes an evaluation-mode `FiberJEPA` and an iterable of single-sensor batches.

[Per-class scores](scores/objects/preview.json) · [All measurements](scores/objects/preview.csv) · [Rank ledgers](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-objects-preview.zip) · [Checksums](../artifacts/multimodal-objects-preview.json) · [Probe](../../experiments/multimodal/object_probe.py) · [Reconstruction](../../experiments/multimodal/object_report.py)

```bash
python tools/artifacts.py fetch multimodal-objects-preview
python -m experiments.multimodal.object_report preview
python -m pytest -q tests/test_object_probe.py tests/test_geometry.py
```

The archive includes numeric hit flags and tie boundaries in rank order. The photo-memory panel also records the rank of every photo within every class so the paired resampling can be repeated. The report reconstructs object AP and uncertainty without a GPU or source recordings. It checks the stored geometry for consistency. To recompute the representations, start with an empty result folder, prepare [the source data](spoken.md), fetch `multimodal` and `multimodal-twelve` and run the following command.

```bash
python -m experiments.multimodal.object_probe \
  models/multimodal/unified_s0.pt models/multimodal/shared12_s0.pt --part dev
```

The object membership flags are transformations of [MS COCO](https://cocodataset.org/) instance annotations. Credit goes to the COCO Consortium and [Lin et al.](https://arxiv.org/abs/1405.0312), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [data credits](../../THIRD_PARTY.md).

## Held-out object probe

What did learning captions do for recognizing objects? In a frozen image-only linear probe, the original `unified_s0` scored 9.49% mean average precision. The full `shared12_s0` scored 28.59%, a gain of 19.09 points (paired 95% interval +18.40 to +20.10). This compares **the entire continuation** with its starting point. The extra photo and caption data, rehearsal and additional optimizer steps changed together. The probe alone uses COCO object labels.

### What happened when one input was removed during training?

The more specific comparison changes which members of the new caption triples are used while keeping the other training exposures fixed. None of the three primary comparisons demonstrated a gain from including the extra input. Two showed clear losses.

| Extra training input | Measurement at test time | Two-view training | Full training | Full minus pair, points (95% interval) |
| --- | --- | ---: | ---: | ---: |
| Voice | Object mAP from photo | 31.47% | 29.39% | −2.09 (−2.43 to −1.70) |
| Writing | Photo rank one from voice | 0.85% | 0.88% | +0.03 (−0.08 to +0.13) |
| Photo | Recording rank one from writing | 91.32% | 70.84% | −20.48 (−20.88 to −20.07) |

The first row fell in all three seeds. The image-only probe scores were 28.59, 29.32 and 30.25 with all inputs, against 31.38, 31.32 and 31.72 with the same training photographs and writing but without new speech. On Flickr8k the writing-to-recording difference also remained large, −19.68 points (−20.57 to −18.79). Including writing when learning from voice and images produced an inconclusive +0.21 points on Flickr8k (−0.04 to +0.46).

This helps separate two questions. **When the photograph is available at inference**, it can help choose which sentence was spoken. **During training**, including photographs in this recipe impaired the model's ability to match speech to writing when the photograph was absent. One possible explanation is that a picture and a sentence need to agree about their meaning, while speech and writing can agree on every word. The experiment does not isolate that cause. Extra objectives also dilute the weight of the existing ones.

[Registered checkpoints](frozen/teaching.json) · [Primary estimates](scores/teaching/primary.json) · [COCO directions and seeds](scores/teaching/val.csv) · [Flickr directions and seeds](scores/teaching/flickr.csv) · [Probe scores](scores/objects/teaching.csv) · [Comparison to starting model](scores/objects/continual.json) · [Weights, training traces and ledgers](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-teaching.zip) · [Checksums](../artifacts/multimodal-teaching.json)

```bash
python tools/artifacts.py fetch multimodal multimodal-shared multimodal-controls multimodal-twelve multimodal-continual
python tools/artifacts.py fetch multimodal-spoken multimodal-flickr multimodal-objects multimodal-teaching
python -m experiments.multimodal.teaching_lock
python -m experiments.multimodal.object_report continual
python -m experiments.multimodal.teaching_report
```
