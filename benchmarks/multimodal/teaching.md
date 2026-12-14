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
