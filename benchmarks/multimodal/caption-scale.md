# Does extra capacity help when a new modality pairing arrives?

The first [size study](scale.md) compares models after learning from eleven sources. Now continue each size on photographs and natural spoken and written descriptions. The paired inputs use the same records across sizes. The question is whether extra capacity improves semantic predictions while preserving earlier skills. The experiment follows earlier development results from smaller models. It does not select a size for each task.

**Primary measure** is predicted speech-to-image recall at one on the full SpokenCOCO validation gallery, Large minus Small. Match each of 25,035 recordings to one of 5,000 photographs. Keep all recordings of a photograph together in the paired bootstrap. Report the complete 21-direction caption panel, the previous skills and the corresponding change from each size's own first-stage checkpoint. Also test all three new fits on [Flickr8k](flickr.md) without retraining. Secondary comparisons are descriptive. The original twelve-source comparison and its primary fit, `shared12_s0`, remain unchanged.

| Continuation | Initial model | Parameters | Embedding width | Prespecified seed |
| --- | --- | ---: | ---: | ---: |
| `voice_micro42` | `unified_micro42` | 1,035,048 | 96 | 42 |
| `shared12_s42` | `unified_s42` | 4,436,016 | 128 | 42 |
| `voice_base42` | `unified_base42` | 17,086,608 | 192 | 42 |
| `voice_large42` | `unified_large42` | 56,327,584 | 256 | 42 |

Reuse the exact Small repeat already in [the continuation plan](continuation.md). Follow the same steps for all three other fits. Use the original [projected update](../../experiments/multimodal/continual.py), 26,624 updates, 128 rehearsal examples and 256 photographs per step, BF16, FP32 parameters, gradient cap 1 and a common peak rate 0.00025 in this stage. Reset the optimizer at this transition. No new inference heads are introduced. Keep the last weights for every model. Check the full schedule, nonfinite values, conflicting gradients, sampled changes in parameters and earlier-task retention.

Use the declared input partitions, eligible episodes, speech labels, augmentation and candidate galleries of the two prior protocols. Timing and GPU model can differ by fit. The first stage had size-dependent learning rates. One training seed and a common data budget test these four specific recipes and do not establish a scaling law.

```bash
for size in micro base large
do
  python -m experiments.multimodal.continual "models/multimodal/unified_${size}42.pt" \
    --name "voice_${size}42" --seed 42 --mode projected
done
```

## Results

**Large identified the right photograph from speech on 569 of 25,035 queries (2.27%).** Small did so on 204 (0.81%). The gain was **1.46 percentage points** [1.21, 1.71]. Resampling kept all the recordings of a photograph together. Both models beat the 0.02% uniform baseline. Even at rank ten, Large recovered only 14.62% of the photos.

| Rank-one retrieval, % | Micro | Small | Base | Large |
| --- | ---: | ---: | ---: | ---: |
| Speech → photo | 0.26 | 0.81 | 1.53 | 2.27 |
| Writing → photo | 0.53 | 1.49 | 2.38 | 3.59 |
| Photo → writing | 0.45 | 1.14 | 2.50 | 3.54 |
| Photo → recording | 0.28 | 0.98 | 2.02 | 2.68 |
| Speech → writing | 60.86 | 69.91 | 72.67 | 74.74 |
| Writing → recording | 59.82 | 69.75 | 73.54 | 76.75 |
| Flickr8k speech → photo | 0.58 | 1.02 | 1.70 | 2.24 |
| Flickr8k speech → writing | 69.20 | 74.14 | 70.52 | 66.92 |

The first six rows are [SpokenCOCO validation](scores/caption_scale/val.csv). For 23,498 recordings with words in a combination absent from the training captions, the primary gain was 1.45 points [1.21, 1.71]. On [Flickr8k](scores/caption_scale/flickr.csv) using the same weights, the speech-to-photo gain was 1.22 points [0.64, 1.84] across 1,000 photos and [0.76, 1.72] when resampling speakers. This gallery has 5,000 recordings and a 0.1% uniform photo baseline. Small retrieved the exact wording better than Large there. Gallery sizes, overlap and unit of analysis matter.

### What else did the network learn?

On the [80-category probe](teaching.md#held-out-object-probe) the same ridge procedure read more object information out of larger networks. Image memory reached 20.50%, 29.32%, 34.46% and 39.00% mean average precision. Large gained 9.68 points [8.95, 10.35] over Small. Memory from speech alone reached 21.91%, 38.48%, 47.13% and 54.02%. The probe fits a supervised readout on 16,384 training examples. Its number of coefficients grows with memory width. Each reading asks whether a category is present, which can be much easier than retrieving the exact photograph.

[Retrieval intervals](scores/caption_scale/val.json) · [Flickr8k intervals](scores/caption_scale/flickr.json) · [Development](scores/caption_scale/dev.csv) · [Object probe](scores/objects/size.csv) · [Category scores and paired estimates](scores/objects/size.json)

### Earlier skills before and after continued training

Read each cell from the [eleven-source parent](scale.md) to its own final model. Lower is better for errors. The new stage includes 3,407,872 additional samples from the original training sources, counted with reuse. This study cannot attribute retention or improvements to captions alone.

| Test | Micro | Small | Base | Large |
| --- | ---: | ---: | ---: | ---: |
| Speech commands, % | 89.90 → 91.67 | 93.28 → 94.87 | 93.99 → 95.66 | 94.37 → 96.24 |
| SoundAct, mm per recording | 43.32 → 40.49 | 36.00 → 33.72 | 35.47 → 32.17 | 33.80 → 29.00 |
| CRIA, mm | 8.08 → 7.34 | 6.91 → 6.51 | 6.65 → 6.45 | 6.38 → 5.91 |
| Cart order, % | 73.52 → 74.33 | 73.67 → 74.57 | 74.89 → 75.21 | 74.50 → 76.28 |
| DROID, cm | 6.53 → 6.51 | 6.54 → 6.49 | 6.63 → 6.48 | 6.81 → 6.60 |
| LIBERO familiar, 32 choices, % | 94.69 → 95.47 | 96.56 → 96.09 | 95.00 → 95.00 | 95.31 → 95.31 |
| LIBERO new, 8 choices, % | 20.96 → 34.70 | 44.64 → 34.32 | 46.66 → 36.57 | 23.84 → 22.28 |

[Large compared with its own parent](scores/paired/voice_large42_vs_unified_large42.json) improved on SoundAct by 4.80 mm [3.56, 6.07] across 32 recordings and on cart order by 1.78 points [0.76, 2.78]. Its change on eight unfamiliar LIBERO tasks was inconclusive. [Base](scores/paired/voice_base42_vs_unified_base42.json) lost 10.09 points [4.43, 15.68] on that test. [Large finished 12.03 points behind Small](scores/paired/voice_large42_vs_shared12_s42.json) [7.69, 16.54]. These are description rankings on demonstrations. The robot did not attempt the tasks.

[Full scores](scores/caption_scale.csv) · [Small](scores/continual.csv) · [Larger and smaller parents](scores/scale.csv) · [Small parent](scores/shared.csv) · [Paired comparisons](scores/paired)

### Training and reproducibility

All 106,496 steps finished with finite logged values. Mean caption loss over the first and last 512 updates went from 8.95 to 4.61, 8.75 to 3.62, 8.56 to 2.88 and 8.26 to 1.99. Gradients pointed against each other on 11,184, 10,830, 10,390 and 10,351 steps. The combined gradient exceeded the cap before final clipping on every step. The largest sampled relative changes in the weights were 0.041%, 0.061%, 0.092% and 0.124%. Large continued on an RTX PRO 6000, the other three on an A100. Intervals condition on these fits and the chosen gallery or tasks. We used 20,000 paired draws for retrieval and earlier skills and 2,000 for object recognition. No adjustment was made for secondary comparisons.

[Three new checkpoints and ledgers](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-caption-scale.zip) · [SHA-256 and file list](../artifacts/multimodal-caption-scale.json) · [Registered checkpoints](frozen/caption_scale.json) · [Small](frozen/continual.json)

```bash
python tools/artifacts.py fetch multimodal multimodal-shared multimodal-scale \
  multimodal-controls multimodal-twelve multimodal-continual multimodal-spoken \
  multimodal-flickr multimodal-objects multimodal-caption-scale \
  multimodal-development multimodal-interventions
python -m experiments.multimodal.tables caption_scale
python -m experiments.multimodal.gallery_report
python -m experiments.multimodal.object_report size
```
