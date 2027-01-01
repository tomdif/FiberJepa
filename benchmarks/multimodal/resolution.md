# How similar should two observations be?

A picture of someone holding an umbrella can match both “a person crossing the street” and “it is raining.” A recording of the first sentence gives much more information about the exact words. We want one predictive model to answer both questions. A [previous experiment](aspects.md#results) preserved more of the words by protecting the targets from some photo gradients. Predicting photographs remained difficult.

## A shared change of distance

Keep all 128 features for questions about exact wording. For a question about the scene, project the same features onto **64 learned axes** and normalize. Use the same matrix on both sides, for photos, recordings and written captions. For unit vectors, sorting by dot product is identical to sorting by squared Euclidean distance. Each source is encoded separately, so the contents or identity of a candidate cannot enter the query. No pairs are needed at inference to estimate the matrix.

The transformation adds 8,192 parameters to the 4,436,016-parameter shared predictor. A training pair involving a photo uses the scene distance. Speech and text predict each other's exact keys. When two inputs are present, the target determines the comparison. For example, a recording and photo together predict an exact text key. The [loader](../../fiberjepa/resolution.py) exposes both distances from a single file. The original forecast interface can still read the 128-dimensional model alone.

## What we tried

These are exploratory 3,328-step runs from the same eleven-source parent at seed 0, using a compressed learning-rate schedule. Evaluate on the SpokenCOCO development split only. Rank one means finding a matching existing item in the full gallery. No text is generated.

* [Gradient controls](../../experiments/multimodal/focus_loss.py) use a reciprocal photo prediction objective. Full, Quiet and Fixed multiply the scene gradient entering the language memory by 1, 0.1 and 0. Light also reduces the weight of the photo terms. These controls each have 4,436,016 parameters.
* [Resolution controls](../../experiments/multimodal/resolution_loss.py) learn the shared matrix. Projection uses the same paired observations as the earlier standard fit. Siblings also reads a different training description of the same photograph where available. Protected blocks the scene gradient into nonvisual target keys. Balanced halves the weight of this protected scene objective. These latter three runs therefore see additional written inputs.

In the Projection pilot, matching recordings to text reached 59.65%, compared with 48.92% on the standard short run. Matching recordings to photographs fell from 0.33% to 0.16%. We selected Projection to test the change of geometry at the same input budget. Two of the exploratory runs, Siblings and Balanced, were still underway when this comparison was chosen.

## Full comparison

Start from the same `unified_s` weights for seeds 0, 42 and 3072 as the existing [standard controls](continuation.md). Train Projection for 26,624 steps per seed with the same caption draws, prior-source rehearsal sequence, augmentation, batch sizes and learning-rate schedule. Evaluate the final weights with both the learned metric and the original dot product. Retain every fit. This is a follow-up on a previously seen evaluation set. GPU models may differ. We verify parent, calibration, sampler, model size, training code and gradient traces.

**Primary comparisons** are Projection minus Standard in speech-to-text and speech-to-photo top-one retrieval. Report individually because gains on one can hide losses on the other. Include all six directional queries, two-input performance and both readouts of the same checkpoint. Compare the directed and reciprocal rules as secondary controls. For the two exact wording queries include the control trained without new photographs. Use the three-seed mean, paired bootstrap intervals with 20,000 draws of whole photographs and their recordings, and individual seeds. Keep the gallery fixed. Those intervals do not capture training variability.

A result that improves wording and loses photo retrieval still leaves the interference problem open. A three-source continuation also needs to retain useful predictions on earlier systems before it could replace the broader model.

[Protocol](resolution_plan.json) · [Trainer](../../experiments/multimodal/resolution_fit.py) · [Evaluator](../../experiments/multimodal/resolution_eval.py) · [Audit](../../experiments/multimodal/resolution_lock.py)

## Development results

Each recording query searches over 1,024 candidate photographs or 5,123 recording rows. Each photograph query searches over 5,123 descriptions or recordings. Tied ranks receive the same fractional credit as in the earlier study. Values are top-one percentages. The four gradient controls use predicted queries and encoded keys here. Their crossed scores with reciprocal predictions and the unprojected scores for the other four fits are also available.

| Fit | Speech → text | Text → speech | Speech → photo | Text → photo | Photo → speech | Photo → text |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 58.74 | 57.43 | 0.18 | 0.27 | 0.20 | 0.10 |
| Quiet | 55.44 | 53.86 | 0.25 | 0.25 | 0.20 | 0.20 |
| Fixed | 54.58 | 52.94 | 0.33 | 0.31 | 0.10 | 0.10 |
| Light | 58.31 | 56.61 | 0.16 | 0.08 | 0.10 | 0.00 |
| Projection | 59.65 | 58.33 | 0.16 | 0.33 | 0.20 | 0.49 |
| Siblings | 57.31 | 56.39 | 0.20 | 0.49 | 0.20 | 1.07 |
| Protected | 57.72 | 56.39 | 0.20 | 0.20 | 0.20 | 0.29 |
| Balanced | 58.50 | 57.68 | 0.08 | 0.14 | 0.29 | 0.39 |

Reducing input gradients did not improve both exact matches over Full. Projection improved exact matches over the [standard short fit](aspects.md#short-development-runs) but lost photo retrieval in both forward directions. The extra description in Siblings coincided with a gain from five to eleven correct text matches for the 1,024 photograph queries. This exploratory result has one training seed. Comparing any of these percentages to the full 5,000-image evaluation would mix different gallery sizes and training budgets.

[All eight weights](../artifacts/multimodal-resolution-screen.json) · [Per-query summaries](scores/resolution/screen.csv) · [Receipts](scores/resolution/screen.json) · [Analysis](../../experiments/multimodal/resolution_report.py)

In the unified environment, verify the pilot from the released training traces, parameters and rank counts without the original recordings.

```bash
python tools/artifacts.py fetch multimodal multimodal-shared multimodal-resolution-screen
python -m experiments.multimodal.resolution_report --pilot
```

## Held-out results

Averaged across seeds 0, 42 and 3072 on the 5,000 SpokenCOCO evaluation photographs and 25,035 spoken descriptions, learning the shared 64-axis coarse projection recovered **+13.63 percentage points** [13.27, 13.99] over Standard on **speech → text** (**84.72%** vs 71.09%) and **+12.24 points** [11.90, 12.58] on **text → speech** (**83.08%** vs 70.84%), while keeping **photo → text** at 1.32% (+0.01 [−0.24, 0.27], vs 0.71% for Directed). On the second primary comparison, **speech → photo** fell by **−0.18 percentage points** [−0.27, −0.08] (**0.70%** vs 0.88%), and **text → photo** fell by **−0.15 points** [−0.28, −0.01] (**1.35%** vs 1.50%).

| Training and readout (3-seed val mean, %) | Speech → text | Text → speech | Speech → photo | Text → photo | Photo → text | Photo → speech |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard (`shared12`) | 71.09 | 70.84 | 0.88 | 1.50 | 1.31 | 0.95 |
| Directed (`aspect_directed`) | 87.39 | 85.63 | 0.77 | 1.50 | 0.71 | 0.47 |
| Reciprocal (`aspect_reciprocal`) | 80.58 | 79.04 | 0.91 | 1.57 | 1.57 | 0.92 |
| **Projection, learned (`scene_projection`)** | **84.72** | **83.08** | **0.70** | **1.35** | **1.32** | **0.87** |
| Projection, identity readout (same weights) | 84.72 | 83.08 | 0.46 | 0.71 | 0.47 | 0.37 |
| No new photos (`omit_rgb`) | 92.36 | 91.32 | — | — | — | — |

- **The learned subspace carries the visual alignment.** Scoring the exact same `scene_projection` weights with the unprojected 128-d identity readout cut text → photo from 1.35% to 0.71% (+0.64 [0.52, 0.77]) and photo → text from 1.32% to 0.47% (+0.85 [0.63, 1.07]).
- **Interference remains partially unresolved.** Projection still trailed `omit_rgb` by −7.63 points [−7.93, −7.35] on speech → text and −8.24 [−8.54, −7.95] on text → speech, and trailed Standard on both forward photo directions. Inspecting `scene_projection_s0`'s `64×128` matrix `coarse.weight` shows pronounced spectral anisotropy (`s[0] = 1.843` vs `s[15] = 0.410`, effective rank 32.04/64).

[Frozen registry](frozen/resolution.json) · [Development](scores/resolution/dev.csv) · [Evaluation](scores/resolution/val.csv) · [Paired intervals](scores/resolution/paired.json) · [Paired table](scores/resolution/paired.csv)
