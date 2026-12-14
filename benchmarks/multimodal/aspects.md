# Which parts of a scene do two sensors share?

A picture can distinguish a bus from a car. It rarely determines which of five captions someone actually said. If we force every view into perfect agreement, we might discard exactly the distinctions we need. The [matched omission study](teaching.md) found this problem on SpokenCOCO. Training with photographs made a recording harder to find from the exact sentence. We now vary the loss and how the model searches the gallery.

All four variants have the same 4,436,016 parameters. Each sensor uses the same memory, prediction network and output coordinates. A prediction sees a sensor name and an observation from another sensor. It has no access to the content or identity of the candidate answer. Both sides of a comparison can be computed independently and cached.

## Short development runs

Start from `unified_s0` and use 3,328 steps, with the schedule compressed to that length. Use the original full-gallery development evaluation. These runs inform the choice of experiments below. The last two columns use the predicted key from each side in a dot product. All numbers are percent top-one retrieval.

| Caption training rule | Speech → text | Text → speech | Text → photo | Speech → photo | Speech → text, reciprocal | Text → speech, reciprocal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 48.92 | 47.84 | 0.62 | 0.33 | 49.17 | 47.08 |
| Separate halves | 46.22 | 44.06 | 0.57 | 0.35 | 52.35 | 50.63 |
| Reciprocal | 46.52 | 44.39 | 0.53 | 0.21 | 48.70 | 46.65 |
| Directed | 56.43 | 55.22 | 0.27 | 0.29 | 56.45 | 54.73 |

The improvement in exact wording coincides with a drop in scene retrieval. Short runs are especially weak on photographs. We will keep both outcomes in view. Splitting a key at an arbitrary coordinate boundary improved some results only when we changed the readout. We will test the two rules that keep the coordinate system intact.

## Full experiment

Use the three existing `shared12_s` controls and their original `unified_s` parents for seeds 0, 42 and 3072. Train both alternatives for 26,624 steps with the same augmentation, batch sequence, learning schedule and projected rehearsal as the [full caption fit](continuation.md). Keep the last checkpoint from each run. Pair examples within seeds and average the three contrasts. Give individual fits and paired 95% intervals resampling photographs with all associated recordings together. The reference evaluation set has been studied before. These are follow-up comparisons.

* **Directed** blocks gradients into the text or speech target key from single-pair losses involving a photograph. Forecasts in both directions remain supervised. The mixed-input loss is unchanged. This protects some gradients, with no hard guarantee that text information survives changes elsewhere in the shared model.
* **Reciprocal** directly matches a prediction from one sensor with the reverse prediction. For each unordered pair, use one symmetric match. Give the ordinary predicted-to-encoded matches a quarter weight collectively and the mixed-input prediction a quarter weight. This changes both target and loss weighting.
* **Standard** predicts independent encoded keys. All arms also make mixed-input predictions against encoded keys.

The four primary directions are writing → recording, speech → writing, speech → photo and writing → photo. Use the normal encoded key for standard and directed, and a reciprocal prediction as the key for reciprocal. Report a crossed comparison with **both** scoring rules on **all** fits, so a gain from the readout alone can be distinguished from one that needs retraining. Also report both reverse photo directions, the effect of adding a second input at inference and the [object probe](teaching.md#held-out-object-probe). Keep spelling and scene performance separate. A claim that the interference has been resolved requires recovering the two-sensor performance on exact wording while retaining scene retrieval.

[Losses](../../experiments/multimodal/overlap_loss.py) · [Fit](../../experiments/multimodal/overlap_fit.py) · [Scoring](../../experiments/multimodal/overlap_eval.py)
## Results

**A model can keep more of the exact words and still retrieve photographs.** Neither new rule caught up to training with only recordings and transcripts for exact matching. All fits are measured on the same 5,000 SpokenCOCO evaluation photos and 25,035 spoken descriptions. Values are mean rank-one percentages across seeds 0, 42 and 3072. This is gallery search. There is no free-form transcription or caption generation.

| Training and readout | Speech → text | Text → speech | Speech → photo | Text → photo | Photo → text | Photo → speech |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 71.09 | 70.84 | 0.88 | 1.50 | 1.31 | 0.95 |
| Directed | **87.39** | **85.63** | 0.77 | 1.50 | 0.71 | 0.47 |
| Reciprocal | 80.58 | 79.04 | 0.91 | 1.57 | 1.57 | 0.92 |
| No new photos | 92.36 | 91.32 | — | — | — | — |

### Paired differences

All entries below compare to Standard in percentage points. Intervals are conditional on the trained weights and fixed galleries, using 20,000 bootstrap draws of photos with their recordings. The Standard controls at seeds 42 and 3072 used different GPU hardware from the new fits. The [full data](scores/aspects/paired.csv) include each seed and the paired draws' endpoints. Near-zero differences with wide intervals leave meaningful uncertainty.

| Prediction | Directed | Reciprocal |
| --- | ---: | ---: |
| Speech → text | +16.30 [15.92, 16.68] | +9.49 [9.14, 9.84] |
| Text → speech | +14.80 [14.43, 15.15] | +8.20 [7.87, 8.52] |
| Speech → photo | −0.11 [−0.20, −0.02] | +0.03 [−0.07, 0.13] |
| Text → photo | +0.00 [−0.13, 0.13] | +0.07 [−0.06, 0.21] |
| Photo → text | −0.60 [−0.83, −0.37] | +0.26 [−0.01, 0.53] |
| Photo → speech | −0.49 [−0.69, −0.29] | −0.03 [−0.25, 0.18] |

**Part of the gain comes from how we search.** Keep the Standard weights and change only the gallery key to its reverse prediction. Speech → text improves 2.71 points, and text → speech improves 1.48. On the reciprocal weights the same readout changes add 4.07 and 3.09 points. The model can precompute either gallery without seeing the query.

**A second sensor can help or interfere.** On Standard, providing the matching image with the recording raised text retrieval from 71.09% to 74.16%. A mismatched image gave 61.21%. On Reciprocal, the two-input readout reached 78.91%, below 80.58% for the single audio query with reciprocal scoring. Adding speech to text did not reliably improve photo retrieval over text alone. The two-input predictor uses the ordinary target key, so comparison with reciprocal single-input scoring also changes the readout.

### What remained in memory?

An [80-class object probe](teaching.md#independent-object-probe) reads a single sensor's memory. Values are mean average precision in percent. In particular, remembering spoken detail does not ensure more information about the objects in a scene. The image probe uses 2,000 paired bootstrap draws.

| Held-out sensor memory | Standard | Directed | Reciprocal |
| --- | ---: | ---: | ---: |
| Photo | 29.38 | 29.66 | 28.71 |
| Text | 52.07 | 47.15 | 51.93 |
| Speech | 38.04 | 31.03 | 37.19 |

The image probe changed by +0.28 points [0.01, 0.54] with Directed and −0.67 [−0.95, −0.41] with Reciprocal. Even where photo retrieval was similar, detected object information changed. We consider interference **unresolved**. The directed model still trails the no-new-photo control by 4.97 points [4.72, 5.22] on speech → text and 5.69 [5.42, 5.95] on text → speech.

### Recompute

In the unified environment, verify the source bindings and reproduce the report on CPU. The first command fetches checkpoints, training traces, ranks and probe scores. The [release](../artifacts/multimodal-aspects.json) includes all ten new models.

```bash
python tools/artifacts.py fetch multimodal multimodal-shared multimodal-aspects multimodal-twelve multimodal-continual multimodal-teaching multimodal-objects
python -m experiments.multimodal.overlap_lock
python -m experiments.multimodal.aspect_report
```

To refit, use the [pinned continuation tree and caption inputs](teaching.md#reproduce-a-control) plus `overlap_fit.py` and `overlap_loss.py`. Use `--steps 3328` for the four short runs or `--steps 26624` for the main comparison. Replace `directed` with `reciprocal` for the second rule. Change the parent, digest, seed and name together for the other fits. Run the evaluator from the current tree on each split.

```bash
python -m experiments.multimodal.overlap_fit models/multimodal/unified_s0.pt \
  --sha256 6af3e37e2c3aebc1c820ad62e8059b364dfa0ecdcd6911a87bef3e77e8ca4187 \
  --rule directed --name aspect_directed_s0 --seed 0 --steps 26624 \
  --require-code 72a8e5659b4c82d4cf8debf541f6cbdb96dfcda03bf0c23acfebb9014af74e43
python -m experiments.multimodal.overlap_eval models/multimodal/aspect_directed_s0.pt --split val
```

[Run identities](frozen/aspects.json) · [Screen](scores/aspects/screen.csv) · [Development](scores/aspects/dev.csv) · [Evaluation](scores/aspects/val.csv) · [Paired estimates](scores/aspects/paired.json) · [Object probes](scores/aspects/objects.json) · [Audit code](../../experiments/multimodal/aspect_report.py)
