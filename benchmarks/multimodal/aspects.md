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
