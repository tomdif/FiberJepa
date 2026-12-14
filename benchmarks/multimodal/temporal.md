# Do longer patterns of movement help one multi-sensor model?

On phone development data the eleven-source Small models correctly matched about one in four activities to its name. A separate linear fit using summary statistics reached 33%. The shared network already sees up to 64 numeric observations and backward rates. It may struggle to infer repetition, the duration of a change or typical amplitude from those tokens.

**This extension was designed after development and before the first held-out multimodal scores.** Keep the [original primary](protocol.md). The extra model is a prospective test of a change to the shared numeric encoder. No previously scored test attempt or evaluation label enters training.

## A residual for changes at different rates

Add one [shared transform](../../fiber/multimodal/temporal.py) to the state, contact and previous-command inputs. For each sensor, retain the latest 64 time positions including gaps. Use each channel and the lengths of complete consecutive triples of channels. Grouping by three can be helpful for acceleration and force. It can also group unrelated coordinates. These lengths use the supplied normalized coordinates.

1. Measure average level, deviation, extrema relative to the mean, most recent deviation, three summaries of backward rates, observed fraction and time span. A missing measurement invalidates either adjacent rate. Reject a rate if time did not advance.
2. Measure energy in eight frequency bands from sine and cosine projections at the actual observation times. Center only on visible values. These are features of the last window in sample units. They depend on sampling, gaps and window length.
3. The same projection maps the summaries for each numeric sensor to a vector. Per-sensor coefficients add it to the slots before the first self-attention block. Use no contribution for a channel with fewer than two distinct times. A single observation or a missing sensor cannot activate this residual.

The model has **4,692,756 parameters**, an increase of 256,740. It uses the same text targets, predictor, action basis, numeric readout, losses, commands, normalization and sampling schedule. It adds no activity classifier. Initialize the final projection at zero. The [CPU check](initial.json) compared every original parameter and initial forecasts with [the original implementation](https://github.com/tomdif/FiberJepa/tree/64c8d45) for all three seeds.

## Fixed comparison

Train `temporal_s0`, `temporal_s42` and `temporal_s3072` for 26,624 updates each. Use the [eleven-source Small recipe](README.md#training-on-eleven-sources), adding `--temporal`. Match each seed to the corresponding `unified_s` run on the same GPU type. Use the final step of seed 0 for the main comparison and report all three seeds. Preserve the original full test and additional transfer partitions.

Measure activity retrieval on phone and watch, giving each held-out person equal weight. Also check motion errors at 50, 200 and 400 ms, missing sensors, all other prediction panels and the stability traces. Report paired differences against the original model and compare to the same feature regression. There are only nine test participants. These are descriptive intervals under the [existing protocol](protocol.md). A different input projection, extra parameters and additional computation all change together.

```bash
python -m pytest -q tests/test_multimodal_temporal.py
python -m experiments.multimodal.temporal_check
# Optional comparison with the earlier revision
mkdir -p scratch/temporal-check
git archive 64c8d45 fiber | tar xf - -C scratch/temporal-check
python -m experiments.multimodal.temporal_check --original scratch/temporal-check
```
