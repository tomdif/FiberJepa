# Do longer patterns of movement help one multi-sensor model?

On phone development data the eleven-source Small models correctly matched about one in four activities to its name. A separate linear fit using summary statistics reached 33%. The shared network already sees up to 64 numeric observations and backward rates. It may struggle to infer repetition, the duration of a change or typical amplitude from those tokens.

**This extension was designed after development and before the first held-out multimodal scores.** Keep the [original primary](protocol.md). The extra model is a prospective test of a change to the shared numeric encoder. No previously scored test attempt or evaluation label enters training.

## Held-out results

**All nine held-out people improved on the primary phone comparison.** Accuracy rose from 17.25% to 23.32% for seed 0. The equal-person difference was +6.07 percentage points [3.76, 8.60]. The watch recordings improved for eight people and declined for one, a difference of +6.58 points [2.95, 10.67]. The 18 activity names were unchanged.

[All outcomes](scores/temporal.csv) · [Primary paired intervals](scores/paired/temporal_s0_vs_unified_s0.json) · [Seed variation](scores/temporal_seeds.json) · [Training records](training/temporal.csv) · [Frozen weights](frozen/temporal.json) · [Download weights and individual outcomes](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-temporal.zip) · [Contents](../artifacts/multimodal-temporal.json)

| Seed | Phone, original → temporal | Watch, original → temporal | MotionSense 5, original → temporal | MotionSense 18, original → temporal |
| --- | ---: | ---: | ---: | ---: |
| 0 | 17.25 → 23.32 | 16.42 → 23.00 | 79.38 → 85.83 | 51.91 → 62.95 |
| 42 | 18.46 → 22.84 | 18.68 → 22.52 | 84.10 → 86.98 | 57.92 → 67.60 |
| 3072 | 16.59 → 24.69 | 14.75 → 22.73 | 81.56 → 88.40 | 57.36 → 66.22 |
| Mean | 17.44 → 23.62 | 16.62 → 22.75 | 81.68 → 87.07 | 55.73 → 65.59 |
| Separate linear classifier | 26.62 | 24.63 | 88.26 | 69.34 |

Entries are percentages. The first two columns use 644 phone and 628 watch windows on WISDM, with nine held-out participants. For seed 0 the temporal model trailed the separate feature classifier by 3.30 points [−8.02, +2.01] on the phone and 1.62 points [−6.45, +3.08] on the watch. Differences are model minus classifier. The intervals include zero in both cases.

### Do the gains travel?

[MotionSense](external.md) is an additional follow-up using 24 people, 360 recordings and a different phone study. We ran the already frozen temporal models after seeing the WISDM results. No training or adaptation used these observations. The primary five-choice gain was +6.46 points [3.16, 9.86]. Keeping the other 13 possible answers in the gallery increased the gain to +11.04 points [7.01, 15.28]. The feature classifier remained ahead by 6.39 points [2.29, 10.69] in that larger gallery. The five activities and clips are the same for both gallery sizes. The evidence supports better transfer from the change in representation. It falls short of an advantage over a dedicated classifier.

[External scores and confusion matrices](scores/external_temporal.json) · [Individual predictions](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-temporal-external.zip) · [Checksums](../artifacts/multimodal-temporal-external.json)

### What changed elsewhere?

| Primary input | 50 ms error | 200 ms | 400 ms | Acceleration only, activity | Rotation only, activity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phone, original | 0.742 | 1.050 | 0.931 | 9.30% | 8.55% |
| Phone, temporal | 0.726 | 1.034 | 0.927 | 10.57% | 15.05% |
| Watch, original | 0.934 | 1.292 | 1.333 | 9.18% | 7.82% |
| Watch, temporal | 0.904 | 1.274 | 1.334 | 15.49% | 15.50% |

Errors are root mean squares in phone-normalized units with both sensors available. At 200 ms the phone error fell by 0.015 [0.007, 0.027]. At 400 ms changes were small and uncertain. Removing either sensor still hurts activity retrieval.

Over the same three fits, mean spoken path selection went from 98.34% to 97.75%. Mean isolated word retrieval went from 93.35% to 93.49%. Eight-step error on real recordings fell from 35.56 to 34.69 mm on SoundAct and from 6.97 to 6.85 mm on CRIA. These small changes were not uniform. For seed 0 the CRIA error rose from 6.88 to 7.09 mm. The extra computation and parameters come with the mechanism. There is no capacity-only control here.

All three models completed training. Every step crossed the clipping threshold. The largest 99th percentile of sampled relative updates across seeds was 0.0962%. Intervals are unadjusted 95% paired participant intervals. Repeating a fit does not create more participants.

## A residual for changes at different rates

Add one [shared transform](../../fiber/multimodal/temporal.py) to the state, contact and previous-command inputs. For each sensor, retain the latest 64 time positions including gaps. Use each channel and the lengths of complete consecutive triples of channels. Grouping by three can be helpful for acceleration and force. It can also group unrelated coordinates. These lengths use the supplied normalized coordinates.

1. Measure average level, deviation, extrema relative to the mean, most recent deviation, three summaries of backward rates, observed fraction and time span. A missing measurement invalidates either adjacent rate. Reject a rate if time did not advance.
2. Measure energy in eight frequency bands from sine and cosine projections at the actual observation times. Center only on visible values. These are features of the last window in sample units. They depend on sampling, gaps and window length.
3. The same projection maps the summaries for each numeric sensor to a vector. Per-sensor coefficients add it to the slots before the first self-attention block. Use no contribution for a channel with fewer than two distinct times. A single observation or a missing sensor cannot activate this residual.

The model has **4,692,756 parameters**, an increase of 256,740. It uses the same text targets, predictor, action basis, numeric readout, losses, commands, normalization and sampling schedule. It adds no activity classifier. Initialize the final projection at zero. The [CPU check](initial.json) compared every original parameter and initial forecasts with [the original implementation](https://github.com/tomdif/FiberJepa/tree/64c8d45) for all three seeds.

## Fixed comparison

Use [revision a6bc376](https://github.com/tomdif/FiberJepa/tree/a6bc376) for the frozen training source hashes. Train `temporal_s0`, `temporal_s42` and `temporal_s3072` for 26,624 updates each. Use the [eleven-source Small recipe](README.md#training-on-eleven-sources), adding `--temporal`. Match each seed to the corresponding `unified_s` run on the same GPU type. Use the final step of seed 0 for the main comparison and report all three seeds. Preserve the original full test and additional transfer partitions.

Measure activity retrieval on phone and watch, giving each held-out person equal weight. Also check motion errors at 50, 200 and 400 ms, missing sensors, all other prediction panels and the stability traces. Report paired differences against the original model and compare to the same feature regression. There are only nine test participants. These are descriptive intervals under the [existing protocol](protocol.md). A different input projection, extra parameters and additional computation all change together.

```bash
# With the original eleven-source evidence and multimodal-external available
python tools/artifacts.py fetch multimodal-temporal multimodal-temporal-external
python -m experiments.multimodal.tables temporal
python -m experiments.multimodal.stability temporal --verify-traces
python -m experiments.multimodal.external_more temporal
python -m pytest -q tests/test_multimodal_temporal.py
python -m experiments.multimodal.temporal_check
# Optional comparison with the earlier revision
mkdir -p scratch/temporal-check
git archive 64c8d45 fiber | tar xf - -C scratch/temporal-check
python -m experiments.multimodal.temporal_check --original scratch/temporal-check
```
