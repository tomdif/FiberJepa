# A clock from the shape of a movement

In the [first experiment](tempo.md#what-movement-alone-reveals), the corrected video representation often treated a fast smooth reach as fast and abrupt. Observing the demonstrations at different rates changed the apparent strength of smoothing. What if we measure the **times at which the wrist or the image completes each fraction of its movement**?

[Clock](../../fiberjepa/clock.py) · [Input features](../../experiments/multimodal/clock_features.py) · [Fit](../../experiments/multimodal/clock_fit.py) · [New reaches](../../experiments/multimodal/clock_reaches.py) · [Registration](frozen/clock.json)

## From a sequence to a timing vector

Divide a complete path into 32 equal fractions of its measured length. Record the time at the midpoint of each fraction. A speed change stretches all those times together. Smooth starts and stops shift some times earlier and others later. These shifts can be compared in one Euclidean space even when the inputs have different dimensions.

More precisely, assign unit mass to a recording, with mass in each interval proportional to its share of total change, spread uniformly within that interval. Sample its inverse cumulative distribution at 32 uniformly spaced midpoints. The mean squared difference of two such vectors approximates squared one-dimensional Wasserstein distance. Only the **time axis** has this interpretation. It does not assert that entire image and robot representations are isometric.

The underlying geometry is established work. See [Peyré's notes on one-dimensional transport](https://optimaltransport.github.io/slides-peyre/CourseOT.pdf#page=8), [Park et al. on the cumulative distribution transform](https://arxiv.org/abs/1507.05936) and [Thareja et al. on signal parameter estimation](https://arxiv.org/abs/2207.07989). [Moon et al.](https://arxiv.org/abs/2610.32676) study the related problem of learning a speed prior for robot demonstrations. Here the question is whether the **same fitted map** can identify timing in single-camera and wrist features of a frozen predictive system on combinations absent during fitting.

## One map shared between observations

Use the [same motor checkpoint](motor.md) as before. At each observation, keep either the local RGB tokens or the local state tokens from the three visible wrist position channels. Flatten all tokens for the frame. Use Euclidean distances between observations one tick apart and two ticks apart. No image positions, joint names, motion templates, desired destination or clock labels enter the fitted map at inference. It requires the recording to be segmented beforehand.

In a region with nearly constant speed, a step twice as long can change the embedding by less than a factor of two. Estimate a local power for the recording from the base-two logarithm of the two-step distance divided by the mean of the neighboring one-step distances. Clip this ratio to [1, 2]. Weight each term by the smaller of the neighboring changes. Bound the resulting power below by 1/3. Raise each one-step distance to the reciprocal power before forming the timing vector. This adjustment is a hypothesis. Curvature, sensor noise and pauses can also change the ratio. Include an unadjusted control.

Fit on the original **64 teaching starts**. For each start the four available profiles are plain slow (20 ticks), normal (16), normal smooth (16) and plain fast (12). Pool both modalities as separate records. The same 32 × 2 matrix and two offsets, **66 fitted scalars**, read either stream without a modality indicator. The frozen architecture is unchanged. This head uses the known timing categories and nominal durations in fitting.

1. Let the mean timing vectors for these four profiles be `S, N, M, F` in that order. Define two directions `(S − F) / 8` and `M − N`. Estimate the covariance around each group's mean and pool those residuals. Add 1% of the mean variance to the diagonal.
2. Fit durations and smoothing to the two directions by generalized least squares, relative to `N`. For a change in the first direction of `a`, report a duration of `16 + a` ticks.
3. Correct the second coefficient for the predicted duration. If the duration is `n` and the coefficient is `b`, report `16 b / n` as the smoothing coordinate. This accounts for the larger absolute timing change caused by the same relative deformation of a longer reach.
4. Classify by the nearest of the three nominal durations and a smoothing coordinate above 0.5. A nonpositive predicted duration counts as a failed decision. The duration estimate itself is continuous.

## Development on the previous recordings

These runs **reuse the old evaluation data**. We inspected errors and tried several summaries including harmonic projections, regularization strengths, time normalization and exponents before choosing this protocol. These scores are descriptive.

| Input and map | New, correct /768 | Turn, correct /768 | Two withheld styles, total /512 |
| --- | ---: | ---: | ---: |
| Shared on local video | 761 | 767 | 509 |
| Shared on wrist | 768 | 768 | 512 |
| Fit on wrist only, apply to video | 749 | 756 | 509 |
| Fit on video only, apply to wrist | 768 | 768 | 512 |
| Shared on raw pixels and coordinates, use powered Euclidean pixel changes | 746 | 767 | 512 |
| Shared on raw pixels and coordinates, use absolute pixel changes | 765 | 768 | 512 |

The earlier correction on local video scored 45.31% and 55.73% on slow smooth and fast smooth. Here the shared map reached 254/256 and 255/256. A direct measurement still leads on these recordings. We selected the stronger raw control by its six-way scores before the next starts.

## Fresh paired test

Use 128 previously unused eight-cube resets. Record each of six profiles on three routes per reset. The first two follow the same straight line, with different active durations. The third adds a sideways sinusoidal bend with amplitude 20% of the planar displacement using the second schedule. The wrist goal is identical. The curved route is an extra challenge. There is no grasp. Keep 32 positioning commands and 28 observation intervals at 20 Hz everywhere.

- **Reference** has original durations 20, 16, 12 and the original teaching camera.
- **Angle** films the same executions from a random azimuth, an elevation between −72° and −30° and a distance of 0.79–1.04 m. The viewpoint is fixed within a recording.
- **Pace** keeps the original camera and changes all three active durations. Sample uniformly from 19, 21, 23 for slow, 15 or 17 for normal and 10, 11, 13 for fast. The smooth and plain counterparts share the duration.
- **Both** films Pace from the same new camera as Angle.
- **Arc** uses the new camera and durations on the curved reach.

The registered primary is **Shared minus Absolute in correct percentage points on the 256 slow smooth and fast smooth videos under Both**. Absolute uses a timing map with the same dimensions and training examples on the sum of absolute RGB changes and Euclidean wrist changes. It has no learned image encoder or power law. Report a 95% percentile interval by resampling the 128 starts with both styles kept together, 20,000 replicates with seed 7459302. Also report all styles, duration accuracy, sensor ablations, actual motion and the previous temporal filter.

The paired views do not count as additional physical reaches. Every run is retained. Replay the full image and sensor history from the recorded controls. Regenerate every command for one in eight starts.

## Held-out results

The 66-coefficient shared quantile clock on frozen local video embeddings jumped sharply over the earlier 5,121-parameter temporal filter on unseen speed/smoothness combinations, reaching **98.05% (251/256)** on **Both** versus 44.14%–51.17% across the three previous fits (**+46.88 to +53.91 points**), with a continuous duration MAE of **0.327 ticks**. However, on the registered primary comparison (**Shared minus Absolute** on the 256 withheld combinations under **Both**), the raw absolute pixel-change clock still led at **99.61% (255/256)**, giving a paired difference of **−1.56 percentage points** [−3.13, −0.39] (0 vs 4 paired wins; overall 751/768 vs 763/768, duration MAE 0.327 vs 0.243 ticks).

| Input and map | Reference /768 | Angle /768 | Pace /768 | Both /768 (held /256) | Arc /768 (held /256) | Both duration MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared on local video (`shared`) | 767 | 757 | 760 | 751 (251) | 727 (241) | 0.327 |
| Shared on local video, no power law (`no_power`) | 754 | 754 | 751 | 738 (249) | 722 (237) | 0.382 |
| Shared on local video, no duration scaling (`no_scale`) | 761 | 752 | 751 | 736 (240) | 707 (225) | 0.327 |
| Video-only fit on local video (`camera`) | 767 | 756 | 762 | 748 (251) | 730 (242) | 0.315 |
| Wrist-only fit applied to local video (`wrist_to_video`) | 751 | 731 | 737 | 723 (250) | 711 (246) | 0.443 |
| Shared on wrist embeddings (`shared_wrist`) | 768 | 768 | 768 | 768 (256) | 761 (249) | 0.106 |
| Video-only fit applied to wrist (`video_to_wrist`) | 768 | 768 | 768 | 768 (256) | 763 (251) | 0.138 |
| Shared on raw pixels + wrist, powered (`raw`) | 749 | 760 | 747 | 753 (253) | 752 (251) | 0.289 |
| Shared on raw pixels + wrist, unpowered (`raw_plain`) | 766 | 765 | 760 | 756 (252) | 743 (244) | 0.309 |
| Shared on absolute RGB + wrist (`absolute`) | 767 | 766 | 765 | **763 (255)** | 749 (248) | **0.243** |
| Coordinates only (`coordinates`) | 768 | 768 | 768 | 768 (256) | 768 (256) | 0.079 |
| Previous temporal filter, seed 0 / 42 / 3072 | 629 / 618 / 633 | 639 / 623 / 641 | 630 / 628 / 640 | 626 / 615 / 629 (124 / 113 / 131) | 607 / 608 / 613 (114 / 110 / 123) | 0.385 / 0.348 / 0.366 |

- **Ablations confirm both geometric corrections.** On **Both**, removing duration-relative smoothing (`no_scale`) lost **4.30 points** [1.95, 7.03] on withheld combinations (11 vs 0 paired wins) and **6.25 points** on **Arc**. Removing the chord power law (`no_power`) lost **1.69 points** [0.52, 2.86] overall on **Both** (+0.78 points [0.00, 1.95] on withheld) and increased duration MAE by 0.056 ticks.
- **Cross-modal transfer works without modality labels.** A map fit only on video (`video_to_wrist`) scored **768/768 (100%)** on Reference, Angle, Pace and Both, and 763/768 on Arc. A map fit only on wrist (`wrist_to_video`) still reached 250/256 (97.66%) on withheld combinations under Both and 246/256 (96.09%) under Arc.
- **Where errors remain.** Adding a sideways bend (**Arc** minus **Both**) dropped `shared` by **−3.12 points** [−5.47, −0.91] overall (−3.91 points [−7.03, −1.17] on withheld), with 32 of 41 Arc misses being style confusions. In clean static-background scenes, global `L2` changes over `4×4` stride-16 RGB patch tokens remain slightly noisier than raw pixel `L1` differences.
- **Physical audit.** All 138,240 commands and 111,360 frames across 128 fresh starts passed replay verification (288 recomputed proposals). Every reach finished within 1.373 mm of its target, and smoothing reduced velocity RMS change while raising peak speed in 128/128 matched pairs across all speeds and routes.

[Summary and intervals](scores/clock/summary.json) · [Totals](scores/clock/totals.csv) · [Per-trial choices](scores/clock/choices.csv) · [Coordinates](scores/clock/coordinates.csv) · [Physical records](scores/clock/records.csv) · [Report code](../../experiments/multimodal/clock_report.py) · [Tests](../../tests/test_command_clock.py)
