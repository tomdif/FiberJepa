# Does the order of observations help?

A tap and a stroke can have the same starting and ending location. A quick return to the starting position can have zero displacement. The existing [Fiber command features](../../fiber/multimodal/actions.py) distinguish some commands by how the intervening motion unfolds. This experiment applies a related idea to the sensor histories that inform a prediction.

## A shared path for each input

The [encoder](../../fiber/multimodal/paths.py) pools visible content at each time, before adding its time embedding. It uses 32 learned pairs of coordinates, bounded by a hyperbolic tangent. Each pair can trace a curve. Compute three types of evidence for each stream.

- The 64 differences between the last and first visible points.
- The signed area in each of the 32 planes. Closing the path with a straight line gives the area relative to that chord. Clockwise and counterclockwise motion give opposite signs.
- The 64 areas between elapsed time and each coordinate, divided by duration. This distinguishes early and late changes, including a return along the same line. It is invariant to changing the time origin and a positive rescaling of the clock, up to floating point and the small denominator floor. This property concerns the area calculation only. The main encoder still sees the actual times.

Apply an inverse hyperbolic sine to each result. The same two linear layers and SiLU transform these features into a residual for every sensor. Stream and slot weights blend these additions into memory. The direct attention path remains. No task index or sensor-specific predictor is introduced. Initialize the final linear transform to zero. The original parameters and initial outputs stay identical at insertion. A constant projected trajectory or fewer than two visible points contributes zero even after training.

A reader can join chunks in chronological order with two endpoints, accumulated areas and one presence bit per stream and example. A gap connects its nearest visible neighbors with a segment. This can miss excursions that happened during a dropout. The method assumes chronological input. It summarizes the path of learned content, which can also change with visibility, camera motion or measurement quality. One speech spectrogram is a single observation. There is no new area within that spectrogram or within a single text string.

## Comparison fixed before the four full fits

Use the [eleven-source recipe](README.md#training-on-eleven-sources), unchanged command representation and 26,624 updates. Add `--paths area` for `path_s0`, `path_s42` and `path_s3072`. Use `--paths endpoints` with seed 0 for `path_end0`. Both variants contain **4,516,164 parameters**, 80,148 more than the original. The control feeds zeros for both types of area. Those columns are inactive, so this matches nominal size and does not match effective capacity. The code and schedule checks are in [freeze.py](../../experiments/multimodal/freeze.py).

The primary question is activity name retrieval from a 64-tick phone history, comparing seed 0 against the original seed 0 with equal weight per held-out person. Also compare against the endpoints control, the other two seeds against their corresponding originals and all models on the watch transfer partition. Report all previous tasks and gradients to expose costs to other predictions. The [numeric temporal study](temporal.md) is a separate change. No temporal residual is used in this experiment.

The comparison uses previously evaluated partitions. Earlier results, including poor activity retrieval, informed the design. This is a follow-up on an existing benchmark. A new cohort would be needed for independent confirmation.

```bash
python -m pytest -q tests/test_multimodal_paths.py
```

These tests cover exact insertion, a square in both directions, translations, clock changes, dropped points, fixed storage, arbitrary partitions, the rolling cache, heterogeneous queries, prefix causality and finite gradients.

## Results

**The primary phone comparison was inconclusive.** For seed 0, adding path areas to the original encoder changed accuracy by −0.31 percentage points [−2.62, 2.16]. Against the endpoints-only fit, the change was −0.92 [−2.47, 0.63]. On a watch, the area fit scored 3.60 points lower than the endpoints fit [−5.56, −1.60]. Even though both added terms can describe order, their usefulness on measured histories remains uncertain.

| Seed | Phone, original → areas | Watch, original → areas |
| --- | ---: | ---: |
| 0 | 17.25 → 16.94 | 16.42 → 16.33 |
| 42 | 18.46 → 18.16 | 18.68 → 18.14 |
| 3072 | 16.59 → 20.19 | 14.75 → 15.59 |
| Mean | 17.44 → 18.43 | 16.62 → 16.69 |
| Endpoints only, seed 0 | 17.86 | 19.92 |
| Separate temporal fit, three-seed mean | 23.62 | 22.75 |

Each entry gives percent correct with equal weight for the nine held-out people. One seed accounts for the improvement in the phone mean. On the separate [MotionSense transfer](external.md) study, the mean on five candidate labels changed from 81.68% to 81.30%, and the mean on all 18 from 55.73% to 58.02%. The [temporal encoder](temporal.md) had larger improvements in every one of these four comparisons.

All four fits reached 26,624 updates. Across the three area fits, word recognition changed from 93.35% to 93.37%, spoken path decisions from 98.34% to 97.85%, and mean arm-position error per SoundAct recording from 35.56 to 34.71 mm. The [combined training study](integration.md) still includes the area term as specified. Its comparison with the base fit changes both the temporal and area terms together. It cannot isolate the contribution of either change.

[All measurements](scores/paths.csv) · [Seeds](scores/paths_seeds.json) · [Paired primary comparison](scores/paired/path_s0_vs_unified_s0.json) · [Endpoints comparison](scores/paired/path_s0_vs_path_end0.json) · [External transfer](scores/external_paths.json) · [Stability](training/paths.csv) · [Frozen weights](frozen/paths.json) · [Model files](../artifacts/multimodal-paths.json) · [External records](../artifacts/multimodal-paths-external.json)

```bash
python tools/artifacts.py fetch multimodal multimodal-development multimodal-interventions
python tools/artifacts.py fetch multimodal-controls multimodal-size multimodal-shared multimodal-external
python tools/artifacts.py fetch multimodal-paths multimodal-paths-external
python -m experiments.multimodal.tables paths
python -m experiments.multimodal.external_more paths
python -m experiments.multimodal.stability paths --verify-traces
```
