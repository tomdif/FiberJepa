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
