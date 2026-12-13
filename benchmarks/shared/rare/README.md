# Which turns appear in training?

The [discarded path audit](../candidates/README.md) found very few options that turned the T and brought the fingertip back within 25 moves. The training images contain very few corresponding examples. For the first fit, the model identified 3,063 large turns in 269,380 reliable 25-move windows. Only 17 combined a large turn with a small fingertip displacement.

[Code](../../../experiments/shared/rare.py) · [Histograms by task, duration and fit](distribution.json) · [Original training sample](../routes/README.md)

Count windows across all four training archives using the proposal network's measured image features. A window qualifies if the geometric mean of the endpoint reliability scores exceeds 0.5. In these fits, all qualifying windows were from PushT. The movement objective uses a continuous weight plus a small floor. It does not discard every window below this reporting threshold.

| Fit | Moves | Reliable windows | Estimated turn ≥120° | Large turn and near return |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 25 | 269,380 | 3,063 | 17 |
| 42 | 25 | 269,354 | 3,059 | 16 |
| 3072 | 25 | 269,013 | 3,039 | 16 |
| 0 | 75 | 124,256 | 16,366 | 44 |
| 42 | 75 | 124,254 | 16,368 | 44 |
| 3072 | 75 | 124,077 | 16,330 | 43 |

Here a near return means a displacement no greater than half the indirect region's measured scale in the initial image, using the proposal learner's scale bounds. The angle is the shortest difference between estimated orientations. A loss of visual tracking can affect both. These are image measurements. The [constructed goals](../turn_return/design.md) use fixed board distances and actual rotations. The rows overlap heavily within and between fits. They measure exposure, not independent examples.

Even at 75 moves, the combination occurs in about 0.035% of the reliable windows. That rarity motivates new proposals and balanced training. It cannot tell us which change would improve control. A model should demonstrate any gain on a new sample with its test protocol fixed beforehand.

Run `python -m experiments.shared.rare check` for the compact summary. With the original training caches and component fits, `python -m experiments.shared.rare verify` reconstructs the complete histograms on CPU from the verified inputs.
