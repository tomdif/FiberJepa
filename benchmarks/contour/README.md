# Fiber-JEPA Contour

**How much can a controller improve in the same 25 moves?** On 60 new shape and camera pairs, Contour completed **5,416 of 7,200 attempts (75.22%)**. The earlier aligned controller completed **1,401 (19.46%)**. Contour improved on every pair. The paired gain was **55.76 percentage points** with an adjusted interval of **52.18 to 59.28**.

[First puzzle with actual camera frames](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-first-puzzle.html) · [Offline viewer for every trial](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-contour.html) · [Weights](https://github.com/tomdif/FiberJepa/releases/download/research-v1/contour-models.zip) · [Traces](https://github.com/tomdif/FiberJepa/releases/download/research-v1/contour-runs.zip) · [Full statistics](summary.json)

## Try the first puzzle

| Start image | Goal image |
| --- | --- |
| ![Blue pusher and joined rectangles on the board at reset](start.png) | ![Same object in its required final pose](goal.png) |

The blue disk is the fingertip. Slide and turn the block by pushing it. It cannot be picked up. Only the block's pose counts. The goal image stays fixed. After each command the controller sees a new 224 × 224 RGB frame. The camera is stationary but can be tilted, rotated and offset. Each pair combines a different two-rectangle outline and camera. These are simulated images from a custom extension of [Push-T Pro](../pusht-pro/README.md).

A command lasts 0.1 seconds. The block's center of mass must be within 20 units on a 512-unit table and its angle within 20° for ten consecutive observations after commands. With only 25 commands, **16 is the latest possible first step of the hold**. In the first listed task with fit 0, Contour enters on 14 and holds through 23. Legacy gets there on 22 and runs out of time. The controller only has the images, its action history and knowledge of this kind of workspace. The evaluator uses the hidden simulator pose.

Run one decision from these two images on CPU from the checkout root. The example uses its own batch size and random stream. Download the first viewer above to see the actual evaluation.

```bash
python -m pip install -e '.[contour]'
python tools/artifacts.py fetch contour-models
python examples/contour.py
```

## What changed?

1. **Read the outline.** After aligning the board from visible edges, fit two rectangles in the goal image. Measure the block's turn relative to this reference using multiple orders of image moments. The first-frame relative angle was off by over 20° in 41 of 2,400 tasks for the original sensor and zero for the new sensor. Absolute orientation is harder. The fitted goal axis alone was off by over 20° on 105 tasks.
2. **Predict the effect of contact.** Express the motion in a frame pointing from the pusher toward the block. Sample four positions along the predicted free movement. Estimate gaps, surface directions and leverage on the measured outline. A network with 80,741 parameters predicts motion and a 32-dimensional future embedding. With the original T training trajectories, the complete revised system already solves **57.67%**.
3. **Reach a useful side early.** Ask for earlier contact, redistribute clipped commands, and score when a trajectory can enter the target region. The planner looks 14 steps ahead, scores two rounds of 192 trajectories, keeps eight, executes one action and replans. All arms score 384 paths at every step, including when the controller brakes. Equal counts can still have different compute costs.
4. **Practice on varied shapes.** Train on image measurements and commands from 19,000 short simulated pursuit episodes and reserve 1,000 for validation. Each predictor has 380,000 training transitions. The original T collection used longer episodes. Changes to pursuit, trajectory length and calibration accompany the new data. The Fixed control uses the same pursuit procedure on the nominal T.

![All fresh success rates and twelve adjusted paired contrasts](../../docs/assets/contour.svg)

## Results on new shapes and cameras

The [protocol](protocol.md), [sample](settings.json), [starts](cases.csv), [code and checkpoint hashes](lock.json) were public [before scoring](https://github.com/tomdif/FiberJepa/commit/087f95e). The new panel has 2,400 distinct tasks, 40 per pair. Each task was run once with each of three model fits for all eleven arms. All 79,200 attempts ran and replayed. The table gives successes by seed out of 2,400 and totals out of 7,200.

| Controller | Fit 0 | Fit 42 | Fit 3072 | Total | Success |
| --- | ---: | ---: | ---: | ---: | ---: |
| Legacy, earlier aligned model | 469 | 452 | 480 | 1,401 | 19.46% |
| Geometry, revised visual measurements | 620 | 587 | 563 | 1,770 | 24.58% |
| Pace, add deadline-aware search | 1,010 | 1,024 | 1,036 | 3,070 | 42.64% |
| Frame, add contact-frame prediction | 1,386 | 1,373 | 1,393 | 4,152 | 57.67% |
| Fixed, train on pursuit of a T | 1,418 | 1,415 | 1,417 | 4,250 | 59.03% |
| **Contour, train on varied shapes** | **1,796** | **1,808** | **1,812** | **5,416** | **75.22%** |
| Slow, use the original search | 1,283 | 1,267 | 1,279 | 3,829 | 53.18% |
| Static, simplify the command conversion | 1,792 | 1,802 | 1,808 | 5,402 | 75.03% |
| Chord, straighten the prefix | 1,568 | 1,547 | 1,523 | 4,638 | 64.42% |
| Smooth, propose smooth commands | 1,587 | 1,539 | 1,563 | 4,689 | 65.13% |
| Unmatched, remove future embedding agreement | 1,820 | 1,825 | 1,825 | 5,470 | 75.97% |

**Which changes earned their keep?** Compared with the same contact predictor under the earlier search, deadline-aware search gained 22.04 points. Varied play improved on fixed-shape pursuit by 16.19 points. Contour, Static, Chord and Smooth hold the fit, data, perception, scorer and candidate count fixed. The tests favor curved contact proposals over smooth or straightened ones. They leave the history-aware inverse and the future embedding loss unresolved. The highest point estimate belongs to the control trained without explicit future matching. That network still receives motion supervision and an embedding variance penalty.

| Left minus right | Points | Adjusted interval | Wins / losses | Pairs + / = / − |
| --- | ---: | ---: | ---: | ---: |
| Contour − Legacy | +55.76 | [+52.18, +59.28] | 4,046 / 31 | 60 / 0 / 0 |
| Frame − Legacy | +38.21 | [+34.24, +42.08] | 2,892 / 141 | 60 / 0 / 0 |
| Geometry − Legacy | +5.13 | [+2.36, +7.92] | 946 / 577 | 47 / 1 / 12 |
| Pace − Geometry | +18.06 | [+16.01, +20.04] | 1,577 / 277 | 60 / 0 / 0 |
| Frame − Pace | +15.03 | [+12.36, +17.90] | 1,509 / 427 | 59 / 0 / 1 |
| Contour − Frame | +17.56 | [+14.68, +20.50] | 1,423 / 159 | 60 / 0 / 0 |
| Contour − Fixed | +16.19 | [+13.39, +19.08] | 1,348 / 182 | 60 / 0 / 0 |
| Contour − Slow | +22.04 | [+19.90, +24.35] | 1,719 / 132 | 60 / 0 / 0 |
| Contour − Unmatched | −0.75 | [−1.61, +0.10] | 240 / 294 | 18 / 9 / 33 |
| Contour − Static | +0.19 | [−0.88, +1.25] | 296 / 282 | 29 / 5 / 26 |
| Contour − Chord | +10.81 | [+8.90, +12.68] | 1,048 / 270 | 56 / 1 / 3 |
| Contour − Smooth | +10.10 | [+8.32, +11.86] | 988 / 261 | 60 / 0 / 0 |

The [analysis](../../experiments/contour/statistics.py) resamples 60 whole pairs 50,000 times, keeping the 40 tasks, three fits and all arms together. Each percentile interval has 99.583% nominal coverage after correction for twelve comparisons. Wins and losses count attempts on which just the left or right controller held. The last column compares the two totals in each group of 120. These intervals describe variation across shape and view pairs for the three specific fits. The benchmark uses familiar dynamics, a high-contrast square board and a known shape family. Results cannot establish physical robot performance or a ranking across other JEPA tasks.

**Where did Contour still fail?** Of 1,784 misses, 1,259 never met both tolerances. Another 506 arrived after command 16. Just 19 entered in time but failed to hold. Slow got into range at some point more often, yet arrived too late 2,953 times. Reducing the time needed to make useful contact is a better target here than further tuning the brake.

## Repeated panel and numerical reproducibility

The [previous 60 pairs](../replication/README.md) were already known. On these tasks Legacy solved 1,454 / 7,200 (20.19%), Frame 4,066 (56.47%), Contour 5,397 (74.96%) and Static 5,343 (74.21%). All 28,800 repeats ran and replayed. We report them separately. No run was interrupted, omitted or replaced on either panel.

The [device audit](devices.json) found an incidental exact match in the Legacy total. Comparing the original A100 runs to closed-loop replanning on an RTX PRO 6000, **325 attempts gained a hold and 325 lost one**. The raw and aligned initial images, visual measurements, alignment matrices and random state hashes matched. The first command differed numerically in 6,913 attempts but by more than 0.01 on either axis in just 44. Repeated planning can amplify those small changes.

As a separate check, we ran the A100's saved commands on the RTX with the controller disconnected. [All 7,200 grades and hold times matched](physics.json). Only 1,045 complete state histories were bit-identical across devices. The largest discrepancy was 1.05 table units in the body origin and 0.64° in orientation, rounded up. These cross-device checks are exploratory. Every sequence in the registered experiments reproduced its complete physics trajectory exactly when replayed on the machine that recorded it.

## Evidence and reproduction

- **New panel** [grades](fresh.csv) · [observations](fresh-sensors.csv) · [receipts](fresh-receipts.csv)
- **Repeated panel** [grades](prior.csv) · [observations](prior-sensors.csv) · [receipts](prior-receipts.csv)
- **Development** [selection history](development.md) · [76 exploratory runs](pilots.csv)
- **Implementation** [optics](../../fiber/contour/pose.py) · [representation](../../fiber/contour/model.py) · [search](../../fiber/contour/search.py) · [RGB policy](../../fiber/contour/controller.py)
- **Checksums** [training data](../artifacts/contour-play.json) · [checkpoints](../artifacts/contour-models.json) · [all 5,400 trace files](../artifacts/contour-runs.json)

The `entry` columns store the first in-range step. The `hold` columns store the last step of the first completed hold. Missing events are −1. CSV indices start at zero and the viewers label the first pair and task as 01. The larger viewer reconstructs stored poses with display rounding. Grading uses the unrounded state.

After [installation](../../README.md#try-it-on-cpu), run the first line for an offline check. The remaining commands retrieve the underlying records, regrade them and generate an offline viewer. Each viewer output path must be new.

```bash
python -m experiments.contour.analyze
python tools/artifacts.py fetch contour-runs replication-runs
python -m experiments.contour.analyze --traces results/contour
python -m experiments.contour.devices
python -m experiments.contour.viewer
python -m experiments.contour.figure
```

To run the simulator, use the [pinned Linux setup](../../docs/push-t-pro.md#2-prepare-a-linux-environment) and then install the additional OpenCV dependency. The reference machine for both panels was an RTX PRO 6000 Blackwell Server Edition. The optional hardware audit checks the archived A100 commands on that device and assumes the two trace bundles above are installed. Use `--out` with other hardware and compare the resulting JSON. The ordinary replay checks every state bit for bit and can fail on other architectures.

```bash
source scripts/pro_env.sh
python -m pip install -r requirements/contour.txt
python tools/fetch_pro.py
python tools/artifacts.py fetch contour-models contour-play
python -m experiments.contour.preflight
python -m experiments.contour.run replay
python -m experiments.contour.devices --physics
python -m experiments.contour.example
python -m experiments.contour.run run --root results/my-contour
python -m experiments.contour.analyze --traces results/my-contour --out reports/my-contour
```

To train new models, use a fresh checkout with the [Pro cache](../../docs/push-t-pro.md) and the same simulation setup. Either fetch `contour-play` or generate the two collections with the first two commands. Repeated fitting can produce different numerical results. The registered evaluator checks the original weights by SHA-256.

```bash
python -m experiments.contour.play fixed --fixed --phase-lock
python -m experiments.contour.play varied --phase-lock
for seed in 0 42 3072
do
  python -m experiments.contour.train --name radial --seed "$seed"
  python -m experiments.contour.train --name fixed --mixed fixed --seed "$seed"
  python -m experiments.contour.train --name contour --mixed varied --seed "$seed"
  python -m experiments.contour.train --name unmatched --mixed varied --no-match --seed "$seed"
done
```
