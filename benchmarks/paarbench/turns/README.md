# A square can look right and still fail

**Space solved 4,002 of 4,050 attempts on 1,350 unused episodes (98.81%).** The original Orbit controller solved 3,608 (89.09%). The [preregistered comparison](https://github.com/tomdif/FiberJepa/commit/d8831e8) gained 9.73 percentage points, with a paired 95% interval from 8.67 to 10.77. The control trained without the additional embedding loss solved 4,019 (99.23%).

[All 20,250 attempts](reserve.csv) · [Full results and intervals](reserve.json) · [Command and error records](https://github.com/tomdif/FiberJepa/releases/download/research-v1/turns-reserve.zip) · [Checksums](../../artifacts/turns-reserve.json) · [Protocol](protocol.md) · [Audit](../../../experiments/turns/audit.py)

## What changed on new episodes?

These are 450 distinct source episodes for each of three shapes in the PAARBench PushObj Shift collection. We excluded the original selection and test draws and our practice sources. No bar, square or small tee transitions entered fitting. The tracker knows their outlines. The controller was trained with supervised physical targets, receives images at inference and gets a new image every command. This is a separate whole-controller evaluation. The [fixed optimization comparison](../slope.md) uses a different model, source sample and feedback schedule.

| Controller | Bar by 100 | Square by 100 | Small T by 100 | All by 25 | All by 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Orbit Rim | 1,032 | 1,227 | 1,349 | 2,830 | 3,608 |
| Split the rectangle | 1,260 | 1,247 | 1,349 | 3,096 | 3,856 |
| Also rescale motion | 1,277 | 1,327 | 1,349 | 3,253 | 3,953 |
| Space, also space out withdrawals | 1,309 | 1,344 | 1,349 | 3,272 | 4,002 |
| Space with motion-only training | 1,320 | 1,349 | 1,350 | 3,246 | 4,019 |

Each shape has 1,350 attempts across three fixed training fits. The 25-command and 100-command columns use the same trajectories. The controller receives no success signal at any time. We verified replay and grade for all 405 batches. For the small T, whose representation is unchanged, Space and Orbit matched on every command and frame digest.

At 100, Space gained 412 cases and lost 18 against Orbit. Averaging the three fits within each source, 291 sources improved, eight worsened and 1,051 tied. The three net gains were 151, 107 and 136 successes. All three fits solved 1,307 of 1,350 sources. Every source had at least one successful fit. We keep all three in the score. The interval resamples whole sources within each shape 20,000 times and conditions on the three models.

The largest increment was the split (+6.12 points). Rescaling added 2.40 points. Giving withdrawals more time added 1.21 points. At command 25 Space led the motion control by 0.64 points [−0.20, +1.51]. At 100 it trailed by 0.42 points [−0.84, −0.02], with 26 wins and 43 losses. These secondary intervals are unadjusted. Across both the [earlier public episodes](../revisit/) and these new sources we find no advantage for the additional embedding loss at 100.

## How many misses looked right?

By command 25, 778 Space attempts had failed the full test. **571 of those 778** had reached a visually equivalent target pose at an official checkpoint. A square can look the same after a quarter turn, a bar after a half turn. The hidden angle still decides the benchmark grade. At 100, 25 of 48 misses passed the visual diagnostic, including all six square failures and 19 of 41 bar failures. Of the 23 misses left even under that diagnostic, 22 involved a bar. The published results retain every failed full-angle test.

## Development history

On 100 bar and 100 square practice problems the original [Orbit](../orbit/README.md) scored **163 / 200**. A new controller, Space, reached **200 / 200** within 100 commands. The last square took 95 moves. We used these starts to inspect mistakes and choose changes. This is a development result. The [new protocol](protocol.md) reserves 1,350 other problems and includes a third shape, three trained models and four other controller configurations.

[Registration](lock.json) · [Episodes and offsets](panel.json) · [Every practice outcome](practice.csv) · [Full curves and paired differences](practice.json) · [Motion forecasts](forecast.json) · [2,800 command traces](https://github.com/tomdif/FiberJepa/releases/download/research-v1/turns-practice.zip)

## Three changes

**Show the model two different surfaces.** The contact predictor expects two rectangles. A single box used to appear twice in its input. That made a finger next to *one* surface look close to a second surface too. The [new representation](../../../experiments/turns/geometry.py) divides the bar or square into two halves. They have exactly the original outline, mass center and origin. This changes the forecast, while the physical scene stays the same.

**Adjust the size of the predicted push.** The split gave much better position predictions, but it understated how easily a square rotates. We used the dimensions of the one-box shapes to scale the predicted translation and angle. The [formula](protocol.md#controllers) uses an approximation to rotational inertia. We chose the constants after looking at practice errors. Forecasts are recomputed after every image.

**Leave enough time to reach the other side.** In the last three failures the agent kept backing away. The old release could consume three out of every five moves even if the finger was making progress around a stationary part. Two squares sat about 22 units away from target, just outside the 20-unit limit. The [spacing rule](../../../experiments/turns/patience.py) allows only one forced withdrawal per 15 commands for these single boxes. It solved the previously missed bar at move 55 and the squares at 70 and 45. The arm still chooses a command every move.

## Did motion estimates improve?

We replayed the same commands for all predictors from the same camera measurements on the original Orbit practice paths. The table compares each predicted next pose to the next image estimate, conditioning on observed motion above one board unit or 0.04 radian. These are tracking-based comparisons. Misestimated or ambiguously unwrapped angles can affect them. They do not use the ground-truth pose as a motion target.

| Object | Moving transitions | Forecast | Mean center error | Mean angle error |
|---|---:|---|---:|---:|
| Bar | 2,358 | Original | 8.43 | 4.65° |
| Bar | 2,358 | Split | 3.37 | 2.37° |
| Bar | 2,358 | Split and rescale | **3.08** | **2.18°** |
| Square | 3,827 | Original | 6.20 | 6.08° |
| Square | 3,827 | Split | 3.31 | 6.90° |
| Square | 3,827 | Split and rescale | **2.67** | **3.74°** |

The [diagnostic file](forecast.json) includes all 19,800 transitions per policy as well as the moving subset, results along the rescaled controller's own trajectories, and the slope of observed angular motion against predicted motion through the origin. On the original paths, the slope for the split square fell from 2.72 to 1.21 after rescaling. The remaining error is meaningful even though all practice tasks eventually succeeded with Space.

## What counts as a hit?

Every fifth move, both fingertip and object have to reach their joint position target and the object must be oriented correctly. There is no hold. The benchmark compares the stored angle over a full turn. A square that looks right after a 90° turn can still fail. On the original practice paths, ignoring equivalent turns would change the bar result from 75 to 79 and the square result from 88 to 100. We keep the benchmark's stricter grade everywhere below. The controller can try another rotation after it visually reaches one of them. It never receives feedback from the grade.

## All practice variants

The same 200 sources and model fit 0 appear in each row. These counts are for the separate source draw defined [here](../../../experiments/turns/segments.py), with the upstream simulator at its [pinned revision](https://github.com/ThomasWalker1/PAARBench/tree/0695d8e0649575ecc025a802a4ba0c9de0da4824). The study uses its own trained dynamics network and planner. The [adapter experiment](../adapter-protocol.md) keeps the upstream model and solver fixed.

| Method | Both by 25 / 200 | Bar by 100 / 100 | Square by 100 / 100 |
|---|---:|---:|---:|
| Orbit `rim` | 111 | 75 | 88 |
| Long-axis split | 129 | 92 | 92 |
| Short-axis split `across` | 134 | 93 | 92 |
| Second box wholly inside `interior` | 144 | 97 | 95 |
| Split and rescale `inertia` | 145 | 99 | 98 |
| Interior and rescale `centered` | **151** | 99 | 97 |
| Split, rescale translation only | 136 | 97 | 98 |
| Split, rescale rotation only | 147 | 97 | 98 |
| Rescale duplicated boxes | 119 | 84 | 87 |
| Space | 146 | **100** | **100** |
| Space with extra travel check `quiet` | 146 | **100** | **100** |
| Online motion adjustment `feedback` | 140 | 96 | 99 |
| Weaker prior `light` | 144 | 97 | 99 |
| Start adjustment at unit gain `neutral` | 143 | 94 | 97 |

Space was chosen for its 100-command performance and simpler rule among the two tied variants. At 25 it won 36 starts and lost one against Orbit. The best 25-command count came from a different variant. [Online adjustment](../../../experiments/turns/feedback.py) uses the previous prediction and the next image only. No model weights are updated during these experiments. Trying 14 variants on the same problems makes a fresh evaluation particularly important.

## Reproduce

From the repository root in the project environment, verify the compact records and download the data as needed. The row key includes the shape, source episode, offset, environment seed and group. Each trajectory also has the first successful checkpoint and hashes of the initial and goal images, all 100 observed images and all actions. The image contents stay with the upstream benchmark.

```bash
python -m experiments.turns.study verify
python -m experiments.turns.audit practice
python -m experiments.turns.audit reserve
python tools/artifacts.py fetch turns-practice turns-reserve orbit-models orbit-controls
python -m experiments.turns.audit reserve --root results/turns
python -m experiments.turns.audit practice --root results/turns
```

To run the simulator, follow [Orbit's environment setup](../orbit/README.md#reproduce). The simulator subprocess uses the separate upstream Python 3.9 environment under `research/PAARBench`. The main project environment runs the controller. The diagnostic replay uses a CPU for its forecasts, with the same Torch and simulator versions used to create the reference. It verifies that recorded commands reconstruct the archived image and outcome hashes. Small changes to CPU numerics may affect the last digits of the motion diagnostics.

```bash
(cd research/PAARBench && PYTHONPATH=../..:. .venv/bin/python -m experiments.turns.segments)
python -m experiments.turns.run rim split inertia space --replay
python -m experiments.turns.trace rim inertia
python -m experiments.turns.forecast
python -m experiments.turns.study run --root results/my-turns
python -m experiments.turns.study replay --root results/my-turns
```

All five reserve controllers receive the same opening and goal images and use 384 proposals of ten commands per decision. The [execution order](lock.json) and [primary comparison](protocol.md#inference) were fixed before the reserve started.
