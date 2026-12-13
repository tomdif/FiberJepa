# A square can look right and still fail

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
python tools/artifacts.py fetch turns-practice orbit-models orbit-controls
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

All five reserve controllers receive the same images and use 384 proposals of ten commands per decision. The [execution order](lock.json) and [primary comparison](protocol.md#inference) were fixed before the reserve started.
