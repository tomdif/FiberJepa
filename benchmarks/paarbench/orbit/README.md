# Fiber-JEPA Orbit

The puzzle is to move a shape and a circular fingertip to their target positions, with the shape facing the right way. Some targets have several visually identical solutions. A square rotated 90° looks the same. The [PAARBench grader](https://github.com/ThomasWalker1/PAARBench/blob/0695d8e0649575ecc025a802a4ba0c9de0da4824/env/pusht/pusht_wrapper.py) can still tell the difference.

Orbit tries a likely orientation first. When an image suggests that both the object and fingertip have arrived, the planner can try the next equivalent orientation. It uses the same 100-command budget and receives no success feedback. The grader checks every five moves and counts the first hit. This strategy is specific to tasks that credit a transient hit. It would be inappropriate to disturb a placed object in a task that requires it to stay there.

[Registered comparison](protocol.md) · [Code and model digests](lock.json) · [Controller](../../../fiber/orbit/) · [Training](../../../experiments/orbit/fit.py) · [Orbit weights](https://github.com/tomdif/FiberJepa/releases/download/research-v1/orbit-models.zip) · [Control weights](https://github.com/tomdif/FiberJepa/releases/download/research-v1/orbit-controls.zip)

## What the model learns

**Perception.** The [tracker](../../../fiber/orbit/vision.py) measures the center and complex moments of the gray pixels in two RGB images. It uses the second, third and fourth harmonics to match one of seven known silhouettes. It follows rotations over time, using the predicted effect of the last command to resolve ambiguities. The colored fingertip is tracked separately. The outline catalogue and conventions are taken from the public simulator. No instance identifier, object state or target trajectory is supplied at test time.

**Action response.** Four fitted coefficients predict fingertip displacement and velocity from the command and incoming velocity. The fitted one-axis displacement is approximately 0.29567 times the relative command in board units plus 0.02993 times the incoming velocity. Inverting that map gives commands for several approach curves ending at the same waypoint. Saturation can change these paths. The planner predicts the result of the actual bounded commands.

**Contact prediction.** The model represents the surface around a possible contact in a frame that points from object center to fingertip. It predicts translation, rotation and a 24-dimensional embedding of the next contact state. The target encoder is an exponential moving average of the online encoder. We train with the motion error, the embedding error and variance and covariance penalties. There are **47,011 learned neural parameters** plus the four regression coefficients. Training uses ground-truth poses from the optional training data. The input to the neural model at deployment is derived from RGB. This is a hybrid geometric and learned system.

**Search.** Each command uses 192 proposed sequences, then 192 refinements. Each forecasts ten steps. The objective can shift between precise object placement and bringing the fingertip back. If a push stalls in a concavity the controller tries moving away before reapproaching. It checks the full outline against the walls. All attempts use the same budget, including any motions to visit another plausible angle.

## Training and validation

The [loader](../../../experiments/orbit/data.py) checks the hashes of the five upstream training files. Of 7,200 training episodes, we hold out every tenth episode starting at index 0. The 6,480 remaining episodes yield 798,989 adjacent transitions. We reflect training transitions across the local approach axis. The held-out set contains 89,288 transitions, including 46,005 with object-center displacement above 0.2 board units. Training uses T, L, Z and +. The simulator's coordinate conventions are known for every outline.

Both models use 20,000 updates of 2,048 examples. The control sets only the coefficient on future embedding error to zero. The table shows mean one-step errors on **moving validation transitions**, conditional on the measured state and command. Angular errors are in degrees. The two models have very similar one-step errors. A comparison of long-horizon control requires separate evidence.

| Seed | Orbit position | Control position | Orbit angle | Control angle |
| --- | ---: | ---: | ---: | ---: |
| 0 | 1.318 | 1.320 | 0.764 | 0.764 |
| 42 | 1.333 | 1.330 | 0.771 | 0.771 |
| 3072 | 1.328 | 1.331 | 0.773 | 0.770 |

The [training history](models.json) and [control history](controls.json) include complete validation errors, 95th percentiles for moving examples, fitted coefficients and source hashes. No checkpoint was selected by test success.

## Development

The final controller reached **199 / 200** on the four regular selection cohorts at seed 0. We inspected these examples while making changes. They are development results on familiar shapes. The separate [test protocol](protocol.md) specifies three fitting seeds, the same cases as [Covered](../README.md#frozen-controller), and controls for symmetry and the embedding loss.

| Version | T | L | Z | + | By 25 | By 100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial controller | 49 | 49 | 50 | 47 | 185 | 195 |
| Alternate object and hand subgoals | 50 | 49 | 50 | 47 | 187 | 196 |
| Also back away from a stall | 50 | 50 | 50 | 47 | 187 | 197 |
| Also predict angle before unwrapping | 50 | 50 | 50 | 47 | 187 | 197 |
| Also score outline clearance and use a contact-based rotation order | 50 | 49 | 50 | 50 | 186 | 199 |

The initial controller could leave a goal just beyond reach, even while repeatedly returning the fingertip to its target. In two missed + trials it lost track of a fast turn. We inspected the measured and true angles after the run. Predicting the turn prior to unwrapping changed trajectories but did not increase the aggregate count over the preceding version. A center-only edge penalty allowed a protruding arm to leave the board. The final changes helped + and cost one L case. They were introduced together, so the totals cannot separate their contributions.

The [pilot archive](https://github.com/tomdif/FiberJepa/releases/download/research-v1/orbit-pilots.zip) contains the five full development runs and two smaller integration checks on eight of the same draws per shape. The integration checks scored 30 / 32 and 31 / 32. There are 1,064 scored trajectories over 200 unique scheduled starts. See [every first hit and digest](development.csv) and [curves by shape](development.json).

## Reproduce

Use the project environment with the development dependencies. The simulator runs in the separate Python 3.9 environment described in the [PAARBench setup](../README.md#verify-the-results). The controller used Python 3.12.3, PyTorch 2.8.0 with CUDA 12.8, OpenCV 4.13.0.92 and NumPy 2.2.6 on a shared A100. It has its own predictor, full-rate image observation stream and optimizer. Use the [adapter study](../adapter-protocol.md) for fixed upstream solver comparisons.

```bash
python -m experiments.orbit.study check
python -m experiments.orbit.audit development
python tools/artifacts.py fetch orbit-models orbit-controls orbit-pilots
python -m experiments.orbit.checkpoints
python -m experiments.orbit.checkpoints --control
python -m experiments.orbit.audit development --root results/orbit
python -m experiments.orbit.evaluate dev --tag rim --replay
```

Train separately with access to the optional training release. See the [upstream data tool](https://github.com/ThomasWalker1/PAARBench/blob/0695d8e0649575ecc025a802a4ba0c9de0da4824/scripts/download_data.py) for its requirements. For the registered evaluation, fetch the published weights above and run the last command in a fresh directory. Archive paths are relative to the project root.

```bash
for fit in 0 42 3072
do
  python -m experiments.orbit.fit --seed "$fit" --out runs/new-orbit
  python -m experiments.orbit.fit --seed "$fit" --motion-only --out runs/new-orbit
done
python -m experiments.orbit.study run --root results/my-orbit
```

The environment process checks every action replay immediately. If an existing cell is found, it verifies the stored actions again. Commands are float32. Numerical differences across GPU generations or simulator versions can change a trajectory. No external rankings or physical robot results are claimed.
