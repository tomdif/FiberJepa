# Reaching the cube sooner

**On 100 reserved pickup tasks, all three fits of the retimed controller succeeded within 15 commands.** With the original timing, just one of 300 attempts did. The released H-JEPA L4 solver succeeded 139 times by 15 and the flat LeWM solver succeeded 33 times. The published deadline is 30. These are local comparisons on a new set of tasks sampled using the same pickup rule.

[Design and decision criteria](protocol.md) · [Frozen inputs](lock.json) · [All first hits](first.csv) · [Per-fit results](summary.json) · [Every action](https://github.com/tomdif/FiberJepa/releases/download/research-v1/stride.zip) · [Checksums](../../artifacts/stride.json)

## The intervention

We kept the same 2,655,791-parameter single-cube model. A new [timing rule](../../../experiments/stride/phase.py) compresses a 20-move prediction into a five-move approach and six-move lift. It strengthens the gripper command by a factor of 1.8 within actuator bounds. The first ten commands are executed before a new image arrives. Later decisions adjust the horizon. Each controller starts from RGB with no dataset history.

The score records the first time the center of the cube comes within 4 cm of the goal. No release, orientation or sustained hold is required. This test measures a narrow pickup skill. It does not establish a physical robot's accuracy on other manipulations.

## Reserved pickups

Every row has 100 tasks and three fits or solver seeds. The final column charges 30 for each failure. The two reference rows use the original solvers and checkpoints. Training, search and compute differ by system.

| Rule | By 10 | By 15 | By 20 | By 25 | By 30 | Mean commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0 | 1 | 72 | 284 | 299 | 22.11 |
| Horizon only, count3 | 0 | 2 | 295 | 295 | 295 | 18.41 |
| Two phases, no gripper boost | 127 | 227 | 245 | 245 | 245 | 14.62 |
| **Chosen timing, clasp5** | **259** | **300** | **300** | **300** | **300** | **9.76** |
| Shorter approach and pause, dwell4 | 261 | 298 | 300 | 300 | 300 | 9.64 |
| Same model, remove endpoint corrections | 259 | 300 | 300 | 300 | 300 | 9.76 |
| Retrain without tracking losses, no corrections | 247 | 300 | 300 | 300 | 300 | 10.05 |
| Inverse control without alignment or tracking losses | 247 | 300 | 300 | 300 | 300 | 10.08 |
| Feed current image in place of goal | 0 | 0 | 0 | 0 | 0 | 30.00 |
| Repeat a fixed plan estimated on development tasks | 180 | 270 | 270 | 270 | 270 | 11.99 |
| H-JEPA L4 | 0 | 139 | 150 | 154 | 154 | 22.23 |
| LeWM | 4 | 33 | 76 | 79 | 79 | 26.33 |

The strongest explanation is timing and a predictable type of task. A fixed motion solves **90%** by 15. The simple retrained inverse model reaches **100%** by 15 too. The full model has a smaller advantage under the ten-command limit. Removing its endpoint corrections leaves the same totals. Supplying the same image twice eliminates success. That control shows the policy responds to the goal, while the strong fixed plan shows how much the task structure alone affords.

## Five comparisons declared before scoring

Entries are clasp5 minus the named control in percentage points. We averaged the three attempts for each task, then resampled the same 100 whole source episodes across methods 50,000 times. The intervals are 99% percentile intervals, conditional on the fitted models. Each lower bound had to exceed its stated threshold.

| Comparator | Deadline | Difference | 99% interval | Threshold |
| --- | ---: | ---: | ---: | ---: |
| Original | 15 | +99.67 | +98.67 to +100.00 | +20 |
| H-JEPA L4 | 15 | +53.67 | +46.00 to +61.33 | 0 |
| Fixed plan | 10 | +26.33 | +15.67 to +38.00 | 0 |
| Inverse | 10 | +4.00 | +0.33 to +8.67 | 0 |
| Original | 30 | +0.33 | 0.00 to +1.33 | −5 |

**All five comparisons passed.** There were zero episodes in which any previously successful fit lost its success by 30. The one-sided 99% exact upper bound on that loss rate was 4.50%, just inside the 5% threshold. Zero observed losses in 100 cases still allows a nonzero population loss rate.

## Previously published tasks

We reran every Fiber setting on the 50 familiar tasks and retained the [published local solver runs](../README.md). These are regression checks. We knew the original scores before designing the experiment.

| Controller | By 10 | By 15 | By 30 |
| --- | ---: | ---: | ---: |
| Original | 0 | 4 | 150 |
| Chosen timing | 141 | 150 | 150 |
| Inverse | 136 | 150 | 150 |
| Fixed plan | 107 | 132 | 132 |
| H-JEPA L4 | 0 | 79 | 82 |
| LeWM | 6 | 18 | 38 |

One original first-hit time changed from 27 to 28 on case 20, fit 0. The final grade stayed the same. The [development checks](development.json) also include two independent replays of the chosen rule. They agree on every first hit. Ten command components on two cases differ by less than 0.000083. These differences limit claims of bitwise reproducibility.

## Audit

```bash
python -m experiments.stride.report
python tools/artifacts.py fetch stride
python -m experiments.stride.report --root results/stride
```

The first command checks the registration, source and input hashes, outcome rows and complete analysis. The raw replay check also validates result digests and trajectory records. See the [protocol](protocol.md) for the development panel, exact solver settings, data sources and interpretation limits.
