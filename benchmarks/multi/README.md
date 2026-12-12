# Multi-object manipulation

[Reproduce the tables, run simulations and train from play](../../docs/manipulation.md) · [Download the trial data](../artifacts/README.md)

This series uses OGBench tasks with a 224 × 224 RGB view, a 19-dimensional arm reading and the XYZ coordinates of each target. It uses supervised state information from offline play to train perception and motion models. At inference the current cube positions must be estimated from the images. A task-specific planner orders moves, chooses grips and checks the result.

## Native simultaneous success

Each size has five tasks with 50 resets per task, repeated across seeds 0, 42 and 3072. The first three sizes use the corresponding [JEPA4R camera and horizon conventions](https://github.com/AIGeeksGroup/JEPA4R). Eight cubes use a separate RGB extension, a pulled-back camera and 1,500 actions. The [source summary](ogbench.json) provides task, fit and deadline breakdowns.

| Cubes | Action limit | Fiber | Static control | Mean actions, Fiber | Mean actions, static |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 500 | 750 / 750 | 750 / 750 | 194.64 | 201.09 |
| 3 | 1,000 | 750 / 750 | 750 / 750 | 290.27 | 308.51 |
| 4 | 1,000 | 750 / 750 | 750 / 750 | 398.70 | 436.70 |
| 8 | 1,500 | 749 / 750 | 749 / 750 | 784.24 | 855.17 |

A timeout costs the full budget. The two eight-cube failures occurred under different fits. Native success is the first simultaneous hit. A trajectory may hit that condition before withdrawing the gripper. Neither native success nor a low command count implies a production-ready grasp.

## What changes with just the images?

We removed the current arm readings and numeric goal coordinates for the two- and three-cube panels. The [visual observer](../../fiber/multi/blind.py) estimates the arm from the current RGB image and the target positions from the goal image. It learned the arm estimate from labeled states during offline play. This study tests what the system needs during execution. It still uses supervised training and a known camera configuration.

| Cubes | Training seed 0 | 42 | 3072 | Total | Mean commands |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 249 / 250 | 250 / 250 | 248 / 250 | 747 / 750 | 193.08 |
| 3 | 249 / 250 | 250 / 250 | 247 / 250 | 746 / 750 | 288.94 |

The [RGB breakdown](rgb.json) includes deadlines and task averages. All three two-cube timeouts recurred with three cubes at the same training and reset seeds. The fourth occurred only with three cubes. None of those seven timeouts registered a missed grasp. That observation alone does not identify the cause. The [trial archive](../artifacts/multi-runs.json) includes their action sequences.

| Training seed | Reset seed | Task | Reset index | Timed out with |
| ---: | ---: | ---: | ---: | --- |
| 0 | 970400032 | 4 | 32 | Two and three cubes |
| 3072 | 970100030 | 1 | 30 | Two and three cubes |
| 3072 | 970400028 | 4 | 28 | Two and three cubes |
| 3072 | 970300046 | 3 | 46 | Three cubes |

## Stronger controls on fresh eight-cube starts

The [matched comparison](paired.json) uses a new set of 250 starts. Initial state hashes and target coordinate hashes agree across systems and seeds. The [checker](../../scripts/check_paired.py) verifies these pairs, model identities, actions and call counts. For intervals we resample the 50 resets within each of the five tasks and keep all fits from a reset together.

| Response or training method | Solved | By 1,000 commands | Mean commands | Missed grasps |
| --- | ---: | ---: | ---: | ---: |
| Fiber | 750 | 722 | 783.79 | 360 |
| Fitted affine response | 750 | 724 | 781.04 | 319 |
| Static gain | 750 | 690 | 851.93 | 323 |
| Motion model trained without direct embedding agreement | 750 | 719 | 783.65 | 355 |

The fitted affine response used 2.76 fewer commands on average than Fiber, with a paired 95% interval from 0.50 to 5.16. It includes velocity and previous commands. The motion-only training control was also competitive. These results limit the claim that nonlinear prediction or direct embedding agreement is necessary here. A grasp can miss more than once on a successful trial.

## Simulated fixture

The [fixture](../../scripts/fixture.py) requires a completion declaration, withdrawal and settling. The grader checks every cube over the final ten of 20 quiet commands. This is a custom application test in simulation. It tests predefined perturbations with fixed camera geometry.

The first four-cube development controller passed only 2 of 25 trials with all disturbances present. We changed visual registration, delay compensation and stopping tolerance. The eight-cube version also uses a precision correction. The [full record](fixture.json) preserves development and confirmation separately.

| Confirmation condition | Four cubes, Fiber / static | Eight cubes, Fiber / static |
| --- | ---: | ---: |
| Clean | 100 / 100 | 100 / 100 |
| Image shift | 100 / 100 | Unmeasured |
| Color shift | 100 / 100 | Unmeasured |
| One-step command delay | 100 / 100 | Unmeasured |
| Combined | 100 / 100 | 100 / 98 |

Each cell gives two counts out of 100. For each size the same 100 fresh starts recur across conditions, with one trained seed, 42. The two eight-cube failures in the static controller occurred under the combined condition. Real hardware, new cameras and arbitrary perturbations are outside this test.
