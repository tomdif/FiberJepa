# Fiber-JEPA Unified v2

**The robot can end up with its hand in the right place and still leave the object facing the wrong way.** The central idea in Fiber is to search several ways of making nearly the same free-space movement and use a learned prediction of the interaction to tell them apart. [Watch an earlier example](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-paths.mp4) · [Inspect the measured paths](../../illustration/README.md) · [What other JEPAs do](../../../docs/differences.md).

## What is learned

One file contains 3,588,993 learned parameters plus 1,464 calibration values. One fit applies to all five simulated tasks. The three fits are separate training repetitions. The controller starts with two RGB images and a blank command history. A fixed interval of five or ten commands specifies when another real image will be available. The model also knows the number of actuators. It has no task-name input. Appearance, actuator count and camera rate can still convey information about a task.

1. **Choose an endpoint.** Inverse dynamics proposes a sequence toward the goal image. A local response model estimates how requests move the directly controlled image feature. For a sufficiently simple response, the total request along each axis largely determines its final position. The endpoint does not specify which side of a block to touch.
2. **Choose how to get there.** The policy creates different approaches to contact, including 64 proposals from a learned conditional distribution. The [projection](../../../fiber/shared/planner.py) finds bounded commands close to each proposal with the same per-axis sum as the base path. This defines the working approximation to a fiber. It is a constraint on trial commands, with no guarantee that contact, delay or saturation preserves the physical endpoint.
3. **Predict the interaction.** Global visual features and local measurements of moving regions predict the effect of each sequence. The [local predictor](../../../fiber/shared/interaction.py) uses motion in the object's estimated coordinate frame. The [score](../../../fiber/placement.py) uses the predicted placement and rotation along a path as well as effort and global visual agreement. The controller does not have to render future images.
4. **Act, measure and revise.** Execute only the next block. Estimate how actual motion differs from expected motion from successive images and the previous requests. Update a two-dimensional correction in the observed directions. At a ten-command interval, predict a hidden midpoint and wait for the next real observation. Reset memory for a new episode.

The planner also has programmed components. It includes visible free-space routing, curved contact proposals, a retry schedule, action bounds, the way scores are combined and pose checks. Of 641 forecasts, 128 check small variations of 16 finalists. Equal counts across variants do not guarantee equal runtime. Exact projection, local scoring and contact-informed proposals can be tested separately.

## What changed from Combined

| Component | Difference | Prior evidence |
| --- | --- | --- |
| Contact model | Continue 4,096 updates of 102,500 local parameters with intermediate images of existing training pushes, restarting from observations every five moves | [Fixed-path and controller experiments](../rollout/README.md) |
| Path proposals | Train with motion leading into a suffix and query the current planning duration in half of the learned slots | [Continuation experiment](../continuation/README.md) |
| Response calibration | Apply the estimator selected on ordinary, rotated, unequal-gain and gradually changing practice runs | [Decision rule](../adaptation/design.md) |
| Camera | Reuse the [earlier visible-edge detector](../../../fiber/contour/board.py) on a fixed goal and resample only if a transformed square is detected | [Camera pilot](../outlines/pilot.json) |

The two training changes affect disjoint tensors from the same parent. [Assembly](../../../experiments/shared/v2_fit.py) checks every retained tensor, every changed block, seed, parent file and training record. The 80,096 training updates per fit include the 18,000 proposal steps and the local continuation. This accounting describes the trainable components in one chosen model. The research effort also includes other fits, precomputed training features and search over alternatives.

## Run from two RGB images

[Download all three fits](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-v2-models.zip) · [Archive hashes](../../artifacts/unified-v2-models.json) · [Training records](fits.json) · [Controller](../../../fiber/unified_v2.py) · [Example](../../../examples/unified.py)

The [practice comparison](../adaptation/README.md) chose `discount`. Every file includes this setting, the local predictor trained with intermediate images and the duration-aware path proposals. Run the following from the repository root. The two examples use the same file and two included RGB images.

```bash
python -m pip install -e ".[unified]"
python tools/artifacts.py fetch unified-v2-models
python examples/unified.py --v2
python examples/unified.py --v2 --interval 10
```

Use one loaded policy and start a new session for each independent goal. The session holds the registration map, planning history and motor response estimate. For input use RGB arrays with dtype `uint8` and shape `(224, 224, 3)`. Specify the number of actuators in the simulated environment.

```python
from fiber.unified_v2 import Session, controller

model = controller("models/unified-v2/unified_v2_0.pt", interval=5)
episode = Session(model, goal_rgb, actuators=2)
commands = episode.advance(current_rgb)
assert commands.shape == (5, 2)
```

Apply the whole block in the simulator before supplying the next observation to `episode.advance`. Discard the session after a reset. The command scale presumes the simulator's action convention. Physical hardware needs separate safety and control validation.

| Fit | File | SHA-256 |
| ---: | --- | --- |
| 0 | `unified_v2_0.pt` | `27c7e22a6b5bf2028c35b626f5327f78ec0a6dfb1e4f8751337041c982456cae` |
| 42 | `unified_v2_42.pt` | `326b8c42fe8061b70bbbaa668762d38dba58eb65efd08c9cd9ed110153939822` |
| 3072 | `unified_v2_3072.pt` | `2b8677c7ee260f44b9e6b3d3f8519542f5dce118f9d85e6a4c2ef818ad3de827` |

## Checking the mechanism

For an example with no moving objects, two different ways of reaching the same location might be equally good. Place an object along the way and a push from its side can turn it, while a push through the middle can slide it. The controller scores both possibilities before acting. It can still choose incorrectly when a contact forecast or the estimated motion is wrong.

We [instrumented every scoring call](../../../experiments/shared/v2_check.py) for 90 commands on practice images. A discrepancy counts when the sum along an axis differs from the reference path by more than 0.0001 in command units. The clipping control enforces individual motor limits only. These are diagnostics of the operation, with no task grades.

| Commands per image | Forecasts in each run | Discrepancies with projection | Discrepancies with clipping only |
| ---: | ---: | ---: | ---: |
| 5 | 11,538 | 0 | 7,954 |
| 10 | 5,769 | 0 | 2,734 |

[Measured totals](projection.json) include checks that the camera correction passes the native stream through unchanged and changes the requests for a tilted view. The test of whether enforcing the command sum actually improves success is [separately specified](../outlines/protocol.md).

## What needs to be tested

* [New outlines and changed views](../outlines/README.md) isolate training, path construction, projection, scoring and registration. Four additional domains check for regressions.
* [Unexpected changes to motor response](../reversal/README.md) compare normal operation and recovery from an identical history.

The joint checkpoint is selected exclusively from practice data. Favorable results from one component do not establish the performance of the combination. In particular, the path training experiment showed a mixed effect at the slower observation rate. A high simulator score would still leave camera clutter, occlusion, hardware timing, safety and physical contact unverified.

## Secondary turn comparison

On the [256 reference cases](../turn_return/README.md#matched-reference-starts) and observation schedule, this policy solved **735/768** attempts by command 90 and 621 by command 25. Each case was evaluated with three fits. These are descriptive repeats. The original paired comparison used Late with last look. [Full breakdown](secondary.json) · [Regression protocol](regression.md)
