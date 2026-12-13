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

## What needs to be tested

* [New outlines and changed views](../outlines/protocol.md) isolate training, path construction, projection, scoring and registration. Four additional domains check for regressions.
* [Unexpected changes to motor response](../reversal/protocol.md) compare normal operation and recovery from an identical history.

The joint checkpoint is selected exclusively from practice data. Favorable results from one component do not establish the performance of the combination. In particular, the path training experiment showed a mixed effect at the slower observation rate. A high simulator score would still leave camera clutter, occlusion, hardware timing, safety and physical contact unverified.
