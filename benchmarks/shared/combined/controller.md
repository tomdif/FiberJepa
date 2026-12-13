# Unified with online response calibration

The controller starts a trial with two RGB images and a requested number of actuators. It receives a new image after every five or ten commands. One file contains the same 3,588,993 learned parameters and 1,464 calibration values for all tasks and both camera rates. The network size matches [earlier Unified](../unified.md). Training examples and planning work differ.

[Controller](../../../fiber/combined.py) · [Runnable example](../../../examples/unified.py) · [Weight archive](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-hindsight.zip) · [Hashes](../../artifacts/unified-hindsight.json) · [Independent evaluation design](protocol.md) · [Timing measurements](../../performance/combined/README.md)

## Try it without a simulator

Run in a source checkout. The example reads two practice images, plans the first block on CPU and prints the requested controls.

```bash
python -m pip install -e ".[unified]"
python tools/artifacts.py fetch unified-hindsight
python examples/unified.py --combined
python examples/unified.py --combined --interval 10
```

The default weights for `--combined` are `models/hindsight/hindsight_0.pt`. The other two fits use suffixes `42` and `3072`. They are training repeats. Load one at a time. The archive also includes three `rebalanced` weights for a research control. Leave off `--combined` to use the [original model](../unified.md) and its own weights.

```python
import cv2
import torch
from fiber.combined import Session, controller

torch.set_num_threads(2)
policy = controller("models/hindsight/hindsight_0.pt", interval=5)
folder = "benchmarks/shared/arrangements/"
current = cv2.cvtColor(cv2.imread(folder + "first.png"), cv2.COLOR_BGR2RGB)
goal = cv2.cvtColor(cv2.imread(folder + "last.png"), cv2.COLOR_BGR2RGB)

stream = Session(policy, goal, actuators=2)
commands = stream.advance(current)
assert commands.shape == (5, 2)
```

Use a new session for each reset. Apply the whole block in order, then pass the new RGB frame to `stream.advance`. If execution is interrupted, reset the session. Each stream tracks what it requested. It never receives true motor feedback. Provide matching 224 × 224 RGB uint8 images with the same camera and action convention as training. Tested widths are two and five. The interface returns bounded float32 arrays, with one row per move. These are simulator requests. Physical machines need separate state, control and safety validation.

## Why change the planner?

Suppose the fingertip has to push the T through half a turn and return near its starting point. The direct change in fingertip position is almost zero. A straight line cannot do the job. Many different command sequences can have the same estimated final effect on the fingertip. Fiber searches among them for a path that achieves the *other* change in the picture.

1. **Offer plausible turns.** Train the path proposal component on demonstrations plus [131,072 additional simulated outcomes](../hindsight/README.md). It sees which goal image each example actually produced, including accidental collisions. It does not receive a success label.
2. **Make curved approaches available.** Of the 129 initial candidates, keep the 64 learned paths. Replace 32 of the remaining options with [curves](../curves/README.md) that move with the estimated center and angle of a region in the image.
3. **Check small mistakes.** Penalize plans that would [leave the image](../turn_return/README.md). Refine the initial paths with three rounds of 128 changes. Use the remaining 128 forecasts to [recheck 16 finalists under eight small changes](../uncertainty/README.md) in estimated pose. The total is 641 forecasts per decision. Some represent different predictions of the same command sequence. The [practice comparison](../secants/README.md) kept the existing refinement direction.
4. **Correct outgoing requests.** Compare predicted motion with the motion visible in the next frame. Estimate a regularized two-by-two correction, discount old observations and reduce the effect of uncertain measurements. [Apply the correction](../../../fiber/response.py) to new requests in the directions the model can observe. The initial decision has no evidence for a correction. The model never receives the true transformation.
5. **Match the camera.** At five moves per image use the existing wider retry. At ten, predict the intermediate state and use the [fixed schedule](../../../fiber/spans.py) `long25`. Its first 25-command attempt includes a final five-command plan padded with five zero requests before another 60 commands. Within each rate, all tasks use the same schedule.

The estimator assumes that recent movement is informative about the next command. Occlusion, clipping, abrupt reversals and poor visual tracking can invalidate that assumption. A missed object can also look like a control error. See the [separate input study](../response/protocol.md) for checks of this mechanism. The controller uses learned components and programmed search. It has access to the actuator width, camera interval and visual appearance, all of which can carry information about a task.

## GPU execution

Use `device="cuda"` and optionally `accelerate=True` in `controller`. Captured graphs require serial batch-one use. First use includes graph creation. The image-based estimate remains outside the graph. The five-command mode switches to eager search for its longer retry.

A [smoke test](acceleration.json) compared ordinary execution and CUDA graphs over two 210-command sequences on an RTX PRO 6000. The 42 and 21 calls matched exactly. Inputs are prearranged shifts of practice frames. This checks command equality on those streams, separate from both simulation performance and a timing measurement.

```bash
python -m experiments.shared.combined_stream ordinary
```

For a camera, simulator or robot with a different control convention, these tests alone cannot establish accuracy, safe behavior or real-time operation.
