# Fiber-JEPA Unified

A single 3,588,993-parameter controller proposes ways to reach an image goal. It learns useful detours from past motion and checks new images after each block of five commands. One file holds the image encoder, global and local forecasts, contact model, path distribution and 1,464 additional calibration values. All simulations use the same controller with no task selector.

[Code](../../fiber/unified.py) · [Example](../../examples/unified.py) · [Download three independent fits](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-proposals.zip) · [SHA-256 manifest](../artifacts/shared-proposals.json) · [How it works](routes/README.md) · [Previous Shared policy](policy.md)

## Try a frame pair

From a source checkout, install the controller and download the archive once. The example needs two included practice images. There is no simulator dependency for planning.

```bash
python -m pip install -e ".[unified]"
python tools/artifacts.py fetch shared-proposals
python examples/unified.py
```

```python
import cv2
import torch
from fiber.unified import Session, controller

torch.set_num_threads(2)
model = controller("models/shared/prior_0.pt")
pair = "benchmarks/shared/arrangements/"
current = cv2.cvtColor(cv2.imread(pair + "first.png"), cv2.COLOR_BGR2RGB)
goal = cv2.cvtColor(cv2.imread(pair + "last.png"), cv2.COLOR_BGR2RGB)
episode = Session(model, goal, actuators=2)
commands = episode.advance(current)
assert commands.shape == (5, 2)
```

Execute one block in the simulator. Then call `episode.advance(new_rgb)`. Pass `executed=actual_block` if a different block was applied. At reset create a new session with zero history by default. The controller accepts RGB uint8 arrays and one to five normalized actuator coordinates. Its tested tasks use two or five. The current and desired view must share the same camera and action convention. The simulated actuator interface provides no physical safety guarantees.

Use `device="cuda"` for GPU inference. The optional `accelerate=True` captures CUDA graphs on first use. Only one request may use a captured instance at a time. Graphs cover the first 50 commands. Longer attempts use the same unmodified eager planner with their full history.

## When images arrive every ten moves

Use the same file with `python examples/unified.py --interval 10` or import `Session` and `controller` from `fiber.sparse`. The session executes one planned block and estimates the intermediate representation. It assumes all ten requested actions are applied. See the [complete comparison and costs](interval/README.md). The default five-command controller is more reliable on the long pushes.

## Why retry

A short straight movement often places the fingertip near the target while leaving the block at the wrong angle. The [development experiments](routes/README.md) isolate three contributions.

* **Visible routes.** Infer which regions the controlled object can cross. A shortest-path search can point toward a doorway when moving straight would run into a wall.
* **Alternative contacts.** Predict variations of the same net command from both images and recent controls. A shared scoring function compares 641 paths per decision, including four rounds of refinement. The new learned proposals occupy 64 existing slots in the initial population.
* **More time to turn.** Try two 25-command plans with feedback every five commands. If still running, use 40-command plans with broader variation at each new cycle. The planner uses elapsed commands. It never sees the episode deadline.

The new path model uses 18,000 additional training updates on 10–75-command windows from the original eligible training episodes. Contact reliability gives the PushT demonstrations much more influence on this part of the model. The route search, candidate budgets and retry clock are programmed. The change is to the complete control system. It provides no isolated comparison of self-supervised objectives.

### Selection on development data

The same 128 long PushT cases were used for each of three independently trained fits. The goal is 75 recorded commands away. Each controller receives up to 90 simulator commands. These are paired development attempts, with a common RTX PRO 6000 and identical feedback cadence.

| Controller | By 25 | By 50 | By 75 | By 90 | Capped mean commands |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared, 225 candidates | 152 | 206 | 235 | 235 | 56.97 |
| 641 candidates without learned proposals | 193 | 273 | 313 | 313 | 46.66 |
| Learned proposals, 25-command cycles | 270 | 338 | 365 | 365 | 35.28 |
| Unified, longer retry after 50 | 270 | 338 | 339 | **374** | 36.18 |

After comparing nine retry settings on fit 0, we repeated the two leading options and the unchanged control on fits 42 and 3072. We picked `widen` by final success. It solved 125, 124 and 125. The alternative `turn` solved 125, 125 and 123. This one-attempt difference is weak evidence for preferring one retry over the other.

Against the unchanged 25-command cycle, eleven attempts recovered and two regressed. All 384 retained identical commands through success or command 50, whichever came first. The wider retry costs about one extra command on average with failures charged the full 90. **Ending at 75 would favor the shorter cycle.** Every attempt and deadline remains available.

[All 1,920 attempts](routes/retry.csv) · [Every setting](routes/retry.json) · [Prefix comparison](routes/prefix.json) · [Full action traces](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-retry.zip) · [Manifest](../artifacts/shared-retry.json)

```bash
python tools/artifacts.py fetch shared-proposals shared-retry
python -m experiments.shared.exploration proposals --raw results/shared
python -m experiments.shared.exploration retry --raw results/shared
python -m experiments.shared.retry_audit
```

The controller is fixed here before its own held evaluations. The earlier [Shared comparison](confirmation/protocol.md) uses its original model, prespecified rules and analysis throughout.
