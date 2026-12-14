# Compare several plans from one observation

The [motor extension](motor.md) shares the current scene across alternative futures. Each predicted step includes the motion caused by earlier commands. The example asks what happens when we change their order while preserving their sum, multiset and final command.

## Try both pairs on CPU

[One 19.5 MB download](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-motor.zip) · [Checksums](../artifacts/multimodal-motor.json) · [Example input](../../examples/trajectory.json) · [Python](../../fiberjepa/instruments.py) · [Base model](../../fiberjepa/kinematics.py) · [CLI](../../fiberjepa/trajectory.py) · [Tests](../../tests/test_trajectory_cli.py)

```bash
python -m pip install -e .
python tools/artifacts.py fetch multimodal-motor
fiber-jepa trajectory examples/trajectory.json --last
```

Remove `--last` to get all eight states for each plan. Add `--embedding` for the predicted final state code. The code is trained on eight-step targets. Shorter plans have physical supervision at their endpoints but no direct embedding supervision at that length. The file includes the exact [thirteen-source predictor](thirteen.md), its calibration and 245,536 additional parameters. The full count is **5,244,250**. Use `fiber-jepa predict` with the original checkpoint for the general sensor query interface.

## What the numbers mean

Imagine pressing a moving pad against a cart on a rail. The pad slides along it. A command can press harder or move faster. The sequence determines whether a horizontal motion occurs while the two surfaces are in contact. In the returned state the coordinates are pad position, compression and cart position, all in metres. Negative compression means separation. For readability the table shows the final **cart position in millimetres**.

| Example | Plan | Model | Simulation |
| --- | --- | ---: | ---: |
| Seed 713 | A | 5.43 | 6.21 |
| Seed 713 | B | 5.55 | 6.21 |
| Seed 714 | A | 67.44 | 74.96 |
| Seed 714 | B | 42.22 | 45.79 |

On the first pair the simulation gives a tie. The model predicts a 0.12 mm difference. On the second it predicts that A will move the cart 25.22 mm farther. The measured difference is 29.17 mm. The horizontal pad position is the same for A and B in each simulated pair. We chose consecutive examples with and without an observable ordering effect for explanation. See the [generator](../../experiments/multimodal/shear.py) and the [held-out comparison plan](motor.md#fixed-comparisons).

## Use a different observation

Give one JSON object or a list of independent objects. Each object has the following fields.

| Field | Contents |
| --- | --- |
| `calibration` | Measurement convention from the table below. Selects units and dimensions only. |
| `state` | Current readings in native units. Use `null` for a missing scalar. Missing output coordinates are also `null`. |
| `previous` | Two preceding commands, oldest first. Use zero commands only if that is the appropriate reset convention. |
| `plans` | One or more candidates. Each contains one to eight commands. Use equal lengths within a scene. |
| `touch` | Current contact or force channels in the original units. If omitted, the [layout-aware fallback](instruments.md) preserves the channel count and uses the training mean for motion. The output marks this as `missing_training_mean`. |
| `frame` | Optional local image path relative to the JSON file. With `pip install -e '.[unified]'`, the image is resized to 64 × 64 RGB. |

| Calibration | State channels | Command channels | Touch channels |
| --- | ---: | ---: | ---: |
| `pusht` | 4 | 2 | — |
| `tworoom` | 2 | 2 | — |
| `reacher` | 6 | 2 | — |
| `cube` | 12 | 5 | 1 |
| `libero` | 8 | 7 | — |
| `cria` | 8 | 8 | 6 |
| `shear` | 3 | 2 | 2 |

Refer to [training conventions](data.md#observation-rules) before supplying other sensor files. A cube state contains wrist XYZ, wrist yaw, gripper opening, gripper velocity and six joint angles. Action scales and time periods differ by source. The model does not translate arbitrary device coordinates to these units. It does not choose or execute a command.

## Python

```python
import json
from pathlib import Path
import torch
from fiberjepa import trajectory
from fiberjepa.instruments import load_system

system = load_system(trajectory.DEFAULT, sha256=trajectory.SHA256)
row = json.loads(Path("examples/trajectory.json").read_text())[1]
result = trajectory.compare(system, row, last=True)

# Batched tensor interface for training-schema inputs in native units
with torch.inference_mode():
    plan = torch.tensor(row["plans"])
    n = len(plan)
    output = system(
        "shear",
        torch.tensor([row["state"]] * n),
        torch.tensor([row["previous"]] * n),
        plan,
        touch=torch.tensor([row["touch"]] * n),
    )
    print(output.state[:, -1, 2] * 1000)
```

For other sensor requests the original predictor is available as `system.world`. Supply a boolean `visible` mask when passing partial sensor tensors and read the corresponding mask from `output.visible`. The tensor interface sets unobserved output coordinates to zero. The [stepwise API](../../fiberjepa/motor_stream.py) returns independent recurrent states for branching. Its changes are **standardized**, before conversion back to physical units. See the [packing study](../packing/kinetic.md) for an example with intermittent observations.
