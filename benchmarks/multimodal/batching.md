# One call for different kinds of observations

A speech clip asks for a word. A six-axis motion sensor asks for a forecast. A robot with a wrist camera asks what it would measure under a proposed plan. The [batch interface](../../fiber/multimodal/batching.py) puts those questions into **one encoder pass and one decoder pass**. It restores the order and length of each row's requested outputs. There is no model switch.

This short example uses synthetic observations in normalized units and random parameters. It illustrates the interface only.

```python
import torch
from fiber.multimodal import Config, FiberJEPA, Query, Signal, SpeechFeatures, predict_batch

net = FiberJEPA(Config(motion=True, stereo=True, response=True)).eval()
clip = SpeechFeatures()(torch.zeros(1, 16000))
motion = torch.randn(1, 64, 6)
picture = torch.zeros(1, 64, 64, 3, dtype=torch.uint8)
robot = {"wrist": Signal.now(picture), "state": Signal(torch.randn(1, 3, 8))}
plan = torch.randn(1, 8, 7)
with torch.inference_mode():
    word, sensor, arm = predict_batch(net, [
        Query({"audio": Signal.now(clip)}, [("text", 0)]),
        Query({"state": Signal(motion)}, [("state", 1), ("state", 8)]),
        Query(robot, [("rgb", 8), ("state", 4)], plan=plan),
    ])
print(word.latent.shape, sensor.values[:, :, :6].shape, arm.values[:, 1, :8].shape)
```

For a trained model, replace `net` with `load_checkpoint(path, sha256=expected).model`. The [checkpoint](../../fiber/multimodal/inference.py) includes calibration statistics. Convert a native measurement with `bundle.calibration["wisdm"].normalize("state", x)` before the call and convert only the corresponding six output channels back with `.native("state", y)`. In the demonstration above, `sensor.values` is a prediction in standardized coordinates. A text prediction is an embedding. Match it to candidates encoded with `net.target`. No string is emitted directly.

## What stays separate

- One `Query` has a leading batch dimension of one. Its input keys describe the actual observations. Omit an unavailable sensor. Each row can have a different history length, time grid, set of channels and list of targets. A missing numeric reading has a false channel mask, including when its stored value is NaN. A measured zero remains visible.
- Times are relative to each row's forecast origin, oldest first. Explicit times are required for irregular measurements. Motion estimates use valid, consecutive pairs with a positive time difference. The last three numeric observations feed the shared response kernels. Padding is on the left so it cannot displace the newest observation.
- Each row with a plan must cover its own requested horizons. Another row cannot extend it. An absent plan is masked independently of the value of a planned command. A goal vector is optional. Only future queries receive a goal. The projection has no bias, so an absent goal contributes exactly zero.
- Queries read only the observation slots and the relevant command prefix. They cannot attend to other queries. [Tests](../../tests/test_mixed_predictions.py) cover reordered rows, repeated requests, mono and stereo in one batch, missing actuators, nonfinite measurements, different clocks, all four ordered representations and gradients between records.
- Dense padding costs computation. Group similar lengths when throughput matters. For very long sequences use `observe_stream` with a fixed time origin. It keeps a bounded attention accumulator. When the forecast origin moves, the temporal encoding also changes.

## Numerical check on recorded development examples

The [check](../../experiments/multimodal/mixed.py) selects 32 fixed observations from each development source, adds a separate short text query to each batch, permutes the rows and compares every output to individual evaluations using the same weights. It checks that the encoder ran exactly once per batch. The tolerance is 0.0001 in FP32 with TF32 disabled.

| Checkpoint | Device | Batches | Rows | Forecast requests | Largest absolute difference |
| --- | --- | ---: | ---: | ---: | ---: |
| `cross_small` | [CPU](mixed/cross_small/cpu.json) | 32 | 320 | 1,280 | 0.00000238 |
| `cross_small` | [A100](mixed/cross_small/cuda.json) | 32 | 320 | 1,280 | 0.00000238 |
| `unified_s0` | [CPU](mixed/unified_s0/cpu.json) | 32 | 384 | 1,568 | 0.00000226 |
| `unified_s0` | [RTX PRO 6000](mixed/unified_s0/cuda.json) | 32 | 384 | 1,568 | 0.00000310 |

Each difference is between mixed and separate calls **on the same device**. This tests execution consistency. It does not score the correctness of a forecast. The nine-source checkpoint includes no wearable training. Compare the [accuracy studies](interventions.md) for its limitations.

```bash
python tools/artifacts.py fetch multimodal multimodal-interventions
python -m experiments.multimodal.mixed models/multimodal/unified_s0.pt --device cpu --output scratch/check
python -m experiments.multimodal.mixed models/multimodal/cross_small.pt --device cpu --output scratch/check
python -m experiments.multimodal.mixed models/multimodal/cross_small.pt --device cuda --output scratch/check
```

These checks require the corresponding [development data](data.md). The unit tests use generated fixtures.
