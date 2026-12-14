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

[Train on a mixed batch](mixed-training.md) · [Run a CPU training exercise](../../examples/train_multimodal.py)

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

## Every subset in one call

Seven input types give 127 distinct nonempty sets. We generated **one row per set**, including irregular clocks, missing measurements, mono and stereo sound, different history lengths, incomplete actuator sets, optional goals and programs. Each row asked the same 11 questions, including a duplicate and queries at 0, 1, 4 and 8. Instrumentation counted one encoder invocation and one visit to the first shared decoder block per batched call.

The following maximum absolute differences cover both numeric predictions and embeddings. The tolerance was 0.0001 in FP32. We compare the 1,397 forecasts against separate calls, against the reversed batch order, against explicit masked observations in place of missing streams and against chronological streaming with one observation per chunk. The last two controls change the last four commands and remove all programs and goals. Check the first at horizons up to four, and the second at time zero.

| Model | Device | Separate calls | Reordered | Explicit masks | Stream | Changed suffix | Time zero |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `shared12_s0` | [M3 Max CPU](shared_call/shared12_s0/cpu.json) | 0.00000674 | 0 | 0 | 0.00000238 | 0 | 0 |
| `shared12_s0` | [RTX PRO 6000](shared_call/shared12_s0/cuda.json) | 0.00000525 | 0 | 0.00000274 | 0.00000477 | 0 | 0 |
| `fiber13_s0` | [M3 Max CPU](shared_call/fiber13_s0/cpu.json) | 0.00006390 | 0 | 0 | 0.00001907 | 0 | 0 |
| `fiber13_s0` | [A100](shared_call/fiber13_s0/cuda.json) | 0.00001621 | 0 | 0.00000668 | 0.00000525 | 0 | 0 |

**Real observations.** Each of 32 additional GPU batches held one row from each of the 12 development collections. We retained the original 11 source windows and replaced the text-only fixture with a [SpokenCOCO](spoken.md) question. Rotate the withheld input among picture, voice and written caption. All 384 rows were evaluated separately as well. Across 1,536 queries the largest absolute difference was **0.00000358**. These checks concern repeated execution of one network. The sensors in different rows did not come from the same event.

For the [joint model](integration.md), add a Bridge demonstration prefix to each recorded batch. Each of the 32 calls still visited the encoder and first decoder block once. For 416 rows across all 13 sources and 1,664 individual requests, the largest difference from separate execution was 0.00000239. Passing the check means requests can share a call without materially changing the answers. It does not measure how accurate those answers are.

[Experiment](../../experiments/multimodal/shared_call.py) · [Numerical checks](../../experiments/multimodal/shared_call_check.py) · [Tests](../../tests/test_shared_call.py)

```bash
# Verify the published records without an accelerator or recordings
python -m experiments.multimodal.shared_call_check shared12_s0
python -m experiments.multimodal.shared_call_check fiber13_s0
python -m pytest -q tests/test_shared_call.py

# Rerun on CPU after fetching multimodal-twelve
python -m experiments.multimodal.shared_call models/multimodal/shared12_s0.pt \
  --output scratch/my-batch-check
# For the full recorded check, prepare the development data, then add
# --device cuda --batches 32
```
