# Predict as new measurements arrive

A wrist camera may deliver a new frame every two ticks while the arm reports a position every tick. When the clock advances, an earlier image is still the same image. Its age has changed. [RollingContext](../../fiber/multimodal/online.py) computes image, spectrogram and text features once, then uses the original encoder to apply their new time tags, recompute attention and predict the next measurements. Numeric differences are recomputed after the oldest reading expires. The cached path adds no learned weights.

## A continuous sensor stream

Use the [primary checkpoint](model-card.md). The example uses artificial sensor values already in normalized units. In real use, select the matching training calibration and use a common clock in sample periods. The model does not infer physical units or convert the clock for you.

```python
import torch
from fiber.multimodal import RollingContext, Signal, load_checkpoint

bundle = load_checkpoint(
    "models/multimodal/unified_s0.pt",
    sha256="6af3e37e2c3aebc1c820ad62e8059b364dfa0ecdcd6911a87bef3e77e8ca4187",
)
history = RollingContext(bundle.model, capacity={"rgb": 2, "state": 3}, max_age=2)
frame = torch.zeros(1, 64, 64, 3, dtype=torch.uint8)
for tick in range(5):
    event = {"state": Signal.now(torch.tensor([[0.1 * tick, 0.0]]))}
    if tick % 2 == 0:
        event["rgb"] = Signal.now(frame)
    history.push(tick, event)
    forecast = history.predict(tick, [("state", 1), ("state", 8)])
    print(tick, forecast.values[0, :, :2].tolist(), history.counts)
history.reset()
```

- Supply one value per sensor in each event, with a singleton time axis. A timestamp can receive separate packets for different sensors. A second update of the same sensor at that time is rejected.
- A missing packet and an explicitly masked measurement have different meanings. Omission preserves the earlier observation until expiry. A masked position in a numeric series interrupts rate estimation. A measurement from an older tick cannot provide a current-time residual.
- Use one context per stream or synchronized batch. Reset at episode boundaries and after replacing weights. Queue lengths have a fixed cap per sensor. Each update also expires readings older than `max_age`. A forecast after all observations expire raises an error. Calling `observe` advances the clock, so late data require an explicit policy outside the model.
- Use `eval()` with FP32 and autocast disabled. A moving context stores recent observations or their features. For one fixed origin over a very long input, [streaming softmax](timing.md#how-long-histories-are-read) uses a bounded accumulator independent of sequence length. It cannot move that origin without rereading the data.

## Cost of advancing one step

Each step adds two RGB images, a stereo feature block and six numeric measurements, then predicts state at offsets 1, 4 and 8 and visual and audio embeddings at 8. This artificial workload measures the cost of maintaining history. It does not measure perception accuracy, sensor acquisition, audio preprocessing or robot response time.

| Observations retained per sensor | Recompute median | Cached median | Cached p95 | Cached event tensors |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3.78 ms | 4.02 ms | 4.15 ms | 36,992 B |
| 2 | 5.05 ms | 4.05 ms | 4.30 ms | 73,984 B |
| 8 | 12.66 ms | 4.31 ms | 4.69 ms | 295,936 B |
| 32 | 128.52 ms | 5.39 ms | 5.77 ms | 1,183,744 B |

On a single Apple M3 Max CPU thread, the cache added about 0.24 ms at length one. At length eight it saved about 8.35 ms per update. This is a single-device comparison. The advantage depends on the hardware, front ends, batching and history length. The retained event count is bounded by the configured window. The storage column excludes parameters, allocator reserves, Python objects and temporary work. A 32-frame context is longer than the camera history used to train this model.

The [timing program](../../experiments/multimodal/rolling_cost.py) alternates methods in a reproducible random order at each tick. Each condition has ten warm-ups and 100 timed updates. The timed paths include window assembly, input validation and prediction. The cache also includes inserting and evicting readings. We check agreement outside the timer. The largest output difference was 0.00000376. [Every sample](rolling/cost_apple.json)

## Does it return the same prediction?

On each device we replayed **72 distinct episode histories**, eight from each of nine development sources. We measured every other tick at 16 forecast origins per history. That gives 1,152 rows and 5,376 requests. The histories are sampled from PushT, TwoRoom, Reacher, Cube, LIBERO, DROID, SoundAct, CRIA and WISDM. A simulator episode is a recording here. These checks measure numerical equivalence without grading the prediction against a future outcome.

| Device | Max slot or history difference | Max latent difference | Max numeric difference |
| --- | ---: | ---: | ---: |
| CPU | 0 | 0 | 0 |
| RTX PRO 6000 Blackwell | 0.0000116 | 0.000000894 | 0.00000976 |

Each method saw the same masks, clock, two most recent frames per available camera or microphone and three numeric readings, or 64 for phone motion. The advancing context added the action only after forecasting at that tick. Media feature extraction fell from 2,816 frames or audio blocks to 1,496 per device. A check against the [previous encoder](https://github.com/tomdif/FiberJepa/tree/d8e8294/fiber/multimodal) matched every dense output byte on each device. CPU and GPU outputs need not be bit-identical to each other.

[CPU](rolling/cpu.json) · [GPU](rolling/cuda.json) · [Previous CPU](rolling/legacy_cpu.json) · [Previous GPU](rolling/legacy_cuda.json) · [Replay](../../experiments/multimodal/rolling_check.py) · [Tests](../../tests/test_multimodal_online.py)

```bash
python -m experiments.multimodal.rolling_report
python -m pytest -q tests/test_multimodal_online.py
# After preparing development data, use a fresh output directory
python -m experiments.multimodal.rolling_check models/multimodal/unified_s0.pt \
  --device cpu --out scratch/window-test
# Repeat the synthetic costs on an Apple M3 Max
python -m experiments.multimodal.rolling_cost --out scratch/window-test
```

For the earlier reference, copy the current replay script into a working tree at `d8e8294` and pass `--legacy`. Run the current script with `--compare` pointing to the resulting JSON. Keep the same runtime, hardware, weights and data for both. Only the feature computation and placement of time tags were separated. Inference uses no additional training or file conversion.
