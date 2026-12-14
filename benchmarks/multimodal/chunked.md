# Training on long sensor histories

**One backward pass through two histories with 256 frames per camera used 42.2 MiB of additional peak PyTorch tensor memory on an RTX PRO 6000, versus 1,941.5 MiB for the original call.** Both paths used the same [4.44M-parameter checkpoint](model-card.md). Each history also contained 128 stereo feature blocks, 1,024 ticks each of state, touch and action, and two text observations. This is a synthetic storage and numerical stress test. It does not establish forecasting skill at these lengths.

[Implementation](../../fiber/multimodal/training/chunked.py) · [Measurement](../../experiments/multimodal/chunked_check.py) · [CPU](chunked/cpu.json) · [A100](chunked/a100.json) · [RTX](chunked/rtx.json) · [Gradient tests](../../tests/test_multimodal_chunked.py)

The three measurements were repeated after adding optional [longer numeric history](dynamics.md) to the same training interface. Peak allocations for this original model did not change. The [first measurements](https://github.com/tomdif/FiberJepa/tree/c4ae2fc/benchmarks/multimodal/chunked) remain in the history.

## What changed

Split each sensor's **time** axis before its first learned layer. Accumulate attention against the same slots, with a running maximum, denominator and weighted sum. Keep the prior observation token in the initial attention state. Every observation still competes in the same softmax. The slot trunk and predictor run once.

During the backward pass, PyTorch [activation checkpointing](https://docs.pytorch.org/docs/stable/checkpoint.html) re-evaluates each block. That trades computation for less stored activation history. The numeric encoder sees a one-reading overlap for rates, without counting that reading twice in attention. At the end, the encoder reads the short sensor tails needed for the existing numeric residuals. Optional [path terms](paths.md) join across block boundaries. No gradients are detached at the boundaries. Gradients can reach the earliest observation.

Unlike [fixed-origin streaming inference](timing.md#how-long-histories-are-read), training retains the original inputs and small intermediate states between blocks. Its memory still grows with the number of blocks and the batch size. Hardware, channel counts, block sizes and which layers participate in the loss affect the result. The full and chunked calls can differ slightly due to floating-point reduction order. They are separate ways to train the **same** model. Existing fits used ordinary training.

## Measurement

| Frames per camera per example | Inputs | A100 full | A100 blocks | RTX full | RTX blocks | CPU saved full | CPU saved blocks |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0.89 | 138.60 | 54.47 | 130.04 | 41.04 | 111.74 | 2.09 |
| 64 | 3.55 | 477.30 | 53.83 | 484.09 | 40.40 | 438.26 | 2.09 |
| 256 | 14.18 | 1,861.08 | 54.77 | 1,941.48 | 42.21 | 1,744.33 | 2.10 |

All table entries after frame count are **MiB**. Use blocks of eight observations per camera, audio or text stream and 64 for numeric streams. The synthetic batch of two includes missing time steps and channels. Clocks count complete sample ticks from a common origin. The deterministic inputs, including the plan and numeric probe target, have the same checksum at each length across hosts.

- **GPU columns** measure additional peak allocated tensor bytes from just before observation encoding to just after backward, including parameter gradients. These runs use no saved-tensor hooks. Subtract the live allocation for the model, inputs and other resident tensors. Exclude allocator reserves, non-PyTorch workspaces, optimizer state and the subsequent update. This measures one process with other jobs on the same host. The table gives no time or throughput comparison.
- **CPU columns** count distinct tensor storage retained by autograd for backward after the forward call, excluding the initial model, its buffers and input storage. This hook-based quantity excludes short-lived tensors and gradients. It is different from peak process memory. The GPU receipts also include this diagnostic from a separate pass.
- **Predictions and updates** use FP32, TF32 disabled, with eight joint requests. A fixed scalar function of the numeric and latent outputs exercises 4,386,480 parameter entries. It leaves out the standalone target projection. Start from the same weights for each pass. Measure raw gradients, clip the global norm at 1 and compare one actual AdamW update at learning rate 0.0002, fresh momentum and weight decay 0.04. These are diagnostic updates. The published weights are unchanged.

Across all nine device and length combinations, the largest absolute forecast difference was **0.00000710**. The largest gradient difference relative to the full gradient norm was **0.00000165**. The largest relative difference in the AdamW update was **0.000134** and every update cosine exceeded **0.99999999**. One update cannot establish identical training over many epochs.

## Use

```python
import torch
from fiber.multimodal import Signal, load_checkpoint
from fiber.multimodal.training import observe_chunked

bundle = load_checkpoint(
    "models/multimodal/unified_s0.pt",
    sha256="6af3e37e2c3aebc1c820ad62e8059b364dfa0ecdcd6911a87bef3e77e8ca4187",
)
model = bundle.model.train()
inputs = {
    "rgb": Signal(torch.randint(256, (2, 16, 64, 64, 3), dtype=torch.uint8)),
    "state": Signal(torch.randn(2, 64, 6)),
}
memory = observe_chunked(model, inputs, {"rgb": 4, "state": 32})
forecast = model.predict(memory, [("state", 8), ("audio", 8)])
target = torch.zeros(2, 6)
torch.nn.functional.smooth_l1_loss(forecast.values[:, 0, :6], target).backward()
```

Here the zeros are only a gradient example. Supply actual standardized targets in training. Use explicit timestamps for different sensor rates. An omitted clock ends each stream at time zero. Inputs may be on CPU with an accelerator model. The call copies each block as needed. Do not modify the input tensors or update weights until backward finishes.

```bash
python -m pytest -q tests/test_multimodal_chunked.py
for host in cpu a100 rtx
do
  python -m experiments.multimodal.chunked_check --verify --host "$host"
done

# To repeat measurements instead of validating stored files
python tools/artifacts.py fetch multimodal
python -m experiments.multimodal.chunked_check --host cpu --out scratch/chunked
```
