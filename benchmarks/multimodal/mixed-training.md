# Training on mixed observations

A camera can supply the history for one example, a microphone for another, and a robot trajectory for a third. You can ask about more than one future time or sensor in the same row. Put the rows in a single training batch. There is one encoder for the histories, one call of the same encoder for the isolated targets, and one shared decoder. Which gallery contains the correct match is information for the loss only.

[Code](../../fiber/multimodal/training/mixed.py) · [CPU exercise](../../examples/train_multimodal.py) · [Gradient tests](../../tests/test_mixed_training.py) · [Mixed inference](batching.md) · [Large aligned galleries](gallery-memory.md)

## Try one update

```python
import torch
from fiber.multimodal import FiberJEPA, Signal, encode_text
from fiber.multimodal.training.mixed import Example, Target, mixed_loss

model = FiberJEPA().train()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.00015)
rows = []
for sign, word in [(-1.0, "left"), (1.0, "right")]:
    # A missing sensor at the current time. The caption stays out of the input.
    word_target = Target("text", 0, Signal.now(encode_text([word])), identity=word)
    rows.append(Example({"state": Signal.now(torch.tensor([[sign]]))}, [word_target]))

    # A measured outcome two steps after a pair of opposite pulses.
    y = Target("state", 2, Signal.now(torch.tensor([[sign]])))
    plan = torch.tensor([[[sign], [-sign]]])
    rows.append(Example({"state": Signal.now(torch.zeros(1, 1))}, [y], plan))

optimizer.zero_grad(set_to_none=True)
record = mixed_loss(model, rows)
record.loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
optimizer.step()
print(float(record.latent.detach()), float(record.numeric.detach()))
```

To use less memory, replace the `mixed_loss` and `backward` lines with the following two lines. The second call accumulates parameter gradients. Calling `backward` again would be incorrect.

```python
from fiber.multimodal.training.mixed import backward_mixed
record = backward_mixed(model, rows, microbatch=2, tile=2)
```

For a complete exercise with pictures, tones, words and control sequences, run either command after `python -m pip install -e .`. Neither uses trained parameters or an external dataset.

```bash
python -m examples.train_multimodal
python -m examples.train_multimodal --microbatch 5
```

The 240,672-parameter exercise uses a bright patch on either side of a picture and high or low tones to teach two words. A synthetic latch stays in the direction of the **first** pulse. Both command sequences sum to zero. In one CPU run after 80 updates, each training method matched all 64 new pictures and all 64 new tones. Latch error was 0.0037 with the dense method and 0.0034 with replay. Using only the mean command gave 1.0 for each. The latch has only two possible inputs and both appeared during training. This exercise checks the implementation. It cannot estimate generalization to a new physical system or to speech.

## Prepare your own data

- Each `Example` contains one history with batch dimension one, a list of `Target` objects, and optionally a plan, actuator mask or known cue. As in [prediction](batching.md), normalize sensors from training data, provide timestamps relative to the observation cutoff and mark missing values explicitly. No history may contain future observations. Keep unmeasured values out of calibration.
- To hide a present sensor, omit it from the history. To predict the future, provide the delay in samples and an **independent** target signal, with its own time axis rebased to the requested endpoint. For numeric outputs the last sample must be a visible reading at that endpoint. Only the observed channels contribute to the physical loss. A commanded plan cannot also serve as a future action label. The loader is responsible for correct temporal alignment, for excluding duplicates disguised as other sensors, and for keeping target information out of any supplied cue.
- Within each sensor and delay, provide at least two distinct identities. `identity=None` treats each example as unique. Reuse a string or integer for equivalent positives, such as the same caption requested from an image and a sound. These identifiers never enter the network. They specify which scores contribute to the positive probability. They do not rebalance frequent examples.
- For each prediction, maximize the probability assigned to **all valid matches**, summing their probability before taking the logarithm. Repeat in the reverse direction and average. As in the [original objective](../../experiments/multimodal/objective.py), use temperature 0.07, an additional 0.25 times the paired cosine loss, and 0.1 times the summed per-dimension spread penalties. Both the prediction and the target receive gradients. With distinct positives the loss reduces to the symmetric original matching loss.
- Average the latent terms equally over sensor and delay galleries. Separately average smooth L1 with transition 0.1 over measured coordinates, examples and numeric galleries, in that order. The total adds `numeric_weight` times this second term, with a default weight of one.
- For replay, precompute all random augmentation. Use detached inputs, FP32 parameters and no stochastic layers or mutable hooks. The first pass saves embeddings and numeric predictions. One sweep over score tiles computes full and positive log partitions and another computes their derivatives. The last pass replays each microbatch with its own cached derivatives. The shared gallery is global to the update, even if a microbatch has only one member of a group. The score workspace grows with the square of the tile width. Inputs, outputs and cached gradients still grow with batch size. Only a single device is supported by this interface.

## Measured update from thirteen sources

This is an engineering check on **one update** initialized from [`shared12_s0`](continuation.md). The thirteen-source study uses its [separately registered training schedule](integration.md). We discarded the parameters after this check.

The update combines six training items from each of the eleven original sources, six SpokenCOCO triples, and six Bridge demonstrations. Each triple generates four examples. This gives 96 histories, 360 targets and 12 sensor and delay galleries in the same update. The 36 text requests have 28 distinct byte sequences. Every one of the seven input types occurs. The file digests, RNG seed, sampled indices and hashes of the assembled inputs agree across GPUs.

| GPU | Precision | Dense extra MiB | Replay extra MiB | Gradient difference | First AdamW update difference |
| --- | --- | ---: | ---: | ---: | ---: |
| A100 | FP32 | 6,326 | 406 | 0.000170% | 0.0117% |
| RTX PRO 6000 | FP32 | 6,417 | 470 | 0.000158% | 0.0232% |
| A100 | BF16 | 4,619 | 310 | 1.450% | 12.294% |
| RTX PRO 6000 | BF16 | 4,636 | 319 | 1.322% | 11.106% |

Extra memory is the peak allocated by PyTorch above the inputs and network during forward and backward, before the optimizer step. Replay uses seven histories at a time and 11 × 11 score tiles. The dense calculation invokes the encoder twice and decoder once. Replay invokes the encoder 56 times and decoder 28 times. It trades extra work for memory. Other experiments shared these GPUs, so the logged durations are unsuitable for latency comparisons.

Each difference is the Euclidean distance divided by the corresponding dense norm at the same precision. The optimizer clipped the gradient to norm 1 before the first step. **Low precision matters.** A 1.3–1.5% change in gradient led to an 11–12% difference in the first AdamW update. Use FP32 for comparisons that require tight agreement. These observations cannot establish equivalent learning curves or accuracy.

[Run the check](../../experiments/multimodal/mixed_update.py) · [A100 record](mixed_update/a100.json) · [RTX record](mixed_update/rtx.json)

```bash
python -m experiments.multimodal.mixed_update verify
```

To repeat the measurements on the two hosts, prepare the [original training observations](data.md), [SpokenCOCO](spoken.md), [Bridge](bridge.md) and `multimodal-twelve` checkpoint. Use `a100` or `rtx` in place of `verify` with an empty `--folder`. Combine both records in one directory and run `verify --folder` on it.

## Why did BF16 change the first step?

We reran the same update in four ways, changing one part at a time. The largest difference appeared **before recomputation**, when the encoder and decoder received smaller, differently padded batches. Each measurement below compares two fresh runs from the same starting weights. Vector distances do not add across rows.

| BF16 comparison | A100 gradient | A100 first step | RTX gradient | RTX first step |
| --- | ---: | ---: | ---: | ---: |
| All 96 histories at once → groups of seven, dense scoring, keep all graphs | 1.449% | 12.307% | 1.296% | 11.098% |
| Same groups → score in tiles, keep all graphs | 0.179% | 3.242% | 0.199% | 3.279% |
| Same groups and tiles → replay each group | 0.000002% | 0.000030% | 0.080% | 0.695% |
| End to end, full batch → replay | 1.450% | 12.294% | 1.315% | 11.103% |

With fresh moments, the first AdamW step depends on `g / (abs(g) + eps)` for each clipped gradient coordinate, plus decay. Even a small gradient can produce a large first step when its magnitude is well above `eps`. A change in sign then reverses that contribution. Moving between the full and replayed BF16 updates flipped 16,253 of 4,411,440 active coordinates on A100 and 13,234 on RTX. Those coordinates accounted for **96.27% and 95.59%** of the squared step differences. We counted transitions to or from an exact zero separately. The corresponding FP32 runs had two and three strict sign flips.

As a sensitivity check, we calculated the first step from the same clipped gradients with six denominator floors. Changing `eps` from 10⁻⁸ to 10⁻⁵ reduced relative differences to 3.99% and 3.29%, but also reduced the total step norm from 0.310 to 0.275 on each device. These calculations precede parameter rounding. We checked the formula against the actual 10⁻⁸ optimizer step. We have no multi-step quality evidence for switching floors. For reproducibility, record batch layout and arithmetic precision alongside the examples and weights.

[Measurement code](../../experiments/multimodal/mixed_precision.py) · [A100 results and ranges](mixed_precision/a100.json) · [RTX results and ranges](mixed_precision/rtx.json)

```bash
python -m experiments.multimodal.mixed_precision verify
```
