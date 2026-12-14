# Training with a large shared gallery

**4,096 image, speech and text triples fit in one contrastive update using less than 500 MiB of additional GPU memory for the forward and backward passes.** The aligned examples were real [SpokenCOCO training triples](spoken.md). Each GPU ran this check independently. In a second experiment, the A100 and the RTX PRO 6000 trained one shared model with 128 distinct triples per worker and all 256 examples in each contrastive comparison.

[Training code](../../fiber/multimodal/training/paired.py) · [Memory experiment](../../experiments/multimodal/gallery_memory.py) · [Distributed check](../../experiments/multimodal/gallery_parallel.py) · [Tests](../../tests/test_multimodal_paired.py) · [A100 measurements](gallery_memory/a100.json) · [RTX measurements](gallery_memory/rtx.json)

## Why ordinary accumulation changes the loss

A batch of 256 matched images, sentences and recordings lets each prediction pick its target from 256 alternatives. Splitting into independent groups of 32 reduces the number of choices to 32. Adding those gradients changes the training problem. On this sample the relative change in the FP32 gradient was about 29% on each GPU.

Instead, first compute independent targets, six directed predictions and one mixed prediction with a temporary batch of 32. Keep just the vectors. Compute the global loss and the derivative for each vector. Replay the encoder and predictor on the same examples, using these derivatives to backpropagate through each small batch. The original paired loss also includes within-row cosine and per-axis spread. Compute those over the full batch, including gradients on the targets.

For one pair of embedding tables X and Y, let S be the dot products divided by the temperature. The derivative of the symmetric cross-entropy with respect to S is the average of the row and column softmax matrices, minus the identity, divided by the batch size. The code first computes the two sets of log normalizers, then revisits square tiles to apply this derivative directly to the two embedding tables. No full N × N table is needed. For F vector types, N examples and D latent coordinates, the cache uses O(FND) storage. The comparisons still take quadratic work in N. Each worker sees the whole vector gallery.

This implementation builds on the gradient caching idea in [Gao et al., 2021](https://arxiv.org/abs/2101.06983) and is related to distributed contrastive training such as [DisCo-CLIP](https://arxiv.org/abs/2304.08480). Here the same network encodes the targets and the predictions in all directions, including two observed inputs predicting the third.

## Same data and same loss

Start every measurement from [the final twelve-source weights](continuation.md). Use 256 different photographs and distinct sentences from the same seeded training sample. Predict text from the image and recording for the mixed term. Compare the full-batch method with the cache and with independent groups of 32. Use all parameters that receive gradients for this objective. Apply a norm cap of one and a fresh AdamW step at 0.00015 for the update comparison.

| Device | Precision | Full batch, MiB | Cached, MiB | Independent, MiB | Relative gradient difference, cached | Relative first update difference, cached |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A100 | FP32 | 4,820.61 | 615.99 | 610.60 | 0.000122% | 0.00981% |
| RTX PRO 6000 | FP32 | 4,887.86 | 672.47 | 669.31 | 0.000158% | 0.01902% |
| A100 | BF16 | 3,452.14 | 458.83 | 455.94 | 0.680% | 9.66% |
| RTX PRO 6000 | BF16 | 3,460.95 | 461.15 | 455.61 | 1.051% | 10.45% |

Differences are the L2 norm of the change divided by the full-batch norm. Reduced precision and changes to matrix multiplication and reduction order can affect small gradient components. AdamW can amplify differences near zero on the first step. Use full precision for numerical comparisons. Exact ties are resolved by first position. Near-ties can change the diagnostic hit rate even for very similar losses.

| Global triples | BF16 cached peak, A100 | BF16 cached peak, RTX | One A100 pass, seconds | One RTX pass, seconds |
| --- | ---: | ---: | ---: | ---: |
| 256 | 458.83 MiB | 461.15 MiB | 1.76 | 1.35 |
| 1,024 | 467.33 MiB | 465.38 MiB | 6.84 | 4.71 |
| 4,096 | 495.77 MiB | 496.50 MiB | 29.95 | 19.52 |

All peaks measure additional allocated tensor bytes above a live baseline, up to and including backpropagation. They exclude the model and inputs already resident, runtime workspaces outside the PyTorch allocator, optimizer state and the optimizer step. At 4,096 the baseline was 151.33 MiB, including 118.01 MiB of input. These numbers concern only the paired objective. They are not a minimum hardware specification. The 1,024 and 4,096 cases have no dense reference.

Elapsed times are single observations under concurrent training, including validation. At 256, dense BF16 took 0.92 and 0.91 seconds on the A100 and RTX respectively. The extra forward pass trades compute for activation memory. No inference or long-run accuracy claim follows from these checks. The published primary checkpoints retain their original training method.

## Two workers, one comparison set

The earlier [distributed training path](parallel.md) used independent local galleries. Here workers exchange cached representations and normalization statistics. Each computes the full derivative of its **own rows**, accounting for their roles as both queries and targets for all other workers. Sum the parameter gradients before clipping. The global mean has already been taken. This path requires equal shard lengths and identically ordered sensors and targets.

Starting from identical weights, the two GPUs performed six FP32 AdamW updates, rotating the joint target over image, text and speech twice. A separate full-batch gradient on the A100 at each synchronized starting point differed from the distributed gradient by at most **0.000276%** in relative norm. The entire model digest agreed across workers after each step. These are six local derivative checks along the distributed trajectory. They do not compare two independent six-step training runs.

[Worker zero](gallery_parallel/rank0.json) · [Worker one](gallery_parallel/rank1.json) · [Transport](duplex.md#how-the-workers-communicate)

The authenticated process relay moved 99,019,524 bytes in each direction including framing. Both machines prepared the same CPU inputs to allow independent verification. Only the local examples entered each worker's cached backward pass. The complete batch entered the separate dense reference on worker zero. Use trusted workers. Gradients and intermediate representations can reveal information about training data. The standard GPU collective option is included for cluster use. We exercised two CPU processes with Gloo and the two GPU processes with the relay.

## Use and verify

Supply aligned, distinct positives for each sensor with augmentations already applied. Ordinarily call the method immediately after clearing gradients. The same approach works with two input types by omitting the `omit` argument and therefore the mixed loss. Do not use the single-positive objective for duplicate labels or unavailable targets.

```python
from fiber.multimodal.training.paired import backward_paired
import torch

# model is one trainable FiberJEPA. Each Signal has the same leading batch size.
optimizer.zero_grad(set_to_none=True)
metrics = backward_paired(
    model, {"rgb": pictures, "text": sentences, "audio": recordings},
    omit="text", microbatch=32, tile=256,
)
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
optimizer.step()
print(float(metrics["loss"]))
```

Keep FP32 weights, with no outer autocast. Optional `bf16=True` casts only the model passes. This first-order routine uses the deterministic layers of Fiber-JEPA. Augmentation, dropout or batch-dependent changes between representation caching and replay would invalidate the update. Discard gradients after any failure. The [tests](../../tests/test_multimodal_paired.py) cover nondivisible chunks, ties, collapse, masked signals, active parameters, all three omissions and a real two-process CPU comparison.

```bash
# Verify the released records without downloading source data.
python -m experiments.multimodal.gallery_memory
python -m experiments.multimodal.gallery_parallel
python -m pytest -q tests/test_multimodal_paired.py

# With training data and the twelve-source checkpoint, choose a fresh folder.
python -m experiments.multimodal.gallery_memory --host a100 --out scratch/local-memory
# For a shared two-GPU node with NCCL
torchrun --standalone --nproc-per-node=2 -m experiments.multimodal.gallery_parallel \
  --native --out scratch/local-global
```

To repeat the relay diagnostic instead, use the [two-process launcher](../../tools/paired_workers.py) with the command `python -um experiments.multimodal.gallery_parallel --rank 0 --out scratch/local-global` on the first machine and `--rank 1` on the other. The offline verifier checks the specific two-device relay conditions above.
