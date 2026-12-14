# Training on different sensors at the same time

[Two-machine GPU synchronization and exact recovery](duplex.md)

**All 1,135,776 parameters, the 48 batch losses, every gradient norm and every sampled weight change matched exactly** in three short CPU runs. The model used speech, sliding contact, phone motion from WISDM, SoundAct and CRIA. At 19 of the 24 updates the two batches came from different sources. The test checked learning and recovery on one host. It gives no estimate of multi-GPU throughput or convergence.

[Three runs and hashes](parallel.json) · [Download the six files](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-parallel.zip) · [Archive contents](../artifacts/multimodal-parallel.json) · [Trainer](../../experiments/multimodal/distributed.py) · [Tests](../../tests/test_multimodal_distributed.py)

| Run | First 12 updates | Last 12 updates | Maximum absolute weight difference vs serial |
| --- | --- | --- | ---: |
| `serial75` | One worker | Same worker | 0 |
| `gloo75` | Two workers | Same two workers | 0 |
| `restart75` | Two workers | One new worker after reload | 0 |

The model used the Micro preset with the [temporal residual](temporal.md) and stereo features. Each update combined two independent batches of 16, for 768 sampled examples in total. Each batch retained its original set of contrastive candidates. The experiment used the original training partitions. No samples from the development or test partitions entered the runs. The 24 updates are a test of implementation, far too few for a predictive benchmark.

[Follow-up with a shared contrastive gallery across workers](gallery-memory.md#two-workers-one-comparison-set)

## Why worker count can matter

Suppose worker A reads speech while worker B sees a force measurement. Only A uses the audio encoder and only B uses the contact path. Both still contribute to the same predictor. When averaging gradients each needs to receive the other's update. A parameter unused everywhere must keep a missing gradient. Otherwise AdamW can change it through weight decay and momentum alone.

The collective operation first finds which tensors participated anywhere. It reduces those gradients in a fixed order in FP32. Buffers hold up to 8 MiB or the largest individual tensor if larger. The optimizer divides by the global number of batches, clips the combined gradient once and then steps. The 1.0 norm limit applied on 23 of 24 steps here. Sampling depends on global batch position. Repartitioning does not change which examples are drawn or break a paired intervention. Each worker has a full copy of the model and optimizer. Memory-mapped media can share the host's filesystem cache.

The process group checks the training settings, source hashes, initial weights and final weights. Only rank zero writes. A resume uses the same data, code, device type, optimizer state, batch plan and schedule. The number of workers can change to any positive divisor of `--batches-per-step`. Different reduction orders or accelerators may produce numerical differences in other settings.

## Verify without datasets

```bash
python tools/artifacts.py fetch multimodal-parallel
python -m experiments.multimodal.parallel_check
python -m pytest -q tests/test_multimodal_distributed.py
```

The file hashes differ because serialization includes the archive names, and the logs include worker counts. The checker compares the state dictionaries, a canonical hash over all 163 tensors, batch order, loss, learning rate, gradients and sampled changes. It also ties the artifacts to the original source checksums and label lists.

## Repeat with the training data

Prepare the five [training packs](data.md). Run from the repository root with Bash in a fresh output directory. The test used PyTorch 2.8.0, Linux, Gloo, loopback and one compute thread per worker.

```bash
export GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
module=experiments.multimodal.distributed
settings=(--size micro --batches-per-step 2 --batch 16 --steps 24 --report 4
  --save 12 --probe 4 --precision fp32 --device cpu --motion --response
  --temporal --reciprocal --domains speech shear wisdm soundact cria
  --media-cache scratch/media59)
pair=(torchrun --standalone --nproc-per-node=2 -m "$module")
python -m "$module" --name serial75 "${settings[@]}"
"${pair[@]}" --name gloo75 "${settings[@]}"
"${pair[@]}" --name restart75 "${settings[@]}" --stop 12
python -m "$module" --name restart75 "${settings[@]}" --resume
python -m experiments.multimodal.parallel_check --write
```

Use `lo0` for macOS. On a machine with multiple supported CUDA devices the launcher also accepts `--device cuda --precision bf16` with one process per device and the NCCL backend. The two GPU hosts used for other studies each had one device. This release has only exercised the parallel path on CPU. The [eleven-source scores](results.md) used one training worker and one batch per update.
