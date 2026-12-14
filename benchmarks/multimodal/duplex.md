# Can two different GPUs train the same network?

**Yes, for this small synchronization and recovery test.** An A100 and an RTX PRO 6000 Blackwell worked on the same 1,166,648-parameter model. The two copies matched exactly at every update. When we interrupted both processes and resumed from the midpoint, the final weights differed slightly from a separate uninterrupted run. Using deterministic operations restored exact agreement.

[Seven fits and training traces](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-duplex.zip) · [All weight differences](duplex.json) · [Individual hashes](../artifacts/multimodal-duplex.json) · [Original CPU and collective test](parallel.md)

## What matched?

Each run used 104 updates. At each update each GPU processed a complete batch of 64. One batch could use words and microphones while the other used robot movement. In 93 of 104 updates the two sources differed. The shared optimizer saw 13,312 sampled examples, with reuse. We used the Micro preset, [observation paths](paths.md), [temporal features](temporal.md), ordered commands, the response layer, both microphone channels, reciprocal prediction and the entire eleven-source schedule including the room interventions.

**Within a run**, each machine independently computed a digest of every named tensor at initialization and after each update. The training code fails on any disagreement. The independent receipts from the two machines match at all 105 positions in each of the five paired runs, including the restored state. Only the first machine wrote weights. All seven fits finished with finite updates. Clipping applied on 94 of 104 updates in each fit.

**Between runs**, matching the training seed and exposure did not ensure bitwise agreement. After the ordinary restart the first mismatch came 21 steps after recovery. Two continuous runs already differed at step 52. Changing the attention implementation and requesting deterministic operations gave an exact restart in the tested configuration. That joint intervention does not isolate the source of rounding differences.

| Comparison, same batches and seed | First differing state | Maximum absolute weight difference | RMS weight difference | Largest step loss difference |
| --- | ---: | ---: | ---: | ---: |
| Restart at 52 vs uninterrupted | 73 | 0.00002176 | 0.00000111 | 0.000334 |
| Second uninterrupted fit vs first | 52 | 0.00002365 | 0.00000109 | 0.000247 |
| A100 alone vs paired | — | 0.00333136 | 0.00005200 | 0.002249 |
| RTX alone vs paired | — | 0.00355017 | 0.00004872 | 0.002325 |
| Deterministic vs ordinary, uninterrupted | — | 0.00319437 | 0.00004756 | 0.002054 |
| **Deterministic restart vs deterministic uninterrupted** | **None** | **0** | **0** | **0** |

The last comparison matched every stored parameter, **all 208 batch losses, 104 gradient norms and 27 weight-change measurements**. The dashes indicate comparisons where we did not locate the first differing state. The single-GPU controls used the same two batches per update in series. We have no general bitwise guarantee across kernels, device families, runtime versions or worker counts. These runs establish neither final accuracy nor an increase in throughput.

## How the workers communicate

The [distributed trainer](../../experiments/multimodal/distributed.py) preserves each local contrastive gallery and computes a single update. It first exchanges presence masks, then sums gradient blocks in FP32, divides by the count of batches and clips once. Parameters that neither worker used keep a missing gradient, so AdamW skips them.

For this test the machines had separate filesystems and no shared cluster network. We replaced the collective transport with [a pair of binary streams](../../experiments/multimodal/duplex.py) carried by authenticated SSH processes. We verified data hashes, calibration, source schedules, runtime versions and parameters. Packets contain a sequence number, label hash, size and checksum. The [launcher](../../tools/paired_workers.py) relays bytes and terminates the pair on failure. Use only with trusted peers. Gradients are sensitive. The archive includes no transported gradients, per-step model dumps, connection settings or raw examples.

The uninterrupted run carried 427,473,764 bytes each way including framing, about 408 MiB. The relay explicitly copies gradients through host memory and synchronizes every update. It was built to test correctness. For training on a cluster the [native collective path](parallel.md) uses NCCL on CUDA. That path has not been timed here.

## Verify without training data

```bash
python tools/artifacts.py fetch multimodal-duplex
python -m experiments.multimodal.duplex_check
python -m pytest -q tests/test_multimodal_duplex.py tests/test_multimodal_distributed.py
```

The [checker](../../experiments/multimodal/duplex_check.py) independently recomputes each schedule and weight comparison, verifies the final tensor digest against both receipts, compares the boundary shared by two segments and checks that the two serial controls used the same data. Intermediate digests in the receipts are evidence recorded during training. Only the final weights can be rehashed from the release.

## Repeat the paired run

Use separate working directories containing the same [training packs](data.md) and code. The reference environment used Linux and PyTorch 2.8.0+cu128. Install a trusted local command named `fiber-left` and another named `fiber-right` that start the trainer below with `RANK=0` and `RANK=1`, respectively. Their standard input and output must be unchanged byte streams. Do not request a terminal. Keep ordinary logging on standard error. The transport opens no listening port.

```bash
# On each worker. Set RANK and activate the desired environment first.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -um experiments.multimodal.deterministic \
  --rank "$RANK" --name dualstrict --size micro --device cuda --precision bf16 \
  --steps 104 --batches-per-step 2 --batch 64 --save 12 --report 4 --probe 4 \
  --motion --response --reciprocal --media-cache scratch/media59 \
  --temporal --paths area --explore \
  --domains pusht tworoom reacher cube libero droid shear speech soundact cria wisdm
```

```bash
# On the coordinator. Both lists contain trusted executable arguments.
python tools/paired_workers.py --left '["fiber-left"]' --right '["fiber-right"]'
```

For ordinary GPU operation use `experiments.multimodal.duplex` and omit the workspace setting. The [strict entry point](../../experiments/multimodal/deterministic.py) enables deterministic algorithms and cuDNN operations, and chooses the math implementation of attention. For a recovery check use a separate name with `--stop 52` on both workers. Copy the first worker's private `scratch/resume/<name>.pt` to the second and verify the hash. Replace `--stop 52` with `--resume` on both. Reunite both sets of `results/multimodal/duplex/<name>/rank*.json` receipts with the leader's output files for checking. The serial controls use `experiments.multimodal.distributed` on one accelerator each, with no `--rank` option.
