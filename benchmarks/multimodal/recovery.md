# Restarting the full multimodal training loop

A planned stop halfway through a 208-update training run produced the same **4,772,904 parameter values** as an uninterrupted run. All 190 tensors matched element by element. So did all 208 recorded updates, including the individual losses and gradient diagnostics.

[Numeric comparison](recovery.json) · [Both checkpoints, logs and restart receipts](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-recovery.zip) · [File checksums](../artifacts/multimodal-recovery.json) · [Audit code](../../experiments/multimodal/recovery_check.py) · [Two-worker test](duplex.md)

## What was tested

Both runs start from the same [twelve-source checkpoint](continuation.md) with speech, image and text prediction. They use the full [joint objective](integration.md), including robot footage with narrated instructions, additional image goals, rehearsal, and both history encoders. The interrupted process stops at 104 updates and a fresh process restores the checkpoint. Nothing is selected using predictive quality. These short runs test recoverability. For accuracy, use the separately scheduled 15,600-update experiments and their registered controls.

Both runs used a single RTX PRO 6000 Blackwell Server Edition, PyTorch 2.8.0 with CUDA 12.8, BF16 and FP32 parameter storage. The [strict wrapper](../../experiments/multimodal/reproducible.py) requests deterministic algorithms, math attention and a fixed cuBLAS workspace. It records versions, device, code, and the checkpoint digest at each planned stop. After an unexpected interruption it also accepts a newer compatible atomic save and marks the stop as unplanned. Only resume from your own trusted training directory. A local receipt is a consistency check and is not proof of origin.

Other drivers, machines, mixed-precision kernels and long training runs can produce different results. The comparison checks the saved model tensors and recorded update values, not the binary identity of independently serialized files. The main training runs keep their original numerical settings.

## Verify the published run

From the repository root with the project installed, download and verify the original predictor, its caption continuation and both short joint fits. No recordings, GPU or optimizer files are needed for this check.

```bash
python tools/artifacts.py fetch multimodal multimodal-twelve multimodal-recovery
python -m experiments.multimodal.recovery_check
python -m pytest -q tests/test_multimodal_reproducible.py
```

## Repeat the training experiment

Use a separate checkout with the [original sources](data.md), [human captions](spoken.md), [goal practice data](reach.md) and [robot narrations](narration.md) prepared. Fetch `multimodal` and `multimodal-twelve` only. Keep the working directory and runtime fixed across calls. This Bash example uses three independent Python processes.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
settings=(
  models/multimodal/shared12_s0.pt
  --sha256 bbc8b5d0767c3c0a2332c1e308867d9d2943f4d4969cb29eb511178357ff46be
  --steps 208 --lr 0.00015 --mode plain --seed 0 --paths area
  --temporal --goals slots --pairing spoken_future --report 26 --save 104
)
python -m experiments.multimodal.reproducible "${settings[@]}" --name resume13_full
python -m experiments.multimodal.reproducible "${settings[@]}" --name resume13_split --stop 104
python -m experiments.multimodal.reproducible "${settings[@]}" --name resume13_split --resume
python -m experiments.multimodal.recovery_check --write
```

The final command writes the local comparison. Check `max_abs` and `identical_updates` even if the audit succeeds. It records differences when present.
