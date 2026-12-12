# Reproduce the standard suite

[Results and limitations](../benchmarks/standard/README.md) · [Experiment driver](../scripts/standard.sh) · [Upstream revisions](../configs/sources.json)

This suite uses the public TwoRoom, Reacher, Cube and PushT data. Each task has its own policy. Run the inexpensive checks first. Only the full recipe requires GPU simulation, model training and large downloads.

## Inspect before running

From a clone with Python 3.11 or 3.12, use the stored first-success tables to recompute counts. The dry run only prints commands. An individual stage such as `fit` or `references` can replace `all`.

```bash
python tools/check_standard.py
bash scripts/standard.sh --dry-run all
```

## Environment and data

The reference runner uses Linux x86-64, Python 3.12, CUDA-enabled PyTorch, EGL and the [evaluation package versions](../requirements/evaluation.txt). Install Git, Bash, curl, tar, shasum, zstd and the host NVIDIA EGL libraries. Allow roughly 350 GB for the compressed and decoded archives plus space for caches. Use a separate checkout for each replication. Training and evaluation scripts write to fixed paths.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e . -r requirements/evaluation.txt
source scripts/env.sh
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name())'
bash scripts/standard.sh data
```

[Downloading](../scripts/get_full.sh) checks the SHA-256 of each new compressed archive before extraction. Existing full HDF5 files are reused. Verify their provenance if you bring your own copy. The files are under [quentinll on Hugging Face](https://huggingface.co/quentinll). The source projects retain their own terms. The [preprocessor](../scripts/optics.py) caches visual measurements for the three optical policies. [Cube preprocessing](../scripts/small_rgb.py) writes 400,000 RGB images at 112 × 112. The training mask then filters entire episodes.

The [split audit](../scripts/audit_splits.py) checks the training pool against public starts and the reserved panels. It writes `results/checks/split.json`. The longer TwoRoom grid model uses a separate cache. Its optional audit fields appear only when `data/tworoom.grid.npz` is present. The evaluation programs use state for reset and grading. The policies get current and goal images, permitted action histories and their own internal memory.

## Fit the task models

```bash
bash scripts/standard.sh fit
```

| Task | Training inputs | Model or fit |
| --- | --- | --- |
| TwoRoom | Optical positions from the 920,809-frame archive | [Room](../fiber/room.py), 4,000 steps per fit on CPU |
| Reacher | Optical measurements from the first 110,000 frames | [Coast](../fiber/reach.py), 4,000 steps with the landing correction at evaluation |
| Cube | First 400,000 frames, resized RGB and actions | [NeuralFiber](../fiber/neural.py), 15,000 steps |
| PushT | First 550,000 frames for initial motion prediction, full expert archive with episode exclusions for later components | [Motion](../fiber/push.py), 12,000 steps. [Path proposal](../fiber/pathflow.py), 28,000 steps. [Contact](../fiber/contact.py), 16,000 steps with and without direct matching. |

The training seeds are 0, 42 and 3072. PushT uses two additional statistics fitted from training data, an occlusion prior and an empirical distribution of pusher locations beyond the image. The `--coverage` option selects the empirical prior with zero learned density weight. The contact training control removes one objective from that component only.

## Score and compare

```bash
bash scripts/standard.sh fiber
bash scripts/standard.sh references
bash scripts/standard.sh native
bash scripts/standard.sh audit
```

- `fiber` scores the three training seeds on the public panel and all three PushT variants on the prospective panel. Extra diagnostic splits in [the PushT runner](../scripts/push_prospective.sh) are excluded from the comparison tables.
- `references` fetches [the pinned projects](../tools/checkout.py) and public baseline weights. It checks the INTACT adapter on five validation examples per fit and stops above a maximum absolute discrepancy of 0.001. The archived runs measured zero. The LeWM adapter strictly loads each released state dictionary and uses 300 candidates with 30 iterations. The original INTACT TwoRoom run used Apple MPS. The Linux recipe defaults to CUDA. Use `INTACT_ROOM_DEVICE=mps` on a compatible host to select that backend.
- `native` calls [World.evaluate](../scripts/native.py) with the upstream YAML, fixed 50-start draw and no previous dataset actions. It requires the trained Fiber models and the reference model downloads.
- `audit` reads the local logs and checkpoints. It writes new CSVs and digests under `reports/standard/` and paired uncertainty estimates to `reports/prospective.json`. Compare these with the historical [summary](../benchmarks/standard/summary.json). Changes in numerical libraries, batch sizes and active task counts can alter the selected plans.

## Endpoint control experiment

The earlier motion predictor supports a separate matched comparison. The reserve panel tests four search variants on the same 2,000 episodes. A paired bootstrap resamples source episodes and keeps the training seeds together.

```bash
bash scripts/standard.sh anchor
```

This writes `reports/anchor.json`. The driver uses CUDA unless `ANCHOR_DEVICE` selects a different available PyTorch backend. Keep the result files from the first run. The anchor runner will skip files that already exist.
