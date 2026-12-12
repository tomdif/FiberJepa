# Reproducing the multi-cube studies

The [four OGBench panels](../benchmarks/multi/README.md) measure the first simultaneous placement of every cube. A different fixture asks whether placements survive withdrawal and settling. Their time limits, start distributions and success conditions differ. Reproduce each in its own directory.

## Recompute the published tables

A CPU with NumPy is enough for the checks below. Run these from a clone with the [quick-start environment](../README.md#try-it-on-cpu). The journal check compares original source bytes with the archived evaluation code. Use `research-snapshot-v1` for this check because formatting changed in the public package. The source archive is only read to calculate hashes. No old software is executed.

```bash
python tools/artifacts.py fetch multi-models multi-runs paired-runs fixture-runs
python tools/artifacts.py verify multi-models multi-runs paired-runs fixture-runs
mkdir -p reports/source
git archive research-snapshot-v1 fiber/multi scripts/compare_cubes.py | tar xf - -C reports/source
python scripts/check_multi.py double triple quadruple octuple --out reports/ogbench.json
python scripts/check_multi.py double triple --tags eye --out reports/rgb.json
python scripts/check_paired.py --source-root reports/source --out reports/paired.json
python scripts/check_fixture.py --out reports/fixture.json
for file in ogbench rgb paired fixture; do
  cmp "reports/$file.json" "benchmarks/multi/$file.json"
done
```

If the clone is shallow, fetch the missing tag with `git fetch origin tag research-snapshot-v1`. The checks recompute action-array hashes, first hits, counts, paired differences and intervals. The separate eight-cube check also compares each initial-state and target digest and the visual and motion weights. These are audits of logged actions and outcomes. A new simulation run is a stronger test.

## Prepare Linux simulation

Use a separate checkout for generating new logs. Use Python 3.12 with a working EGL environment. The measured setup used PyTorch 2.8.0 with CUDA 12.8. The multi-object experiments use the [pinned JEPA4R and OGBench sources](../configs/sources.json) and a specific version of MuJoCo. Place the two overrides in `external/multiverse` so that loading `scripts/multi_env.sh` selects them only for this experiment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements/evaluation.txt -e .
python -m pip install --target external/multiverse --no-deps mujoco==3.3.7 dm-control==1.0.34
python tools/checkout.py JEPA4R ogbench
source scripts/multi_env.sh
python tools/artifacts.py fetch multi-models
python scripts/run_multi.py --count 2 3 --seeds 0 --tasks 1 --split dev --episodes 1 --tag smoke --blind --keep
```

That last command executes one development reset at each size with only current and goal RGB during execution. Each perception module was trained with offline state supervision. The results do not measure unsupervised learning from video alone.

## Native panels

For the standard input configuration, the policy receives a 224 × 224 image, an arm vector of length 19 and requested XYZ positions. It does not read live cube states. The visual arm observer in the separate `eye` configuration estimates the arm and extracts goals from the images instead. The `--keep` option retains all actions for verification.

```bash
source scripts/multi_env.sh
for mode in fiber linear; do
  python scripts/run_multi.py --count 2 3 4 --seeds 0 42 3072 --episodes 50 --split paper --mode "$mode" --tag "$mode" --keep
  python scripts/run_multi.py --count 8 --seeds 0 42 3072 --episodes 50 --split paper --mode "$mode" --strategy evidence --tag "$mode" --keep
done
python scripts/run_multi.py --count 2 3 --seeds 0 42 3072 --episodes 50 --split paper --tag eye --blind --keep
python scripts/check_multi.py double triple quadruple octuple
python scripts/check_multi.py double triple --tags eye
```

`paper` names the reset convention. These values come from our implementation. The five tasks use reset seeds `970000000 + 100000 × task + index`. Each task has indices 0 to 49. The arm-based series and the image-only diagnostic share resets. The [eight-cube extension](../fiber/multi/large.py) uses a camera pulled back by 10 cm from the two- and three-cube setup.

## Independent paired comparison

These starts use the base `870000000`, with ancillary sampling seeded at each reset. All four controllers use the same object selection, goal interface and placement logic. The comparisons isolate the controller in this setting. They do not isolate the value of every learned component. Use the current checkout for source checks on newly generated records.

```bash
source scripts/multi_env.sh
for seed in 0 42 3072; do
  python scripts/compare_cubes.py --method fiber affine linear state --seed "$seed" --episodes 50 --split check
done
python scripts/check_paired.py --out reports/paired.json
```

The primary cost is mean commands with timeouts charged 1,500. Each confidence interval resamples starts within each task while retaining all methods and fits of the same start.

## Precision fixture

The project-specific acceptance test requires a completion declaration and a withdrawn gripper during final scoring. The evaluation uses an 8 mm internal stopping threshold and measures whether every block stays within 10 mm of target throughout the final ten measurement steps. The image alignment procedure uses a background estimate from training images.

```bash
source scripts/multi_env.sh
for mode in fiber linear; do
  python scripts/fixture.py --count 4 --mode "$mode" --episodes 20 --seed 42 --split check --tag v2 --adapt --threshold 0.008 --keep
  python scripts/fixture.py --count 8 --mode "$mode" --episodes 20 --seed 42 --split check --tag v3 --adapt --threshold 0.008 --conditions clean combined --keep
done
```

These commands generate confirmation rows. The full [fixture audit](../scripts/check_fixture.py) also needs the historical development versions in `fixture-runs`. The release preserves the original failures.

## Train from public play

Use another clean training checkout with the same simulation setup. Skip downloading `multi-models` here. The data reader checks each archive against the [eight source hashes](../configs/multi-data.json) for the four sizes. The eight-cube data use shard 000. Do not download the entire 100-million-transition series. The RGB caches occupy approximately 18 GB before crops, source archives and temporary training arrays.

```bash
source scripts/multi_env.sh
python scripts/get_multi.py --count 2 3 4 8 --part 0
for spec in "2 16000 2500" "3 24000 2500" "4 35000 3500" "8 35000 3500"; do
  read -r count train_rows val_rows <<< "$spec"
  python scripts/multi_data.py --count "$count" --n "$train_rows"
  python scripts/multi_data.py --count "$count" --n "$val_rows" --val
done
python scripts/multi_crop.py --count 2 3 4 8
for seed in 0 42 3072; do
  python scripts/train_pose.py --seed "$seed" --counts 2 3
  python scripts/train_pose.py --seed "$seed" --counts 4 8 --steps 12000 --bs 768 --save "models/dense_$seed.pt"
  python scripts/train_arm.py --seed "$seed"
  python scripts/train_grip.py --seed "$seed" --count 3
  python scripts/train_grip_control.py --seed "$seed"
done
python -m fiber.multi.responses
python -m fiber.multi.calibration
```

The two pose models learn from labelled image crops at their respective camera settings. The [arm estimator](../fiber/multi/arm.py) uses Double and Triple play. The [motion model](../fiber/multi/grip.py), state-only training control and [affine fit](../fiber/multi/responses.py) use Triple play. The [background calibration](../fiber/multi/calibration.py) uses the four-cube RGB cache. A newly trained checkpoint can differ numerically across runtimes, so the archived weights remain the reference for exact file comparisons.
