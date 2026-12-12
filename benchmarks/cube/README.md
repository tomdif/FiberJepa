# What changes when we remove the Cube training objectives?

[19,800 trials](trials.csv) · [Numbers and paired differences](summary.json) · [Analysis](../../experiments/cube/analyze.py) · [Action arrays](https://github.com/tomdif/FiberJepa/releases/download/research-v1/cube-commands.zip) · [Original evaluations](https://github.com/tomdif/FiberJepa/releases/download/research-v1/cube-runs.zip)

The binary task saturates. On 1,000 reserved source episodes the full model and two of its controls each solved **3,000 / 3,000** attempts across three fits. The remaining control missed once. Learning to predict the future representation helped recover the demonstrator's commands. The correction at inference had a much smaller effect and slightly increased mean absolute error.

## Experiment

The [single-cube predictor](../../fiber/neural.py) has 2,655,791 parameters. It sees a current RGB image, the image 25 commands ahead, and a history of up to five preceding commands. Both images are resized to 112 × 112. Training uses 1,255 source episodes after exclusions from the first 400,000 frames. Training seeds are 0, 42 and 3072. Every model predicts five consecutive blocks of five commands and can replan once at step 25. The simulator provides reset and grading information only to the evaluator.

| System | Training | Corrections after prediction |
|---|---|---:|
| Fiber | Full objective with displacement alignment, state and representation prediction, and demonstrated commands | 2 |
| Unprojected | Same frozen weights as Fiber | 0 |
| Aligned | Retrained with displacement alignment and command prediction. Drops the explicit state and representation tracking losses, including the terminal terms. | 0 |
| Inverse | Retrained for command prediction without the alignment or explicit tracking losses | 0 |

All systems retain the variance and covariance regularizer. Gradient signals from command prediction can still reach the internal dynamics. The full versus aligned comparison changes several losses. It cannot isolate a single term.

## Reserved audit

The [sampler](../../fiber/data.py) selects one start in each of 1,000 separate episodes outside the fit prefix. A success is the environment's first terminal hit. A miss contributes 50 commands to the mean. All successful attempts here finished within the first 25 commands.

| System | By 25 | By 50 | Mean commands | First command MAE | Plan MAE | Plan RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Fiber | 3,000 | 3,000 | 11.119 | 0.08065 | 0.12612 | 0.22615 |
| Unprojected | 3,000 | 3,000 | 11.123 | 0.08062 | 0.12607 | 0.22617 |
| Aligned | 3,000 | 3,000 | 11.112 | 0.08504 | 0.13146 | 0.24770 |
| Inverse | 2,999 | 2,999 | 11.139 | 0.08794 | 0.13528 | 0.25508 |

For each plan we compare all 25 proposed commands with the five-dimensional recorded expert actions, even when the environment terminates early. The demonstrator is one valid continuation. Other actions can still solve the task. The first-command statistic averages the absolute errors over just the first five scalar values. Plan MAE averages all 125 absolute errors. Plan RMSE takes the square root after averaging their squared errors over all trials.

- Adding the full set of tracking losses to Aligned reduced plan MAE by 0.00538, with a descriptive paired 95% interval of 0.00364 to 0.00719.
- Adding displacement alignment to Inverse reduced MAE by 0.00383, interval 0.00246 to 0.00522.
- Applying the terminal corrections to Unprojected raised MAE by 0.000044, interval 0.000033 to 0.000055.

These exploratory intervals resample whole audit episodes 20,000 times, preserving each set of three fitted predictors. They lack a correction for multiple comparisons. One timeout gives very little information about differences in underlying task success.

## What the archive verifies

The four arms also completed all trials in each of three earlier panels. Each arm ran 900 times on the familiar [public draws](../standard/README.md), 150 times on the 50-start LeWM draw and 900 times on the 300-episode held-out test. Source episodes can overlap across the two public panels. The [stricter CLEAR experiments](../clear/README.md) retrain with different episode restrictions.

The original evaluation stored a digest of each 50-command stream after zero padding. We regenerated the initial plans with the same checkpoints, image preprocessing and batch size of five. **19,799 of 19,800** regenerated streams have the original SHA-256. Matching a digest after an early hit verifies only the executed prefix and the padding. The remaining predicted suffix comes from the regenerated plan.

The one difference is the Inverse timeout at training seed 3072, episode 3008, step 9, source row 604617. Its live replan depends on the simulator's rendered image after 25 commands. Four further resets produced identical first plans, four different image digests at replanning, and four timeouts. The saved 50-command example is a reconstruction. We kept the original failure and digest. No regenerated grade replaces an original observation.

## Reproduction

Check the table with NumPy alone, then optionally verify all commands, checkpoint identities and grades from the downloaded archives.

```bash
python -m experiments.cube.analyze
python tools/artifacts.py fetch cube-runs cube-commands
python -m experiments.cube.analyze --archives
```

For an independent error calculation, prepare the [standard environment](../../docs/standard.md#environment-and-data) and download just Cube.

```bash
source scripts/env.sh
bash scripts/get_full.sh cube
python -m experiments.cube.analyze --archives --expert
```

To regenerate the plans, fetch the original weights and run the command below in a fresh output directory. Strict action-digest checks are sensitive to GPU arithmetic, library versions and batch size. The original archive is the reference for the numerical audit.

```bash
python tools/artifacts.py fetch standard-models cube-controls cube-runs
python -m experiments.cube.actions --out reports/regenerated-cube
```

For a full retraining run, use a separate checkout with the same data and no downloaded outputs. The [training](../../scripts/train_neural.py) and evaluation programs write fixed paths.

```bash
source scripts/env.sh
python scripts/small_rgb.py cube
for seed in 0 42 3072
do
  for arm in full aligned inverse
  do
    python scripts/train_neural.py --task cube --seed "$seed" --variant "$arm"
  done
  bash scripts/cube_panel.sh "$seed"
  bash scripts/cube_controls.sh "$seed" fiber unprojected aligned inverse
done
```
