# Same 16 DROID demonstrations, four ways to predict the path

**Fiber averaged 0.5310 in offline path skill.** The strongest released planner in this rerun, H-JEPA at two levels, averaged 0.3823. On a clip-by-clip basis Fiber scored higher on eleven and lower on five. The small public set, different training objectives, and the [failure on nearly stationary recordings](README.md#results) matter for interpreting this result.

[Clip scores](reference-clips.csv) · [Summary](reference-summary.json) · [Weights used and solver statistics](reference-runs.json) · [File hashes](../artifacts/solver-droid.json) · [Predicted actions](https://github.com/tomdif/FiberJepa/releases/download/research-v1/solver-droid.zip)

## What the scores mean

A start image and end image define the problem. The model or optimizer returns 36 commands without seeing any intermediate outcome. We accumulate XYZ increments, measure discrete Fréchet distance from the recorded path and scale by the error of staying still. A skill of one is a perfect Cartesian path match. Staying still scores zero. The measure can be negative and ignores gripper state and arm orientation. No predicted command was executed on a physical robot.

| System | Seed 1 | Seed 1000 | Seed 10000 | Rerun mean | Paper mean | Mean distance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fiber, full | 0.55860 | 0.49533 | 0.53912 | **0.53102** | — | 0.180 m |
| H-JEPA, two levels | 0.37606 | 0.36982 | 0.40111 | 0.38233 | 0.3842 | 0.226 m |
| HWM, two levels | 0.36098 | 0.39246 | 0.31599 | 0.35648 | 0.3565 | 0.237 m |
| LeWM with inverse dynamics | 0.31398 | 0.32799 | 0.36507 | 0.33568 | 0.3357 | 0.240 m |
| H-JEPA, alternate level-two rate | 0.33385 | 0.35812 | 0.35008 | 0.34735 | — | 0.240 m |

The [paper table in the release](https://github.com/kevinghst/H-JEPA/blob/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7/docs/RESULTS.md#droid-planning-figure-9b) reports values multiplied by 100. HWM and LeWM match to published precision. H-JEPA is lower here by 0.00187 in skill. We do not know why. The primary settings followed the [published command and YAML](README.md#reference-solver-settings), including 0.3 for the second level. The alternate 0.01 from the source comment used the same checkpoints in a separate run. Primary solvers ran on an A100 with PyTorch 2.7.1 and CUDA build 12.6. The alternate run first used an RTX PRO 6000 and PyTorch 2.7.1 with CUDA build 12.8. We repeated the alternate rate on the same A100 build as the primary run.

## Repeating the alternate rate across GPUs

All 144 plans changed in at least one float. The largest difference in one XYZ increment was 0.0000001845 m. The alternate score was 0.3473511292 on the RTX PRO 6000 and 0.3473511243 on the A100. The largest absolute change in the skill of a single plan was below 0.000001. Thus the lower score at the alternate rate also appears with the hardware and build held fixed. This check concerns that one setting and leaves the difference from the primary paper value unexplained. The repeat adds no new clips.

[Matched measurements](crossbuild.json) · [Second set of plans and metadata](../artifacts/droid-crossbuild.json) · [Verification code](../../experiments/references/crossbuild.py)

```bash
python tools/artifacts.py fetch solver-droid droid-crossbuild droid-runs
python -m experiments.references.crossbuild
```

## Paired changes

| Fiber minus | Higher / lower clips | Mean change | Paired 95% interval | Mean change after dropping any one clip |
| --- | ---: | ---: | ---: | ---: |
| H-JEPA | 11 / 5 | +0.14869 | +0.05537 to +0.25911 | +0.10837 to +0.16616 |
| HWM | 13 / 3 | +0.17454 | +0.07492 to +0.28992 | +0.13485 to +0.19393 |
| LeWM | 13 / 3 | +0.19534 | +0.09410 to +0.30581 | +0.16140 to +0.21486 |
| H-JEPA, alternate | 12 / 4 | +0.18367 | +0.09106 to +0.29343 | +0.14338 to +0.19962 |

For each reference method we averaged over optimizer seeds 1, 2 and 3 within each checkpoint. Fiber makes a single deterministic prediction per fit. We averaged the three fits per clip before differencing, then resampled whole clips in pairs 50,000 times. Intervals are marginal percentile intervals, conditional on those weights and optimizer seeds. All 576 optimizer runs cover just 16 source clips.

This compares complete systems. Fiber learned on recorded image and action sequences to predict paths directly. The other systems optimize plans using learned world models. Training, inference budgets and architectures differ. A separately trained Fiber control without two predictive losses scored 0.5172, close to the full model. Attribution to the latent objective alone remains open. See [the original protocol and wider samples](README.md).

## Reproduction

The first check uses the compact tables. The full check reconstructs all 576 predictions and 48 Fiber evaluations from the recorded actions, verifies the per-clip reference motions and rechecks the source checkpoint identities.

```bash
python -m experiments.references.analyze droid
python tools/artifacts.py fetch solver-droid droid-runs
python -m experiments.references.analyze droid --traces results
```

To spend the compute again, start from a fresh working copy with the Fiber `droid-runs` archive only. The [reference runner](../../scripts/reference_h.py) loads the pinned upstream checkpoint objects using a reviewed class list. The evaluation-only download below omits training shards. Follow the upstream terms for DROID and the model releases.

```bash
bash scripts/setup_hjepa.sh
source scripts/hjepa_env.sh
export PYTHONPATH="$PYTHONPATH:$PWD/research/H-JEPA/h_jepa"
python scripts/get_droid.py --max-shards 0
python scripts/get_hweights.py droid
python scripts/reference_h.py droid
python scripts/reference_h.py droid --secondary-droid-hjepa
python -m experiments.references.collect droid --destination scratch/references
```

The [collector](../../experiments/references/collect.py) checks each of the 36-step reference sequences and grasp indices against the released Fiber panel. It keeps the commands, aggregate measures, identities and solver profiles. Local directories, videos and third-party model objects are excluded. Timing fields and archive hashes can change on a fresh run. The strict archive audit above is for the released records.
