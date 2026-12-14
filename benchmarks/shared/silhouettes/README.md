# When a smaller object changes the predicted turn

**[Read the fresh control results](results.md)** · 125,952 attempts · [Protocol](protocol.md) · [Individual outcomes](outcomes.csv)

**On 32 practice goals the model misread the short T's change of angle by 57.34° on average. A correction to the orientation estimate reduced this to 1.37°.** The corrected model still forecast the wrong effect from most of the supplied pushes. It also had trouble with the L, despite reading its turn to within a degree on average. The two errors require separate tests.

[Per-push measurements](contact.json) · [Practice generator](../../../experiments/shared/silhouette_pilot.py) · [Diagnostic](../../../experiments/shared/silhouette_probe.py) · [Proposed orientation fix](../../../fiber/harmonic.py) · [Tests](../../../tests/test_harmonic.py)

## Test the predictor with the correct commands in hand

The [unscored development set](../outlines/design.md) contains eight image pairs per body and motion type. All 96 goals come with a 25-command path that reaches the target in the simulator. For this diagnostic alone, give the action-conditioned predictor that known sequence. Read the current and goal images. First check whether the relative rotation measured from these images agrees with the actual change. Then roll the local model forward 25 commands with no intervening pictures and measure its error against its own visual target. No policy chooses a path here.

The table averages absolute rotation errors and Euclidean distance errors for each body across 32 cases and three fits. Position is measured at the estimated region center in 512-unit table coordinates. The supplied action sequence, the true rotation and the physics are used only for this diagnostic. Forecasts use measured visual features and requests. All fits use the same cases.

| Shape | Local model and angle reader | Image turn error | Forecast turn error | Pusher error | Block error |
| --- | --- | ---: | ---: | ---: | ---: |
| T | Original | 0.33° | 47.13° | 1.00 | 56.59 |
| T | Continued | 0.33° | 21.92° | 1.00 | 24.65 |
| T | Continued with correction | 0.33° | 21.92° | 1.00 | 24.65 |
| Short T | Original | 57.34° | 82.36° | 1.11 | 92.41 |
| Short T | Continued | 57.34° | 85.42° | 1.11 | 85.99 |
| Short T | Continued with correction | 1.37° | 59.10° | 1.11 | 85.68 |
| L | Original | 0.96° | 75.02° | 1.01 | 102.44 |
| L | Continued | 0.96° | 66.96° | 1.01 | 93.73 |
| L | Continued with correction | 0.96° | 66.96° | 1.01 | 93.73 |

The original and continued predictors come from [Combined](../combined/controller.md) and [the longer training run](../rollout/README.md). The correction is a separate development change outside the frozen [Unified v2](../unified-v2/README.md) evaluation. It adds no parameters, keeps the palette and region assignments, and does not read a shape ID. These are pilot measurements made while developing the fix. They cannot establish a success rate, a transfer advantage or a result for Unified v2.

## Why can the measured angle jump by 120°?

The third complex image moment rotates three times as fast as the object. Dividing its phase by three gives three possible orientations a third of a turn apart. The existing reader uses a coarse direction from two different moments to choose one of them. When that direction lies between two choices, a small change in pixels can flip the selected angle.

The new reader checks the alignment of the measured third moment and the cube of the coarse direction. If their phases differ by more than 120°, reverse the coarse direction before the usual refinement. Rotating the input adds the same phase to both sides, so the check itself is invariant to rotation. This convention still has boundaries. Low contrast, occlusion, nearly symmetric shapes and weak visual moments can still give poor angles. A frame that is stable within one shape need not tell a predictor trained on a different shape how contact works.

## Reproduction

Use the [native environment](../../../requirements/evaluation.txt) for regenerating the practice inputs. The first command audits the committed values without a simulator. The remaining commands regenerate all 96 demonstrations, compare their frame hashes, and rerun the predictors on CPU.

```bash
python -m experiments.shared.silhouette_probe verify
python tools/artifacts.py fetch unified-hindsight unified-rollout-models
python -m experiments.shared.silhouette_pilot
python -m experiments.shared.silhouette_probe rebuild
```

## Extra experience and controls

The [practice generator](experience.md) produced 65,536 pushes and 1,638,400 commands. The camera encoder processed 1,703,936 images including the resets. A reported contact occurred in 65,379 trajectories, over 698,455 simulation steps. We retained the other 157 trajectories too. The nearest match to the four sorted rectangle side lengths of each evaluation body still differed by at least 0.692 table units in one dimension. The new training collection deliberately includes similar bodies.

[Training plan](training.md) · [All commands and resets](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-silhouettes-training.zip) · [Archive manifest](../../artifacts/unified-silhouettes-training.json) · [Per-batch camera and feature digests](camera.json)

A second host independently replayed all 65,536 practice trajectories. All 128 groups reproduced the recorded frame and contact digests. The [receipt](independent.json) lists the software versions and each comparison. This checks data generation, without measuring model accuracy.

The download stores numerical inputs and image checksums. Use the pinned simulator to regenerate the RGB frames. The learner uses only the measured visual features and commands. To check the collection without a simulator, run the following commands.

```bash
python tools/artifacts.py fetch unified-silhouettes-training
python -m experiments.shared.silhouette_evidence verify
python -m experiments.shared.silhouette_evidence resample
python -m experiments.shared.silhouette_cases audit
python -m experiments.shared.silhouette_retain --offline
```

The archive check verified every byte of all 128 files against the release and the camera ledger. In an additional resampling check on Apple silicon with NumPy 2.2.6 all commands and seeds matched the Linux run exactly. Arithmetic in the generator gave differences up to 8.89 × 10⁻¹⁶ for the physical parameters and 1.71 × 10⁻¹³ for the initial states. Exact replay uses the stored doubles. The original production check (`python -m experiments.shared.silhouette_cache raw`) requires bitwise equality even for computed doubles and fails on this Mac. The portable verifier preserves the exact file and camera hashes.

To repeat training, start from a clean output directory with the [original caches](../hindsight/README.md#reproduction), [additional training windows](../rollout/README.md#reproduce) and [evaluation environment](../../../requirements/evaluation.txt). Allow about 65 GB of local space for images and measurements in addition to the earlier training caches. Exact feature hashes can depend on the recorded GPU and software.

```bash
python tools/artifacts.py fetch unified-v2-models
python -m experiments.shared.silhouette_evidence replay --save-rgb
python -m experiments.shared.silhouette_cache raw
python -m experiments.shared.silhouette_cache encode
python -m experiments.shared.silhouette_cache cache
for seed in 0 42 3072
do
    for condition in repeat varied signed
    do
        python -m experiments.shared.silhouette_fit "$condition" --seed "$seed"
    done
done
```

The [new physical tasks](tasks) include 2,048 pushing tasks selected from 178,639 draws, 1,024 navigation tasks and 1,024 archive examples. Each of 512 L-shaped goals has a mirror test. [Independent replay](../../../experiments/shared/silhouette_mirror.py) recovered the same first success for all 512 mirrored reference paths. These are checks on the evaluator. They do not measure policy performance.

## Predictions on the 96 development goals after training

We updated the contact predictor for 16,384 steps per fit, keeping the other weights fixed. The earlier diagnostic supplied the exact same demonstrated commands. A forecast counts as close here when its center error is below 20 units and its rotation error is below 20°. Each column has 96 predictions across three fits of 32 goals. These are development cases.

| Model | T | Short T | L |
| --- | ---: | ---: | ---: |
| Unified v2 | 69 | 2 | 1 |
| Orientation fix | 69 | 3 | 1 |
| Extra training on familiar pushes | 72 | 3 | 0 |
| Varied practice shapes | 70 | 13 | 18 |
| Varied shapes and signed features | 75 | 15 | 42 |

The last model cut the mean L rotation forecast error from 66.96° to 23.55°. It still missed 81 of 96 short-T endpoints. This diagnostic supplies an expert path. It cannot tell us whether a planner will find a good one.

[Per-example forecasts](forecast.json) · [Training traces and digests](fits.json) · [Nine updated checkpoints](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-silhouettes-models.zip) · [File inventory](../../artifacts/unified-silhouettes-models.json)

The [fresh comparison](protocol.md) fixes 204 runs and 125,952 attempts before collection. The [registration](lock.json) covers code, tasks, policy construction and weights. Run these commands to check the compact evidence, then reconstruct the comparisons with the downloaded models.

```bash
python -m experiments.shared.silhouette_models report
python -m experiments.shared.silhouette_lock verify
python tools/artifacts.py fetch unified-v2-models unified-silhouettes-models
python -m experiments.shared.silhouette_models weights
python -m experiments.shared.silhouette_models check
python -m experiments.shared.silhouette_lock weights
```
