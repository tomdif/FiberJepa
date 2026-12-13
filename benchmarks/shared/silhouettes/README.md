# When a smaller object changes the predicted turn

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
