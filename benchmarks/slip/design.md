# Can Fiber infer grip from what moved?

Consider pushing a box off center. If the contact slips, the finger can slide along its edge. With more grip the same stroke may rotate the box. A camera can reveal that difference after a push. What matters for planning is whether that observation changes the best **next** push.

[Training data](../../experiments/slip/collect.py) · [Impulse measurement](../../experiments/slip/meter.py) · [Model](../../experiments/slip/model.py) · [Training](../../experiments/slip/fit.py) · [Controller](../../experiments/slip/controller.py) · [Development evaluation](../../experiments/slip/pilot.py)

This is a development design. The [original camera transfer test](../tempo/protocol.md) stays at its original coefficient of 0.3. The new test changes one physical parameter in an independent run. Success on either task is simulator evidence.

## What the friction setting changes

We use the active contact solver from [JEPA Dojo](https://github.com/halcdev/jepa-dojo/blob/24f06e93ef572a6c72ff5e7ee66b9609aec57e1b/jepa_dojo/pusht_pro/warp_sim.py). At a contact the magnitude of the sideways impulse is limited to the friction coefficient times the compressive impulse. The coefficient applies at the fingertip and the walls. We do not vary the support surface, gravity, adhesion or material compliance. A rigid push supplies compression and shear. This experiment measures no tensile force.

For training, a temporary copy of the pinned kernel records four sums over a command's substeps and simultaneous contacts. These are fingertip normal impulse, signed tangential impulse, summed absolute tangential impulse, and wall normal impulse. Tangent signs use the solver's orientation at each contact. The absolute sum can exceed the magnitude of the signed sum if the direction changes. All are in simulator units. The readings are impulses integrated over time. No claim of calibrated pressure in pascals or force in newtons is intended.

Only the original solver advances the scene and produces the rendered frames. On every transition we compare the original outputs with the duplicate, including the fingertip position, fingertip velocity and object pose. The collector rejects any nonzero discrepancy. It also verifies the friction bound and exact recovery of the original image measurements at 0.3.

## Identical practice commands

Use [Tournament practice](../tempo/tournament/README.md), groups 0–255 for fitting and 960–1023 to check forecasts. Each has 24 starts and eight sequences of 21 actions per start. Replay each sequence unchanged at 0.025, 0.125, 0.3, 0.55 and 1.05. The full plan calls for 307,200 trajectories with 6,451,200 transitions. These are 7,680 distinct starting puzzles. The original commands were chosen in the 0.3 environment. After the first grip-dependent motion, identical commands can encounter different poses. This is an open-loop perturbation of a whole trajectory.

We measure the next visible pose after each command. A frozen Tempo predictor also forecasts the same step. The learner compares measured and predicted fingertip motion, object translation, angle and the finger's displacement in the object's local frame. It converts those discrepancies into 16 numbers and a confidence weight. Stationary images contribute zero. A weighted average, shrunk toward zero before much motion is visible, summarizes past contacts. This memory is reset before every episode.

During training a shifted cumulative sum excludes the current transition from its own prediction. Online, the planner updates its memory once from the latest real observation before considering a new action. All 384 candidate paths at a decision share that memory. Imagined observations cannot accumulate evidence of grip. The deployable input is still a goal image followed by current images.

## What isolates each training signal?

All six fits use the same 93,647-parameter addition, initialization, 16,000 update schedule, frozen visual predictor and sampled batches of 192 full sequences. The model predicts a correction to the visual dynamics in a contact frame, a residual for the predicted next embedding, and four contact outputs. We keep the architecture fixed when a loss is disabled. The normal-only branch has the same normal loss weight as the full branch.

| Fit | History | Additional next embedding loss | Extra training targets |
| --- | --- | --- | --- |
| `static` | No | Yes | None |
| `visual` | Yes | Yes | None |
| `pressure` | Yes | Yes | Compressive impulse |
| `shear` | Yes | Yes | Compressive impulse, signed and absolute shear, absolute shear divided by normal load |
| `motion` | Yes | No | Same impulse targets as `shear` |
| `label` | Yes | Yes | Friction coefficient |

The contact terms supervise both the next prediction and the interpretation of an observed transition. The wall sum is retained for diagnostics. We train with no simulator positions as targets in this addition. The `motion` control keeps the frozen predictor, which was already trained with a future embedding objective. This contrast can test the additional objective only. The `label` fit sees the coefficient as a training target. No controller receives it at deployment.

## Development test

Draw 510946253 supplies 16 new outline and camera pairs with 40 starts each. Use the same RNG for a given pair at every grip level. Replan on each of 25 commands and judge ten consecutive correct post-command poses. The center must be within 20 world units and the angle within 20 degrees. At 0.055, 0.19, 0.42 and 0.83 the coefficients lie between training values. Keep the familiar 0.3 result separate. Each episode keeps one coefficient throughout. First-contact predictions have no direct material cue. An improvement before that point could arise from exposure to the broader training distribution.

Compare `shear` with `pressure` to ask about sideways information, with `visual` to ask about contact targets and with `static` to check the full change. Check that a zero correction reproduces Tempo. Reusing these development results for design precludes treating them as confirmation on fresh starts.

## Reproduce

From the [CUDA setup](../../docs/push-t-pro.md#2-prepare-a-linux-environment), use empty output directories. The first compilation of the duplicate kernel can take several minutes. Practice and predictive weights are supplied separately.

```bash
python tools/artifacts.py fetch tempo-tournament tempo-models
python -m experiments.slip.collect
python -m experiments.slip.collect --verify-only
python -m experiments.slip.fit static visual pressure shear motion label
python -m experiments.slip.pilot tempo static visual pressure shear motion label
python -m experiments.slip.pilot --verify-only tempo static visual pressure shear motion label
```
