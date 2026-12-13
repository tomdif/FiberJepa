# Should the robot remember its last job?

**Usually start fresh when grip can change.** Memory within a push helped in the [earlier experiment](../transfer/README.md). Carrying evidence to the *next object* was a different decision. Keeping all the old evidence helped by **1.51 percentage points** if grip stayed the same. When it changed silently, success fell from **83.99% to 73.88%**. Waiting for similar motion limited the damage but gave no clear overall gain at the registered 50% change rate.

[Protocol fixed before scoring](protocol.md) · [Input hashes](lock.json) · [All 286,720 attempts](attempts.csv) · [Exact results by grip, fit and pair](summary.json) · [7,168 raw batches](https://github.com/tomdif/FiberJepa/releases/download/research-v1/slip-continuity.zip) · [File hashes](../../artifacts/slip-continuity.json)

## What changed

We collected 10,240 first jobs, of which 8,600 succeeded. Every target used a different shape, goal, camera and start. Each of three models used the same first 12 controls and 13 visual observations from the previous job, including unsuccessful jobs. That log supplies a 16-value memory with a weight. The robot never receives the coefficient of friction or an indicator of whether it changed.

Each target has 25 commands, including the ten consecutive correct poses needed to succeed. Reset has one trial per target and fit. The other four rules have two trials each with different histories. There are 30,720 target attempts per row and 276,480 in total. Acquiring both jobs from scratch costs 50 commands per pair. The target budget excludes commands used to gather previous evidence.

| Previous evidence | Grip | Fit 0 | Fit 42 | Fit 3072 | Solved | Rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Reset | Either | 8,611 | 8,591 | 8,599 | 25,801 | 83.99% |
| Carry everything | Same | 8,767 | 8,759 | 8,739 | 26,265 | 85.50% |
| Carry everything | Changed | 7,556 | 7,585 | 7,554 | 22,695 | 73.88% |
| Fade as evidence arrives | Same | 8,747 | 8,736 | 8,726 | 26,209 | 85.32% |
| Fade as evidence arrives | Changed | 8,355 | 8,340 | 8,342 | 25,037 | 81.50% |
| Wait for motion | Same | 8,624 | 8,634 | 8,627 | 25,885 | 84.26% |
| Wait for motion | Changed | 8,088 | 8,048 | 8,077 | 24,213 | 78.82% |
| Wait for similar motion | Same | 8,632 | 8,617 | 8,633 | 25,882 | 84.25% |
| Wait for similar motion | Changed | 8,578 | 8,581 | 8,555 | 25,714 | 83.70% |

## Five tests fixed in advance

The intervals resample the 128 pairs of settings jointly 100,000 times. The two grip values, all starts and all fits travel together. Each comparison uses a two-sided 99% interval to control family error at 5%. A recovery is a miss in the second arm that the first solved. The mixture pairs both histories with one shared reset, so it has 61,440 comparisons.

| Difference | Points | Interval | Recoveries | Losses | Criterion met |
| --- | ---: | ---: | ---: | ---: | --- |
| Carry vs reset, same | +1.51 | +1.14 to +1.91 | 827 | 363 | Yes |
| Similar vs reset, same | +0.26 | +0.04 to +0.49 | 342 | 261 | Yes |
| Similar vs wait, changed | +4.89 | +4.22 to +5.59 | 1,718 | 217 | Yes |
| Similar vs reset, changed | −0.28 | −0.48 to −0.10 | 178 | 265 | Yes, loss under one point |
| Similar vs reset, half changed | −0.01 | −0.17 to +0.15 | 520 | 526 | **No** |

The changed-grip comparison passed its one-point tolerance while still showing a small loss. A 50% change rate is an experimental choice. Applying this rule in the field would require evidence about the frequency and magnitude of actual changes. These are simulations of hidden grip in the Tempo family. We keep this experiment separate from the [shared four-task policy](../../shared/policy.md).

## Reproduce

The scoring process checked the previous-job encodings, first-command invariance to the hidden grip, and the simulated motion and grades by replay. The compact analysis checks the full outcome table. The last command needs the same [visual fits](../README.md) and [simulation environment](../../../docs/push-t-pro.md).

```bash
python -m experiments.slip.continuity_report
python tools/artifacts.py fetch slip-continuity
python -m experiments.slip.continuity_report --traces results/slip/continuity
python -m experiments.slip.continuity replay
```
