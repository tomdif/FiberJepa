# When should a robot forget the last object?

Imagine the robot has just pushed a rubber block. Its next job begins with a new outline and a different camera angle. If the surface still grips like rubber, the previous push is useful. If it now slides, the same expectation can spoil the first attempt.

**Full carry-over gained 43 successes when grip stayed the same and cost 265 when grip changed.** Rapidly fading the old estimate gained 49 in the first case and cost 66 in the second. This exploratory pilot used one fit and reused the 16 [grip development groups](../pilot/README.md). We looked at intermediate development counts before evaluating further designs.

[17,920 attempts](attempts.csv) · [Paired estimates](summary.json) · [Complete trials](../../artifacts/slip-calibration.json) · [Memory controller](../../../experiments/slip/reuse.py) · [Check the records](../../../experiments/slip/reuse_report.py)

## What travels between tasks

For each starting puzzle we take the same row from the group eight places away, wrapping at 16. This changes the task, object outline and view. A frozen visual model reads the **first 12 observed moves** of that earlier task. It produces 16 accumulated values and a weight. It cannot read a coefficient, final grade or simulator pose. The donor has either the same contact grip or the other member of a pair, 0.055 vs 0.83 and 0.19 vs 0.42. We test both directions.

Each new task uses 25 commands. A success requires ten consecutive post-command observations within the position and orientation tolerance. The 12 donor actions have already occurred in another 25-command job. If collected exclusively for calibration, they would increase the action cost from 25 to 37. No method gets additional target actions. Every target starts with a new pose and no within-task memory.

| Starting rule | Same grip, successes | Changed grip, successes | Same grip vs reset, points | Changed grip vs reset, points |
| --- | ---: | ---: | ---: | ---: |
| Reset | 2,175 / 2,560 | 2,175 / 2,560 | — | — |
| Keep old evidence | 2,218 | 1,910 | +1.68 | −10.35 |
| Compare forecast errors | 2,216 | 2,098 | +1.60 | −3.01 |
| Fade quickly | 2,224 | 2,109 | +1.91 | −2.58 |

The reset result is shared. It matches the original visual controller on every action, observed frame measurement, pose and outcome. In the full carry condition, the new evidence accumulates normally while the original sum remains. The other rules cap the donor at three effective observations. Guard compares errors of models with and without old evidence on the command actually executed. Fade reduces prior weight exponentially as new evidence accumulates. Both rules change several things at once. Their comparison does not isolate the value of error feedback.

Averaging both directions of each transfer and resampling the eight paired groups gives a descriptive 95% interval of +1.25 to +2.58 points for fading with the correct grip. With a changed grip the interval is −3.67 to −1.56 points. The simulator applies the same coefficient to fingertip and wall contacts. This is a test of visual adaptation to a specific hidden quantity. It gives no estimate of transfer between real materials.

## Reproduction

```bash
python -m experiments.slip.reuse_report
python tools/artifacts.py fetch slip-pilot slip-calibration
python -m experiments.slip.reuse_report --traces results/slip/calibration
python -m pytest tests/test_slip_reuse.py -q
```

To run the controller again, set up the [original grip pilot](../pilot/README.md) and its models on CUDA. Run `python -m experiments.slip.reuse_pilot --out scratch/carry`. The runner checks physical replay, verifies the exact memory source, and tests the reset control. The offline audit checks the prior and first command across fixed-donor trials, even when the target friction changes.
