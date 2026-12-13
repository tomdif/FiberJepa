# Five extra moves on 5,120 fresh puzzles

Tempo completed **87.14% by command 25**. A policy that could change its timing when the deadline looked out of reach completed **99.16% by 30** and **99.88% by 40**. The ten-frame hold stayed in place at every budget. At 25 commands the last possible entry is move 16. At 30 it is move 21.

[Protocol fixed before evaluation](protocol.md) · [Lock](lock.json) · [Starts](cases.csv) · [Attempt ledger](attempts.csv) · [Statistics](summary.json) · [File digests](../../artifacts/tempo-extensions.json) · [Trajectories](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-extensions.zip)

## What did the planned test find?

The preregistered question was whether changing the brake in response to ongoing rotation helped at move 30. **Inconclusive.** Spin solved 15,125 attempts and Grace solved 15,123. Two starts improved and none regressed. The mean gain was 0.0130 percentage points with a 95% interval from **0 to 0.0326**. The protocol required a lower endpoint above zero. Two outline and camera pairs gained, 126 tied and none declined. The two-sided sign test gives p = 0.50.

The larger change came from adjusting the planned time of arrival. These comparisons were recorded in advance as exploratory. We would have to confirm a selected rule on other starts to estimate its advantage without selection.

## How far does the same budget go?

Every cell counts successes out of 15,360. We ran 40 commands on each attempt, with each cutoff graded on its own prefix. Each rule used 128 outline and camera pairs, 40 starts per pair and the same three fixed fits. The last columns count distinct starting puzzles where all three fits failed, out of 5,120. The models saw only goal and current images. We reran the commands in the simulator to check every trajectory.

| Rule | By 25 | By 30 | By 40 | All failed at 30 | All failed at 40 |
| --- | ---: | ---: | ---: | ---: | ---: |
| check | 13,385 (87.14%) | 15,193 (98.91%) | 15,335 (99.84%) | 23 | 1 |
| grace | 13,384 (87.14%) | 15,123 (98.46%) | 15,333 (99.82%) | 36 | 2 |
| rare | 13,385 (87.14%) | 15,231 (99.16%) | 15,342 (99.88%) | 19 | 2 |
| recovery | 13,376 (87.08%) | 15,056 (98.02%) | 15,343 (99.89%) | 50 | 2 |
| spin | 13,385 (87.14%) | 15,125 (98.47%) | 15,332 (99.82%) | 36 | 2 |
| strict | 13,384 (87.14%) | 14,678 (95.56%) | 15,113 (98.39%) | 122 | 25 |

- **Strict** follows Tempo through move 25 before reopening the search. **Recovery** can do this after move 16.
- **Grace** protects a possible hold while allowing a late push toward a new deadline. **Spin** adjusts braking if the piece is rotating away.
- **Rare** can shift its aim five commands later if the predicted chance of making the strict deadline falls below 0.2%. **Check** uses a less restrictive threshold and checks the candidate forecasts before switching.

The Rare rule differed from Strict within the first 16 commands in 1,801 attempts. At 25 it gained one success and lost none. At 30 it gained 558 and lost five, or +3.60 points [3.11, 4.11]. It reached 5,077/5,120 on each fit, with 5,043 puzzles solved by all three. Its overall 30-command rate has a 95% interval of 98.95% to 99.36%. By 40 it still had 18 failed attempts across 14 distinct starts.

## Why the strict runs failed

Of Strict's 1,976 failures by 25, **1,452 entered too late** to hold for ten observations. Another **507 never entered** within the limit. Only **17** entered in time and then failed to complete the hold. Changing a stopping rule can recover some marginal cases. Most of the remaining problem comes earlier, while the finger is approaching, pushing or rotating the piece.

## Paired comparisons

Each cell reports the gain in percentage points with a 95% interval. We average paired differences within each shape and camera pair and resample whole pairs 100,000 times. Intervals condition on these three fits, this generator and this simulator. Only Spin minus Grace by 30 is primary. Other intervals are unadjusted, and an observed tie does not establish equivalence.

| First minus second | By 25 | By 30 | By 40 |
| --- | ---: | ---: | ---: |
| check − spin | 0.000 [-0.052, 0.059] | 0.443 [0.293, 0.599] | 0.020 [-0.046, 0.078] |
| check − strict | 0.007 [-0.046, 0.065] | 3.353 [2.884, 3.841] | 1.445 [1.165, 1.745] |
| rare − spin | 0.000 [0.000, 0.000] | 0.690 [0.501, 0.892] | 0.065 [0.000, 0.137] |
| rare − strict | 0.007 [0.000, 0.020] | 3.600 [3.105, 4.108] | 1.491 [1.198, 1.810] |
| spin − grace | 0.007 [0.000, 0.020] | 0.013 [0.000, 0.033] | -0.007 [-0.020, 0.000] |
| spin − recovery | 0.059 [0.007, 0.111] | 0.449 [0.306, 0.599] | -0.072 [-0.137, -0.020] |
| spin − strict | 0.007 [0.000, 0.020] | 2.910 [2.487, 3.353] | 1.426 [1.139, 1.732] |

The [full record](summary.json) includes results by fit, all success and first-entry counts, finish histograms for building cumulative curves, and the sign and magnitude of each paired change. [Recheck of the run window](../recheck.md) documents a source file that was temporarily replaced during the study. A fresh process reproduced every array across the affected window and neighboring batches.

## Verification

The compact check regrades the 92,160 rows. With the archives installed, regenerate the tables from physical traces. The last two commands use the [CUDA environment](../../../docs/push-t-pro.md#2-prepare-a-linux-environment).

```bash
python -m experiments.tempo.extension_report
python tools/artifacts.py fetch tempo-extensions tempo-models contour-models
python -m experiments.tempo.extension_report --traces results/tempo-extensions
python -m experiments.tempo.extension_panel replay
python -m experiments.tempo.extension_panel run --directory results/new-timing-run
```
