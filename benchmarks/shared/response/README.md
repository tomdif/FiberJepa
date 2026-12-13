# Can Fiber correct its aim from the next picture?

**With a hidden 12° rotation of the motor commands, online correction raised success from 27.93% to 80.57% at the slower camera rate.** Success with the normal controls was unchanged in aggregate. When the direction of the error reversed partway through a push, correction helped with frequent images. At the slower rate the benefit was uncertain.

[Protocol](protocol.md) · [Registration](lock.json) · [Practice](practice.md) · [New cases](fresh.jsonl) · [All 147,456 outcomes](outcomes.csv) · [Statistics](summary.json) · [Action tapes and replays](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-change.zip) · [Checksums](../../artifacts/unified-change.json)

## Learning the response online

The controller knows what it requested. It sees the resulting movement in the next image. It uses the discrepancy to update a two-by-two estimate of how requests change the movement of the directly controlled feature. The estimate starts empty on each new task. A low-confidence observation has less influence. This experiment uses the [outgoing correction](../../../fiber/response.py) selected in practice. The transform itself is hidden. No network weights change during evaluation.

All 1,024 previously unused generated PushT cases have a [verified physical solution](cases.md). Each pair of images appears under all four control conditions. The task is to place the fingertip and turn and position the T at the same instant, within the native joint error and angle limits. We allow 90 moves. Each row covers the same cases and three fixed training fits, with an image every five or ten commands. Compared methods use the same checkpoint, 641 forecasts per decision and the same search over paths. Correction requires an extra visual measurement. The older checkpoint here predates [the later contact training](../rollout/README.md).

| Commands per image | Hidden change | No correction | With correction | Difference in points | Adjusted interval | Gained / lost |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 5 | None | 2,914 (94.86%) | 2,914 (94.86%) | 0.00 | −0.13 to +0.13 | 1 / 1 |
| 5 | Uneven gains | 2,158 (70.25%) | 2,783 (90.59%) | +20.35 | +17.77 to +22.98 | 714 / 89 |
| 5 | 12° rotation | 1,658 (53.97%) | 2,832 (92.19%) | +38.22 | +35.38 to +41.05 | 1211 / 37 |
| 5 | Reversal after 40 | 1,640 (53.39%) | 2,247 (73.14%) | +19.76 | +16.83 to +22.72 | 823 / 216 |
| 10 | None | 2,822 (91.86%) | 2,822 (91.86%) | 0.00 | 0.00 to 0.00 | 0 / 0 |
| 10 | Uneven gains | 1,310 (42.64%) | 2,443 (79.52%) | +36.88 | +33.76 to +40.04 | 1227 / 94 |
| 10 | 12° rotation | 858 (27.93%) | 2,475 (80.57%) | +52.64 | +49.54 to +55.70 | 1664 / 47 |
| 10 | Reversal after 40 | 960 (31.25%) | 1,014 (33.01%) | +1.76 | −0.98 to +4.52 | 405 / 351 |

Each denominator is 3,072. The predeclared tolerance for a loss under normal commands was two percentage points. Both lower bounds exceed that margin. With static miscalibration, each of the four adjusted lower bounds exceeds zero. A small number of individual cases still lose.

## Why the reversal matters

The last condition changes both gain and direction after command 40. Early successes are part of its primary score. At ten commands per image, correction helped 358 attempts finish by 40 that otherwise would have remained open, and lost 55. Of the 2,341 attempts where **both** policies still had work to do, the corrected policy finished 324 and the uncorrected one finished 443. At five commands per image the corresponding counts were 525 and 415 out of 1,339. In the [JSON](summary.json), `first_only` and `second_only` count differences **by 40**, whereas `first_won` and `second_won` count later completions on the common unfinished set.

The two controllers can be in different physical states at the instant of the switch. The subset is descriptive. It motivates testing whether old observations should carry less weight after a surprise. It cannot by itself estimate the causal effect of forgetting. See [the follow-up design](../adaptation/design.md).

## Search and observation rate

These are the other eight registered comparisons. All use normal actuation. Each number is a success count out of 3,072. `pose` uses the last 128 forecasts to check 16 finalists under eight small changes in observed pose. `wide` and `visible10` spend the same forecasts on further refinement. `late` and `rolling` use different ten-move planning schedules. See [all twelve variants](protocol.md#twelve-fixed-variants).

| First policy | Other policy | Deadline | First | Other | Difference in points | Adjusted interval |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| pose5 | wide | 25 | 2196 | 2197 | −0.03 | −1.89 to +1.79 |
| pose5 | wide | 90 | 2914 | 2880 | +1.11 | −0.42 to +2.67 |
| pose10 | visible10 | 25 | 2042 | 1965 | +2.51 | +0.88 to +4.17 |
| pose10 | visible10 | 90 | 2822 | 2780 | +1.37 | −0.59 to +3.29 |
| pose10 | late | 25 | 2042 | 39 | +65.20 | +62.66 to +67.73 |
| pose10 | late | 90 | 2822 | 2779 | +1.40 | −0.59 to +3.39 |
| pose10 | rolling | 90 | 2822 | 2636 | +6.05 | +3.97 to +8.14 |
| pose10 | pose5 | 90 | 2822 | 2914 | −2.99 | −4.62 to −1.40 |

The pose checks helped early completion at the slower camera rate. At 90 moves their incremental value remained unresolved at both rates. The large early difference against `late` reflects the schedule for completing a move sequence. It shrinks to 1.40 points by 90, with an interval crossing zero. More frequent observations still helped final success.

## Evidence and limits

The analysis averages each case over its three fits and draws 100,000 paired, stratified bootstrap samples. Intervals in both tables are adjusted for all 16 comparisons at a family error rate of 5%. Each case stays paired across policies and conditions. Training fits are fixed. These results concern simulated actuation changes with the same camera and body. They give no direct estimate of physical robot performance.

Run `python -m experiments.shared.change_report` to verify the ledger and recompute both tables. With the action archive unpacked at the project root, add `--raw results/shared/change` to check all requests and replay records. [Source](../../../experiments/shared/change_report.py) · [Simulator mapping](../../../experiments/shared/actuation.py) · [Runner](../../../experiments/shared/change_test.py)
