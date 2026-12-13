# Protecting a hold while planning a late recovery

Can the controller keep its original 25-command successes without wasting the next five commands on an expired plan? On both development draws, the five-move extension retained every strict success. It finished **2,041 / 2,080 by command 30 (98.13%)** instead of 2,035 for Recovery. That gain amounts to eight new successes and two losses. By command 40, Recovery was ahead again.

[Controller](../../../experiments/tempo/grace.py) · [Every case](cases.csv) · [Full curves](summary.json) · [Two losses, frame by frame](lost.csv) · [All 12,480 trajectories](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-grace.zip)

## What changes after command 16?

The original task requires ten consecutive post-command poses inside both tolerances. For a strict finish at 25, command 16 is the last opportunity to enter. The policy cannot read the true pose, success flag or consecutive count. It sees a new image and uses its estimate of the center and angle errors.

1. Stay with the original plan for the first 16 moves. If the estimated center is still within 10.5 image pixels and the angle within 0.40 radians, retain the original timing until command 25. This is a guard for a possible ongoing hold. The stricter braking rule is unchanged.
2. Otherwise, if there is still time to enter by move 21, use a short new deadline. The `five` condition aims at 21. The `one` and `three` conditions first aim at 17 or 19, then 21. Two variants use the earliest predicted arrival with probability at least 40% (`slack`) or 12% (`guard`), capped at 21.
3. Once those opportunities pass, use a rolling 14-command horizon. The `continuation` control skips the short extension and uses the rolling horizon whenever the guard permits. The guard can reactivate if the next image looks close. All variants share the same controller for getting unstuck near edges, enabled after move 16.

Rechecking the [original controllers](../development/README.md) shows **1,833 / 2,080 by 25 (88.13%)** for Tempo and 1,831 for Recovery. The table below includes all six variants on the same 52 familiar outline–camera pairs, 40 starts per pair, fit 0. Across the six policies, the first 16 actions matched Tempo exactly and **none of the 1,833 strict successes had a single command changed through move 25**. On another image, a guard could still mistake a near miss for a hold.

| Variant | Changed by 25 | By 25 | By 30 | Gained / lost vs Recovery at 30 | By 35 | By 40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Five | 234 | 1,833 | 2,041 | 8 / 2 | 2,064 | 2,076 |
| Three | 230 | 1,833 | 2,027 | 6 / 14 | 2,051 | 2,075 |
| One | 161 | 1,833 | 2,024 | 3 / 14 | 2,053 | 2,074 |
| 40% | 174 | 1,833 | 2,039 | 7 / 3 | 2,062 | 2,076 |
| 12% | 167 | 1,833 | 2,036 | 7 / 6 | 2,060 | 2,076 |
| Continuation | 235 | 1,833 | 2,035 | 1 / 1 | 2,074 | 2,078 |

“Changed by 25” counts starts with at least one different action in the first 25 compared with Tempo. Five gained four cases and lost one on each draw. In an [earlier study](../pacing/README.md), allowing the controller to relax the first deadline *before* move 16 produced a higher 30-command count of 2,056, at the cost of 15 strict finishes. All these comparisons are exploratory, with repeated inspection and reuse of starts. None affects the [registered test](../protocol.md).

## Where the two 30-command losses came from

Both entered in time. These are the two differences against Recovery for this particular variant. Only the post-run analysis uses the simulator poses.

- **Draw 572923, pair 13, start 20.** Move 19 put the center 17.03 units away and left 18.31° to turn. The controller recognized entry and braked, yet the fingertip's remaining movement left an error of 20.30° on move 20. The allowed angle is 20°. Recovery finished on move 28. Five finished on move 40.
- **Draw 33460029, pair 12, start 20.** After move 26, the object had stayed within tolerance for nine consecutive frames. Its center was 19.30 board units from the target, outside the controller's more conservative braking radius of 18.86. The next push reduced the angle error to 0.82° but moved the center 25.88 units away. Recovery finished at 27. Five remained unfinished at 40.

In the [trace](lost.csv), true distance and angle refer to the pose *after* the given move. The image estimate and next command refer to the decision that followed. We retain 39 decisions per case because the recording contains no new image after the last command. The learned planner never receives the hidden errors or streak.

## Reproduce

```bash
python -m experiments.tempo.extra_report grace
python tools/artifacts.py fetch tempo-grace tempo-development tempo-pace
python -m experiments.tempo.extra_report grace --root results
python -m experiments.tempo.hold_report
```

In the [simulation environment](../README.md#run-the-comparison), check the exact state replay. Use another directory for new controller runs in place of `--verify-only`.

```bash
for draw in 572923 33460029
do
  python -m experiments.tempo.grace --draw "$draw" --verify-only five three one slack guard continuation
done
```
