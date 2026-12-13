# Does the planner need a second corner maneuver?

**Stopping after one attempt reached 617 of 640 by move 80.** The [same slide and pivot with retries](../rescue/README.md) reached 598. Suppressing retries gained 20 successes and lost one. Both rules reached ten by move 25.

[Rules](../../../../experiments/tempo/reclaim.py) · [Matched starts](cases.csv) · [Results by outline](summary.json) · [Inventory](../../../artifacts/tempo-reclaim.json) · [Physical trajectories](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-reclaim.zip)

## Which starts were used?

All 640 were seen in the [original corner test](../README.md). We used fit 0. The first eight pairs were chosen for difficulty after inspecting scores. The other eight are the earliest remaining indices. Their zero-based order is `40, 1, 53, 44, 62, 2, 43, 59, 0, 3, 4, 5, 6, 7, 8, 9`. This is a selected development set. Reusing it to design the policy rules out treating the comparison as independent evidence.

The ten variants add 6,400 runs with fresh feedback from the camera. Each makes two rounds of 192 forecasts per step. The rule can replace a command before it is sent. `clear` reuses the original Sweep trajectories. Wins and losses compare each variant with `clear` at move 80. The two groups of eight have 320 starts each. The final column counts failed holds that never opened one full finger diameter on either side. The grade still requires ten consecutive correct poses.

| Rule | By 25 | By 40 | By 60 | By 80 | Won / lost | Hard eight by 80 | Other eight by 80 | Still blocked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `clear` | 10 | 181 | 512 | 582 | 0 / 0 | 264 | 318 | 49 |
| `once` | 10 | 164 | 532 | 617 | 37 / 2 | 297 | 320 | 20 |
| `origin` | 10 | 182 | 533 | 607 | 27 / 2 | 287 | 320 | 26 |
| `pause` | 10 | 164 | 531 | 613 | 33 / 2 | 293 | 320 | 22 |
| `short` | 10 | 164 | 452 | 480 | 28 / 130 | 210 | 270 | 154 |
| `medium` | 10 | 164 | 519 | 539 | 30 / 73 | 236 | 303 | 97 |
| `fast` | 10 | 183 | 539 | 611 | 31 / 2 | 291 | 320 | 22 |
| `deep` | 3 | 103 | 513 | 592 | 36 / 26 | 272 | 320 | 33 |
| `open` | 12 | 129 | 504 | 603 | 34 / 13 | 286 | 317 | 33 |
| `delay` | 25 | 155 | 489 | 564 | 35 / 53 | 253 | 311 | 63 |
| `strict` | 29 | 262 | 395 | 532 | 38 / 88 | 237 | 295 | 63 |

**Where it worked.** In the hardest selected group, pair 40, the one-attempt rule (`once`) reached 31 of 40, up from 17 for `mix`. It reserved the rest of the 80 commands for the planner. Waiting 15 commands before allowing a retry (`pause`) reached 613. Suppressing retries also helped the original maneuver (`origin`, 607 against 582), and the quicker slide with revised pry (`fast`, 611 against 593 for `lever`). The JSON gives separate comparisons against `mix` and `lever`.

**Timing.** Limiting the first maneuver to 24 or 32 active ticks lowered success to 480 or 539. Waiting until after move 16 to intervene improved the count by 25 from 10 to 29 and reduced the final count from 617 to 532. This result depends on when the robot is graded.

The [prospective follow-up](../handover/protocol.md) compares four pairs of rules on new groups and three fits. Its primary comparison is `once` against `mix` at move 80.

## Reproduce

The compact checks use the tables in this repository. Fetch the archives for a fresh regrade, including command bounds, camera transforms, initial geometry, first physical clearance and the first full hold. On the [CUDA setup](../../../../docs/push-t-pro.md#2-prepare-a-linux-environment), the last command replays actions. Use a new `--directory` and omit `--verify-only` to rerun the controller.

```bash
python -m experiments.tempo.reclaim_report
python tools/artifacts.py fetch tempo-corners tempo-reclaim tempo-models contour-models
python -m experiments.tempo.reclaim_report --root results
python -m experiments.tempo.reclaim --verify-only once origin pause short medium fast deep open delay strict
```
