# When should the fingertip reverse pressure?

**Changing the pry alone recovered eleven starts without losing one.** Using a slower slide as well finished five more in total, with 20 wins and four losses against the original rule. By move 40 the combined policy trailed by 17. Neither version improved completion by 25.

[Rules](../../../../experiments/tempo/rescue.py) · [Matched starts](cases.csv) · [Results by outline](summary.json) · [Inventory](../../../artifacts/tempo-rescue.json) · [Physical trajectories](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-rescue.zip)

## Which starts were used?

All 640 were seen in the [original corner test](../README.md). We used fit 0. The first eight pairs were chosen for difficulty after inspecting scores. The other eight are the earliest remaining indices. Their zero-based order is `40, 1, 53, 44, 62, 2, 43, 59, 0, 3, 4, 5, 6, 7, 8, 9`. This is a selected development set. Reusing it to design the policy rules out treating the comparison as independent evidence.

The ten variants add 6,400 runs with fresh feedback from the camera. Each makes two rounds of 192 forecasts per step. The rule can replace a command before it is sent. `clear` reuses the original Sweep trajectories. Wins and losses compare each variant with `clear` at move 80. The two groups of eight have 320 starts each. The final column counts failed holds that never opened one full finger diameter on either side. The grade still requires ten consecutive correct poses.

| Rule | By 25 | By 40 | By 60 | By 80 | Won / lost | Hard eight by 80 | Other eight by 80 | Still blocked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `clear` | 10 | 181 | 512 | 582 | 0 / 0 | 264 | 318 | 49 |
| `lever` | 10 | 183 | 523 | 593 | 11 / 0 | 273 | 320 | 39 |
| `slow` | 10 | 163 | 509 | 590 | 14 / 6 | 272 | 318 | 48 |
| `mix` | 10 | 164 | 519 | 598 | 20 / 4 | 278 | 320 | 39 |
| `balance` | 9 | 144 | 376 | 531 | 26 / 77 | 259 | 272 | 50 |
| `creep` | 10 | 161 | 511 | 576 | 13 / 19 | 256 | 320 | 55 |
| `wait` | 3 | 103 | 510 | 590 | 35 / 27 | 270 | 320 | 28 |
| `out` | 7 | 166 | 478 | 547 | 3 / 38 | 241 | 306 | 85 |
| `handoff` | 9 | 172 | 472 | 539 | 0 / 43 | 227 | 312 | 90 |
| `rapid` | 5 | 132 | 497 | 580 | 33 / 35 | 283 | 297 | 49 |
| `again` | 10 | 164 | 508 | 532 | 17 / 67 | 226 | 306 | 102 |

`lever` presses with lateral component −0.50 for two pry commands and then reverses it to +0.10, allowing up to eight pry commands. `slow` changes tangential slide speed from 0.125 to 0.085. `mix` uses both changes. These choices follow the [action forks](../forks/README.md) and the [isolated rule test](../gap/README.md).

The next four alternatives alter one part of `mix`. `balance` removes the preferred face bonus. `creep` slides at 0.065. `wait` delays the switch to the pry until the opening estimate reaches 8.95 pixels. `out` instead starts from `clear` and sets the pry's lateral command to +0.105 throughout. This direct reversal by itself gave up 38 original solutions.

`handoff` ends the original maneuver with a smaller release threshold and shorter pry. `rapid` uses the combined changes with an earlier release, direct routing and a modified switch point. `again` shortens the slide timeout and retries when estimated progress stalls.

## A repeat attempt rarely finished

We [reconstructed every phase](../../../../experiments/tempo/rescue_phases.py) on `mix` from stored image measurements, the fitted outline and previous commands. The activity flags matched on all 51,200 decisions. Of 598 successful starts, 597 had one attempt and one had two. All 42 misses had at least two attempts. The missed paths spent a median of 74 of 80 moves in the recovery routine, compared with 22 on successful paths. Of the 42, forty reached the pry at least once, and 39 never opened a full gap.

A repeat is also a sign of a difficult scene. These counts cannot establish that trying again caused the failure. They motivate testing the same policy with time explicitly reserved for planning. [Phase counts for each start](phases/cases.csv) · [Totals](phases/summary.json).

## Reproduce

The compact checks use the tables in this repository. Fetch the archives for a fresh regrade, including command bounds, camera transforms, initial geometry, first physical clearance and the first full hold. On the [CUDA setup](../../../../docs/push-t-pro.md#2-prepare-a-linux-environment), the last command replays actions. Use a new `--directory` and omit `--verify-only` to rerun the controller.

```bash
python -m experiments.tempo.rescue_report
python -m experiments.tempo.rescue_phases
python tools/artifacts.py fetch tempo-corners tempo-rescue tempo-models contour-models
python -m experiments.tempo.rescue_report --root results
python -m experiments.tempo.rescue_phases --root results
python -m experiments.tempo.rescue --verify-only lever slow mix balance creep wait out handoff rapid again
```
