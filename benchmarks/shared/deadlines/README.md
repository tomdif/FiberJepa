# Faster retries cost some late successes

**Keep Unified's longer retry for the 90-command limit.** On 834 additional pushes repeated across three fits, switching to a 25-command plan followed by 15 gained 81 successes by command 75 but lost a net 35 by command 90. The 90-command score fell from **96.08% to 94.68%**. The change missed our prespecified requirement.

[Design](protocol.md) · [Choice frozen before scoring](https://github.com/tomdif/FiberJepa/tree/6563b89/benchmarks/shared/deadlines) · [Practice](selection.json) · [Registered weights and inputs](lock.json) · [Every first success](outcomes.csv) · [Time curves](summary.json) · [All actions](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-deadlines.zip)

## Same actions for the first 50 moves

These are new episodes in the same simulators. The 834 [pushes](distance.csv) come from the same 108 reset families as the [first transfer](../transfer/README.md). We also used 856 more [room crossings](breadth.csv). Goals come from 75 recorded commands later. The controller sees a fresh image after every five moves, regardless of task, and receives no deadline. We kept the three checkpoints, 641 candidate paths, scorer and generator fixed. [All prefixes through 50](prefix.json) matched exactly.

| Retry after command 50 | By 50 | By 75 | By 85 | By 90 | By 150 | Mean capped at 90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unified, 40 commands | 2,268 | 2,269 | 2,279 | **2,404** | **2,432** | 32.20 |
| Selected, 25 then 15 | 2,268 | **2,350** | 2,351 | 2,369 | 2,405 | 31.81 |
| Repeating 25 | 2,268 | **2,350** | 2,351 | 2,351 | 2,424 | 31.81 |

Counts are out of 2,502 attempts. The original 40-command retry recovered **125 pushes in commands 86–90 alone**. Patience helped, but extending the total allowance from 90 to 150 added only another 28 successes. Eleven episodes still defeated every Unified fit at 150. At command 90 the per-fit totals were 800, 804 and 800 for Unified, 783, 795 and 791 for the selected schedule and 778, 788 and 785 for fixed 25.

The selected schedule gave one more chance to [the fixed short cycle](../../../fiber/second_chance.py) at command 75. It retained all its successes and added 18 by 90. On FourRoom every rule solved 2,561 of 2,568 by 75 and **2,568 of 2,568 by 80**.

## Five planned comparisons

Each row compares the selected schedule to the named control. Intervals are adjusted across all five comparisons. Resample whole reset families for pushing and episodes for navigation with all training fits together. Gains and losses count paired attempts. The first three rows were required for replacing the original schedule.

| Test | Against | Gained | Lost | Difference in points | Adjusted 99% interval | Requirement |
| --- | --- | ---: | ---: | ---: | --- | --- |
| PushT at 75 | Unified | 81 | 0 | +3.24 | +2.07 to +4.57 | Pass |
| PushT at 90 | Unified | 19 | 54 | −1.40 | −2.40 to −0.47 | **Fail** |
| FourRoom at 210 | Unified | 0 | 0 | 0 | See exact bound | Pass |
| PushT at 90 | Repeating 25 | 18 | 0 | +0.72 | +0.30 to +1.22 | Pass |
| FourRoom at 75 | Unified | 0 | 0 | 0 | All pairs tied | Fail |

For the 210-command test no paired result differed in any of the 856 episodes. The [prespecified fallback](protocol.md) gives an upper one-sided 99% bound of 0.537% on the probability of any regression per independent episode, below the 1% margin. The tie at 75 gives no evidence of a gain.

## How to check

The [16 options](practice.csv) used 6,144 practice attempts. Two tied on counts. The lower total cost selected `late_fixed`. All 15,210 follow-up attempts were replayed in the native simulator. Download the relevant release archives for raw verification.

```bash
python -m experiments.shared.choose_cycle
python -m experiments.shared.deadline_lock verify
python -m experiments.shared.deadline_report
python tools/artifacts.py fetch unified-retries unified-deadlines
python -m experiments.shared.choose_cycle --raw results/shared/cadence
python -m experiments.shared.deadline_report --raw results/shared/deadlines
```

For native replay, follow the [environment setup](../transfer/README.md), use `python -m experiments.shared.windows` to rebuild the endpoints and `python -m experiments.shared.deadlines verify distance` in the standard simulator. Use `python -m experiments.shared.deadlines verify breadth` in the H-JEPA environment. Replace `verify` with `run` and set `--dest` to a fresh folder to plan from scratch.
