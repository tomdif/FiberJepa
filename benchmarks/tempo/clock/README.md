# What do five more commands buy?

Fiber completed **88.14% by command 25**, **99.20% by 30** and **99.92% by 40** on this new sample. The robot has to stay inside both position and angle limits for ten consecutive frames. An arrival at command 17 is a miss under 25, even if the object then stops exactly on target.

[Original plan](protocol.md) · [Input hashes](lock.json) · [6,400 puzzles](cases.csv) · [Every first entry and hold](attempts.csv) · [All estimates](summary.json) · [Replays](../../artifacts/tempo-clock.json) · [Analysis](../../../experiments/tempo/clock_report.py)

## When to change the plan

Each policy took the same 6,400 starts with the same three trained models. They use identical images and 384 proposals per decision. They differ in how they spend the remaining budget. **Strict** keeps the original 25-command plan. **Spin** changes braking and permits a later deadline once a timely arrival is out of reach. **Rare** may switch earlier if its estimated chance of meeting the first deadline falls below 0.002. The policies get no grade during the episode.

| Policy | Success by 25 | By 30 | By 40 |
|---|---:|---:|---:|
| Strict | 16,921 (88.13%) | 18,399 (95.83%) | 18,928 (98.58%) |
| Spin | 16,922 (88.14%) | 18,918 (98.53%) | 19,179 (99.89%) |
| Rare | 16,922 (88.14%) | **19,046 (99.20%)** | 19,184 (99.92%) |

There are **19,200 attempts per row**, 57,600 across the table. Columns grade the same trajectories at different times. The draws are 160 new shape and camera pairs with 40 starts per pair. The 95% intervals for Rare's three rates are 87.36–88.91%, 99.01–99.38% and 99.87–99.96%, respectively.

**The registered comparison passed.** At 30 commands, early switching gained 144 successes and lost 16 compared with Spin, a net **+0.67 percentage points** [0.51, 0.84]. The three fits gained 0.84, 0.55 and 0.61 points. Of 160 groups, 74 favored Rare, four favored Spin and 82 tied. We resampled complete groups 100,000 times. Other comparisons are descriptive. This test confirms the direction seen in [development](../extensions/README.md).

## Why the 25-command misses matter

| Rare's failure mode | By 25 | By 30 | By 40 |
|---|---:|---:|---:|
| First reached both tolerances too late for a full hold | 2,228 | 128 | 11 |
| Entered on time but failed to hold | 11 | 12 | 2 |
| Did not reach both tolerances in time to record any entry | 39 | 14 | 3 |
| **Total misses** | **2,278** | **154** | **16** |

The categories are recomputed at every deadline. Of the 2,278 misses under 25, 97.8% reached the target after the last viable entry step. Rare recovers many of these when allowed more moves. It does not solve them under the tighter limit. At 30, 27 of the 6,400 starts failed under all three fits. At 40 none failed under all three, although 16 individual attempts still failed. Choosing the successful fit with hindsight would misrepresent a deployed policy.

## Recompute

Use the compact table for the first command below. The remaining commands verify each trajectory file against the published archive. For full simulator replay, follow the [CUDA setup](../../../docs/push-t-pro.md#2-prepare-a-linux-environment) and [registered runner](protocol.md).

```bash
python -m experiments.tempo.clock_report
python tools/artifacts.py fetch tempo-clock
python -m experiments.tempo.clock_report --traces results/tempo-clock
```
