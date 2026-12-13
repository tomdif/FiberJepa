# A single policy on longer pushes and new routes

[Short-task regression check](short.md) · [Longer follow-up](../deadlines/README.md) · [Large turns and returns](../turn_return/README.md)

**[Fiber-JEPA Unified](../unified.md) raised success on long pushes from 71.19% to 96.29% and on FourRoom routes from 32.42% to 100%.** One checkpoint per training fit, the same five-command observation interval and the same planning rule handle both settings. All 27,648 attempts passed a separate simulator replay. These are local experiments in two simulators. There is no public leaderboard for these exact draws.

[Plan](protocol.md) · [Registration before scoring](https://github.com/tomdif/FiberJepa/tree/44c2a42/benchmarks/shared/transfer) · [Analysis before grading](https://github.com/tomdif/FiberJepa/blob/3b703b3/experiments/shared/transfer_report.py) · [Every attempt](outcomes.csv) · [All deadlines and intervals](summary.json) · [Action traces and replay receipts](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-transfer.zip) · [Checksums](../../artifacts/shared-transfer.json)

[The second study](../deadlines/README.md) found 96.08% success by command 90 on 834 additional pushes and 100% on 856 new room crossings. Shortening the retry helped by 75 but hurt by 90. See also the [public comparisons](public.md) and [diagnostic replay](../diagnosis/README.md).

## What made the difference?

For a push, reaching the right place with the fingertip is only half the problem. The approach decides whether the block moves, turns or stays still. The new policy learns alternative approaches from demonstrations. With the search held at **641 candidates per decision**, the learned paths recovered 355 failures and lost 49 successes. That is **+9.96 percentage points** with an adjusted interval of +7.63 to +12.48.

For the maze, the controller learned which regions of an image its moving marker could pass over. It uses a shortest-path search on the estimated layout. A direct aim with the same calibration solved 609 of 1,536 attempts. Going around the barriers solved all 1,536. The model received no FourRoom training trajectories. Our research did use FourRoom during development. The route search is a programmed algorithm using learned visual measurements.

The earlier [Shared policy](../policy.md) uses 225 candidates. Unified uses more search and 18,000 additional training updates. The evidence supports the added path proposals and route finding. It does not isolate the benefit of the JEPA learning objective or prove that these methods work with real robots.

## Long PushT

The goal comes from a frame 75 commands in the future. Reset once, start with no earlier commands, score the first simulator success and stop at 90. Each row uses 1,024 distinct episodes and three training fits. Timing costs charge misses 90. Counts in the middle columns are cumulative.

| Policy | Paths | Fit 0 | Fit 42 | Fit 3072 | By 25 | By 50 | By 75 | By 90 | Mean commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared | 225 | 710 | 740 | 737 | 1,568 | 2,036 | 2,184 | 2,187 | 49.27 |
| Lean, geometric | 225 | 762 | 811 | 773 | 1,593 | 2,109 | 2,343 | 2,346 | 47.63 |
| Lean, learned | 225 | 953 | 967 | 968 | 2,438 | 2,782 | 2,887 | 2,888 | 32.48 |
| Short cycles, geometric | 641 | 836 | 886 | 859 | 1,889 | 2,389 | 2,579 | 2,581 | 41.71 |
| Short cycles, learned | 641 | 961 | 966 | 965 | 2,483 | 2,786 | **2,892** | 2,892 | **32.04** |
| Longer retry, geometric | 641 | 876 | 909 | 867 | 1,889 | 2,389 | 2,396 | 2,652 | 42.48 |
| **Unified** | 641 | 986 | 986 | 986 | **2,483** | **2,786** | 2,787 | **2,958** | 32.48 |

**The deadline matters.** Against the learned short cycles, Unified executes the [same first 50 commands](prefix.json) in every paired comparison. By 75 it trails by 105 attempts. By 90 it gains 74 and loses eight for a net gain of 66. It needs an extra 0.44 commands on average. We registered a [separate study of shorter retries](../deadlines/protocol.md).

The equal final totals for the three fits conceal different misses. Each fit missed 38 times. All three solved 940 cases, two solved 65, one solved eight, and 11 defeated every fit. Their zero-based indices are 69, 71, 271, 455, 549, 550, 632, 698, 707, 809 and 994 in [distance.csv](distance.csv). Compared with Shared, Unified recovered 807 misses and lost 36 successes.

### Layout reuse

All 108 initial-state families are outside training and long development. Of the 1,024 episodes, 811 have the same reset vector as at least one short practice episode. The displayed starting image is often much later. On the 213 episodes in 23 families outside that earlier practice, Unified solved **618 / 639 (96.71%)** and Shared **471 / 639 (73.71%)**. In a separate check dropping the three indices with repeated endpoint images specified in the protocol, the results were **2,949 / 3,063 (96.28%)** and **2,183 / 3,063 (71.27%)**. Both are descriptive checks. The short confirmation sample also contains all 108 families.

## FourRoom

The [512 additional tasks](breadth.csv) put the start and target on opposite sides of both center lines. Each has a goal 75 recorded commands away. Allow 210 simulator commands and charge 210 for a failure. The policy has to deal with a moving distractor and an obstructed layout. A task completed by all three training fits contributes three attempts.

| Policy | Fit 0 | Fit 42 | Fit 3072 | By 25 | By 50 | By 75 | By 90 | By 210 | Mean commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared | 136 | 196 | 166 | 0 | 74 | 317 | 347 | 498 | 168.99 |
| Unified, guidance off | 138 | 196 | 166 | 0 | 74 | 317 | 347 | 500 | 169.02 |
| Unified, straight route | 203 | 203 | 203 | 6 | 474 | 591 | 606 | 609 | 144.18 |
| **Unified** | 512 | 512 | 512 | 0 | **690** | **1,525** | **1,536** | **1,536** | **52.68** |

Every Unified success took between 32 and 81 commands. The full score applies only to these cases. There was no success at 25 with the full method. The [public FourRoom tasks](../horizon.md) use other goals, so their percentages cannot be substituted here.

## Registered comparisons

Differences are in percentage points. Gains and losses count paired fit and case outcomes. Each interval resamples the **same clusters on both sides** and keeps the three training fits together. The unit is a reset family in PushT or an episode in FourRoom. These two-sided 99.375% percentile intervals account for eight planned comparisons. All lower bounds exceed zero. They are conditional on these fits and environments. [Ordinary 95% intervals](summary.json) are provided too.

| Panel | Method versus control | Recovered | Lost | Gain | Adjusted interval |
| --- | --- | ---: | ---: | ---: | ---: |
| PushT | Unified vs Shared | 807 | 36 | +25.10 | +20.37 to +30.18 |
| PushT | Unified vs geometric retry | 355 | 49 | +9.96 | +7.63 to +12.48 |
| PushT | Unified vs learned short cycles | 74 | 8 | +2.15 | +1.22 to +3.22 |
| PushT | Lean learned vs lean geometric | 620 | 78 | +17.64 | +14.18 to +21.38 |
| PushT | Short learned vs short geometric | 394 | 83 | +10.12 | +7.64 to +12.79 |
| FourRoom | Unified vs Shared | 1,038 | 0 | +67.58 | +63.15 to +72.01 |
| FourRoom | Unified vs straight route | 927 | 0 | +60.35 | +54.49 to +66.21 |
| FourRoom | Unified vs guidance off | 1,036 | 0 | +67.45 | +63.02 to +71.88 |

## Reproduce or audit

The first two commands check the published policy registration, all 27,648 first-hit rows and the full analysis without loading the simulator or weights. The last two also check the raw requests, padded hashes, configuration, comparison prefixes and all 33 replay receipts.

```bash
python -m experiments.shared.transfer_lock verify
python -m experiments.shared.transfer_report
python tools/artifacts.py fetch shared-transfer
python -m experiments.shared.transfer_report --raw results/shared/transfer
```

To rerun, start with the [four-task archive setup](../../../docs/standard.md), [model fitting inputs](../design.md) and [H-JEPA data](../../hjepa/README.md). The endpoint extractor needs the full PushT and FourRoom training archives, plus the original restricted training split and metadata. The two simulation environments are separate. Published experiments used an RTX PRO 6000 Blackwell Server Edition. Timing and exact action hashes can vary across machines.

```bash
python tools/artifacts.py fetch shared-policy shared-replication shared-proposals
python -m experiments.shared.transfer_draw
python -m experiments.shared.transfer_lock weights
python -m experiments.shared.transfer run distance --dest scratch/transfer
source scripts/hjepa_env.sh
python -m experiments.shared.transfer run breadth --dest scratch/transfer
```

Replace `run` with `verify` and provide a directory of saved traces to replay without planning. The evaluator reads native state to reset and grade. Only the images, past actions and internal memory enter the policy. All code paths were exercised on the practice pairs ahead of time. We reported only completion counts and errors while this study ran.
