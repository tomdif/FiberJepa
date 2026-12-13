# Does correcting the predicted fingertip improve a push?

**Chart solved 192 of 450 unfamiliar-shape trials (42.67%).** Bridge solved 181 and the published AdaJEPA v2 reference solved 184. The [registered comparison](chart-protocol.md) with Bridge was inconclusive at **+2.44 percentage points** with a paired 95% interval of **−0.80 to +5.65**. Chart lost ground on PushT. We have no evidence for a general recommendation to turn on this correction.

[Method](../../experiments/paarbench/fiber_chart/README.md) · [All 1,500 first hits](chart-first.csv) · [Changes by shape and deadline](chart-switches.csv) · [Test receipts](chart-panels.json) · [Paired estimates](chart-results.json) · [Upstream metrics](frontier/chart.json) · [30,000 numeric records](https://github.com/tomdif/FiberJepa/releases/download/research-v1/paar-chart.zip) · [Weights](../artifacts/paar-charts.json)

## What changed

The world model predicts the image features that a command sequence will produce. A second estimate of the fingertip's future position comes from the measured response to earlier commands in the current episode. Chart learns how to move a forecast toward that position in feature space. We hoped that more accurate finger motion would also give the planner better guidance for moving the object.

Both methods used the same base encoders, command optimizer, budget and online settings, including a predictor rate of 0.002. Chart additionally used the optional upstream training videos. It applied no correction until after the first five commands. No selection runs were used for Chart. Outcomes from previous methods on these public targets had informed development. This is a local evaluation using the upstream scripts.

## Fixed benchmark and short budgets

PAARBench checks both the object and the finger every five commands. Its first success within 100 commands is the benchmark outcome. The 25-command count below is a slice through those same runs. The [camera transfer study](../tempo/protocol.md) has a different goal and requires ten consecutive qualifying poses.

| Setting | By 25, Chart / Bridge | Chart by 100 | Bridge | Frozen | Response | AdaJEPA v2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PushObj Shift | 117 / 121 | 192 of 450 (42.67%) | 181 | 135 | 153 | 184 |
| PushObj | 329 / 309 | 417 of 600 (69.50%) | 420 | 300 | 373 | 418 |
| PushT | 131 / 134 | 199 of 450 (44.22%) | 229 | 157 | 177 | 215 |

Each cell below gives Chart minus the named method in percentage points at 100, followed by a 95% paired interval. The comparisons outside the primary test are descriptive. Resample source episodes within shape, keeping repeated offsets and draws together.

| Setting | Versus Bridge | Versus Frozen | Versus Response | Versus AdaJEPA v2 |
| --- | ---: | ---: | ---: | ---: |
| PushObj Shift | +2.44 [−0.80, 5.65] | +12.67 [8.38, 17.00] | +8.67 [4.75, 12.61] | +1.78 [−1.96, 5.45] |
| PushObj | −0.50 [−3.49, 2.43] | +19.50 [15.12, 23.86] | +7.33 [3.56, 11.12] | −0.17 [−3.25, 2.87] |
| PushT | −6.67 [−11.46, −1.95] | +9.33 [4.72, 13.93] | +4.89 [0.20, 9.54] | −3.56 [−8.22, 1.05] |

Shift contains no shared selection episodes. Its 450 draws cover 426 distinct segments and 411 source episodes counted within shape. Removing shared selection sources from the other two panels gives −0.89 [−4.00, 2.18] against Bridge on PushObj and −7.12 [−12.10, −2.24] on PushT. The original test draws remain primary.

## Which outcomes changed?

| Setting | Shape | Chart | Bridge | Gained | Lost |
| --- | --- | ---: | ---: | ---: | ---: |
| Shift | I | 56 | 56 | 8 | 8 |
| Shift | Small tee | 84 | 80 | 11 | 7 |
| Shift | Square | 52 | 45 | 11 | 4 |
| PushObj | T | 99 | 102 | 7 | 10 |
| PushObj | L | 107 | 110 | 13 | 16 |
| PushObj | Z | 112 | 108 | 9 | 5 |
| PushObj | Plus | 99 | 100 | 7 | 8 |
| PushT | T | 97 | 113 | 7 | 23 |
| PushT | L | 61 | 65 | 14 | 18 |
| PushT | Z | 41 | 51 | 16 | 26 |

There were 150 draws per row. On Shift, Chart gained 30 successes and lost 19 relative to Bridge. Among the 162 both solved, Chart got there earlier 31 times, later 55 times and at the same checkpoint 76 times. An improvement at the final deadline can coexist with worse early performance. On PushT, the 37 gains and 67 losses included net declines on all three shapes. This is an example of an [offline fingertip check](chart-protocol.md) improving while the object-and-finger task gets harder for the planner. The counts alone cannot distinguish representation changes from optimization error.

## Shared misses and resources

For each setting, compare Chart to Frozen where both failed. Positive median distances mean Chart ended farther from the goal. The final column is the upstream trend in distance difference over replans and uses all episodes.

| Setting | Both missed | Median distance difference | Farther | Over twice as far | Slope per replan |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shift | 238 | +5.0 | 50.4% | 34 | +0.490 |
| PushObj | 149 | −0.4 | 49.7% | 16 | +0.018 |
| PushT | 219 | +39.5 | 58.0% | 47 | +0.841 |

The upstream runner reported 3,360.0 seconds on Shift, 4,978.8 on PushObj and 4,036.9 on PushT, with 875.89 MB peak adapter memory. These batched measurements on a shared GPU include contention. They cannot establish a single-robot latency or a speed ranking.

## Verify

```bash
python -m experiments.paarbench.analyze_adapters chart
python -m experiments.paarbench.switches chart
python -m experiments.paarbench.frontier chart
python tools/artifacts.py fetch paar-chart
python -m experiments.paarbench.analyze_adapters chart --traces results/paarbench
```

Use [PAARBench at the pinned revision](README.md#verify-the-results), its committed comparison traces and the downloaded numeric logs to regenerate the additional metrics with `python -m experiments.paarbench.frontier chart --root /path/to/PAARBench`. This last step uses Python 3.11, NumPy 1.26.4, SciPy 1.13.1 and pandas 2.3.3. Numerical records provide distances and hits. The upstream data, checkpoints and simulator are separately required to reproduce full trajectories.
