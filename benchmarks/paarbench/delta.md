# Can predicting visual change recover missed pushes?

Delta finished **194 / 450** on unfamiliar shapes. It rescued 19 attempts that Chart missed and lost 17 that Chart solved. The [registered primary difference](delta-protocol.md) was **+0.44 percentage points** with a 95% interval of **−2.25 to +3.15**. This leaves the benefit of the new predictor on Shift unresolved.

[Method](../../experiments/paarbench/fiber_delta/README.md) · [First hits](delta-first.csv) · [Every budget and shape](delta-switches.csv) · [Execution data](delta-panels.json) · [Paired analysis](delta-results.json) · [Upstream metrics](frontier/delta.json) · [Numeric logs](https://github.com/tomdif/FiberJepa/releases/download/research-v1/paar-delta.zip) · [Weights](../artifacts/paar-deltas.json)

## What changed

[Chart](chart.md) tries to correct a predicted image using a separate estimate of the fingertip's response. Delta learns the change in image features since the last observed frame. During planning we blend the correction at half strength. We fixed the online adaptation and command optimizer, used the same source videos and fit a 496,386-parameter network for each encoder. The [protocol](delta-protocol.md) explains how 7,273 windows supplied 109,095 training intervals.

The official evaluation script gave each method up to 100 commands. At move 25 the benchmark has made five checks. This is a different test from [Tempo](../tempo/README.md), which must hold a pose for ten consecutive moves. We knew earlier results on these public targets. This is a local run without an external submission.

| Setting | By 25, Delta / Chart | Delta by 100 | Chart | Bridge | Frozen | Response | AdaJEPA v2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PushObj Shift | 121 / 117 | 194 of 450 (43.11%) | 192 | 181 | 135 | 153 | 184 |
| PushObj | 332 / 329 | 429 of 600 (71.50%) | 417 | 420 | 300 | 373 | 418 |
| PushT | 171 / 131 | 245 of 450 (54.44%) | 199 | 229 | 157 | 177 | 215 |

PushT showed the largest change. Delta gained 74 trials against Chart and lost 28. All three shapes contributed. Against Bridge, which already surpassed Chart on this setting, the interval includes zero. Against the published AdaJEPA v2 results it gained 61 and lost 31. These secondary results are exploratory. Claims about winning a benchmark would also need to account for repeated development on these cohorts, other metrics and computational cost.

## Paired comparisons

Each cell gives Delta minus the comparison in percentage points at 100 commands. The intervals use 20,000 paired resamples of source episodes within shape. The same video can appear more than once.

| Setting | Chart | Bridge | Frozen | Response | AdaJEPA v2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PushObj Shift | +0.44 [−2.25, 3.15] | +2.89 [−0.32, 6.11] | +13.11 [8.84, 17.31] | +9.11 [5.11, 13.17] | +2.22 [−1.37, 5.81] |
| PushObj | +2.00 [−0.68, 4.71] | +1.50 [−1.42, 4.39] | +21.50 [17.18, 25.81] | +9.33 [5.46, 13.20] | +1.83 [−1.08, 4.71] |
| PushT | +10.22 [5.57, 14.84] | +3.56 [−0.86, 7.94] | +19.56 [14.61, 24.40] | +15.11 [10.39, 19.87] | +6.67 [2.40, 10.89] |

Shift has no shared selection episodes. Its 450 draws include 426 distinct segments from 411 sources counted within shape. Excluding shared selection sources on PushObj gave +1.96 [−0.88, 4.81] against Chart and +1.07 [−2.03, 4.09] against Bridge. On PushT these were +10.20 [5.44, 15.09] and +3.08 [−1.44, 7.64]. Neither Chart nor Delta used a selection sweep.

| Setting | Shape | Delta | Chart | Gained | Lost |
| --- | --- | ---: | ---: | ---: | ---: |
| Shift | I | 55 | 56 | 4 | 5 |
| Shift | Small tee | 86 | 84 | 8 | 6 |
| Shift | Square | 53 | 52 | 7 | 6 |
| PushT | T | 119 | 97 | 25 | 3 |
| PushT | L | 76 | 61 | 26 | 11 |
| PushT | Z | 50 | 41 | 23 | 14 |

## When both methods missed

These [upstream measures](frontier/delta.json) compare Delta with Frozen on their joint failures. On PushT the higher hit rate came with substantial misses. In 41 of 186 joint failures the remaining distance was more than double Frozen's. Each comparison selects its own subset of failures.

| Setting | Both missed | Median distance difference | Farther | Over twice as far | Slope per replan |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shift | 239 | −1.1 | 49.0% | 27 | +0.245 |
| PushObj | 145 | −3.0 | 44.8% | 15 | +0.026 |
| PushT | 186 | +15.5 | 54.8% | 41 | +0.197 |

The runner reported 3,902.2 seconds on Shift, 5,691.4 on PushObj and 3,749.7 on PushT, with peak adapter memory 877.78 MB. These measurements include other work on the same GPU. Batch times cannot establish single-robot latency.

## Verify

```bash
python -m experiments.paarbench.analyze_adapters delta
python -m experiments.paarbench.switches delta
python -m experiments.paarbench.frontier delta
python tools/artifacts.py fetch paar-delta
python -m experiments.paarbench.analyze_adapters delta --traces results/paarbench
```

For the full upstream analysis, install [the pinned benchmark](README.md#verify-the-results) and run `python -m experiments.paarbench.frontier delta --root /path/to/PAARBench` with its reference traces and the downloaded numeric logs. We used Python 3.11, NumPy 1.26.4, SciPy 1.13.1 and pandas 2.3.3 for that step.
