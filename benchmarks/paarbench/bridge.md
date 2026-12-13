# How much does the robot learn from the last push?

**Fiber Bridge solved 181 of 450 draws on unfamiliar shapes (40.22%).** That is 46 more hits than the batched Frozen predictor and three fewer than the published AdaJEPA v2 reference. On PushT, Bridge finished 14 ahead of AdaJEPA v2. The paired intervals include zero for all three comparisons to AdaJEPA v2.

[Protocol](bridge-protocol.md) · [Method and attribution](../../experiments/paarbench/fiber_bridge/README.md) · [Every first hit](bridge-first.csv) · [Run receipts](bridge-panels.json) · [Paired results](bridge-results.json) · [Upstream metrics](frontier/bridge.json) · [51,000 numeric records](https://github.com/tomdif/FiberJepa/releases/download/research-v1/paar-bridge.zip)

The [primary comparison](#does-the-motion-feedback-help) turned off motion feedback while retaining the low-rank adaptation. That control solved 187 / 450. We find no clear benefit of mixing the measured response into this planner.

## Method

Imagine trying to move a puck with a sliding fingertip. The fingertip can keep drifting after you change direction. Every five commands Bridge uses the latest sensor readings and the earlier commands in that episode to estimate how far the fingertip will travel and how quickly it will move. In a simulated future, this estimate contributes 80% of the new proprioceptive embedding. A low-rank correction also learns from errors on the last six observed transitions, following [AdaJEPA v2](https://github.com/ThomasWalker1/PAARBench/tree/0695d8e0649575ecc025a802a4ba0c9de0da4824/methods/adajepa_v2).

The upstream checkpoint, action optimizer, horizon, observations, task and grading remain fixed. The adapter uses no extra training trajectories. Its fitted variables are private to each episode, even though it processes a batch of 50. The evaluator checks the pusher, object position and angle at five-command intervals through 100. The by-25 count is an extra diagnostic. This is a local evaluation.

## Test draws

| Setting | By 25 | By 100 | Frozen | Response | AdaJEPA v2 | Change vs Frozen, points | Change vs AdaJEPA v2, points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PushObj Shift | 121 | 181 / 450 (40.22%) | 135 | 153 | 184 | +10.22 [6.49, 14.05] | −0.67 [−3.88, 2.52] |
| PushObj | 309 | 420 / 600 (70.00%) | 300 | 373 | 418 | +20.00 [15.94, 24.20] | +0.33 [−1.82, 2.50] |
| PushT | 134 | 229 / 450 (50.89%) | 157 | 177 | 215 | +16.00 [11.80, 20.32] | +3.11 [−0.22, 6.49] |

| Unfamiliar shape | Bridge | Frozen | Response | AdaJEPA v2 |
| --- | ---: | ---: | ---: | ---: |
| I | 56 / 150 | 34 | 44 | 53 |
| Small tee | 80 / 150 | 71 | 73 | 84 |
| Square | 45 / 150 | 30 | 36 | 47 |

On Shift, Bridge solved 60 cases Frozen missed and lost 14 that Frozen solved. Against AdaJEPA v2 the counts were 20 and 23. Against [Fiber Response](response.md), Bridge gained **6.22 points [2.70, 9.88]** on Shift, **7.83 [4.17, 11.53]** on PushObj and **11.56 [6.99, 16.05]** on PushT. Comparing these full methods combines differences in model updates, memory and optimization. The [registered control](bridge-protocol.md#primary-comparison) disables the pusher feedback within Bridge itself.

The descriptive 95% intervals use 20,000 paired source-episode resamples within each shape, weighting shapes equally. The released AdaJEPA v2 used isolated episodes and a different selection budget. Conditioning on test source episodes absent from selection leaves 390 / 565 hits on PushObj and 219 / 422 on PushT. In that secondary PushT subset the shape-weighted gain over AdaJEPA v2 is +3.55 points [0.23, 6.93]. There is no selection-shape overlap on Shift. All comparisons use the [pinned reference records](upstream.csv).

## Does the motion feedback help?

We kept the rate selected for Bridge (0.002), the same 450 Shift draws, the same low-rank updates and the original planner. The [control](../../experiments/paarbench/bridge_control.py) sets `mix` to zero in both the update windows and the planning rollout. It is a conditional ablation with no separate sweep.

| PushObj Shift | I | Small tee | Square | Total by 25 | Total by 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| With measured feedback | 56 | 80 | 45 | 121 | 181 / 450 |
| Without measured feedback | 55 | 84 | 48 | 121 | 187 / 450 |

Bridge gained 17 successes and lost 23 against the control. The other 410 outcomes tied. The [registered difference](bridge-protocol.md#primary-comparison) was **−1.33 percentage points [−4.44, +1.69]** with the same within-shape source resampling as above. The control was 11.56 points [7.67, 15.62] ahead of Frozen and 0.67 [−1.28, 2.51] ahead of AdaJEPA v2. The evidence supports a gain over Frozen for both configurations. It cannot attribute that gain to the feedback term.

Of the 248 cases both the control and Frozen missed, the control finished farther away on 56.9%. The median difference was +5.2. In 32 cases the distance more than doubled under the upstream metric. Total logged wall time was 3,744.6 s, of which 177.63 s was logged as adaptation. Other workloads shared the device.

[Every control hit](control-first.csv) · [Receipts](control-panels.json) · [Paired estimates](control-results.json) · [Upstream metrics](frontier/control.json) · [9,000 numeric records](https://github.com/tomdif/FiberJepa/releases/download/research-v1/paar-control.zip)

## What happens on misses?

When both Bridge and Frozen fail, the adapted system often lands farther from the goal. Positive differences mean worse distance. The columns below follow the [upstream metric definitions](https://github.com/ThomasWalker1/PAARBench/blob/0695d8e0649575ecc025a802a4ba0c9de0da4824/paarbench/metrics.py). The slope uses all episodes, including those already solved. A single success fraction can hide this behavior.

| Setting | Both failed | Median final distance change | Farther | Over twice as far | Slope per replan |
| --- | ---: | ---: | ---: | ---: | ---: |
| PushObj Shift | 255 | +15.6 | 61.2% | 33 / 255 | +0.646 |
| PushObj | 155 | +9.0 | 58.1% | 23 / 155 | +0.029 |
| PushT | 211 | +33.2 | 64.0% | 39 / 211 | +0.481 |

The denominator changes when comparing two different adapters to Frozen. For the full distributions, costs and benchmark standard errors see [Bridge](frontier/bridge.json) and [Response](frontier/response.json), each with the corresponding reference pair. These benchmark errors use the upstream conventions. The intervals on success above account for duplicate source episodes.

## Model selection and cost

The three learning rates 0.0005, 0.002 and 0.008 scored 129, 131 and 131 out of 200 on PushObj, and 62, 64 and 63 out of 150 on PushT. Both selected 0.002 under the upstream rule. Shift inherited the PushObj choice. Selection took 3,391.9 and 2,752.7 seconds respectively.

| Test setting | Wall seconds | Fit seconds across all batches | Batch calls |
| --- | ---: | ---: | ---: |
| PushObj Shift | 2,665.2 | 129.57 | 180 |
| PushObj | 3,533.2 | 171.80 | 240 |
| PushT | 3,360.3 | 161.66 | 180 |

Peak logged adapter memory was 874.46 MB on a shared GPU. Upstream per-replan cost fields and these wall-clock totals have different accounting. Comparing times between isolated and batched runs on different hardware would be misleading.

## Verify

From a project environment, verify the compact evidence and then reconstruct it from the archived numbers. Keep the [pinned PAARBench checkout](README.md#verify-the-results) separate. Use its own data terms and [method instructions](../../experiments/paarbench/fiber_bridge/README.md) to rerun the simulator.

```bash
python -m experiments.paarbench.analyze_adapters bridge
python -m experiments.paarbench.analyze_adapters control
python -m experiments.paarbench.frontier response bridge control
python tools/artifacts.py fetch paar-response paar-bridge paar-control
python -m experiments.paarbench.analyze_adapters bridge --traces results/paarbench
python -m experiments.paarbench.analyze_adapters control --traces results/paarbench
```

To rerun just the control after completing Bridge on PushObj, run `PYTHONPATH=. python /path/to/FiberJepa/experiments/paarbench/bridge_control.py` from the upstream directory.

To recompute the additional upstream metrics use a separate Python 3.11 environment with NumPy 1.26.4, SciPy 1.13.1 and pandas 2.3.3. Run `python -m experiments.paarbench.frontier response bridge control --root /path/to/PAARBench` from the project root. Each numeric trace records hit flags and distances. Reconstructing trajectories would require inputs beyond these records.
