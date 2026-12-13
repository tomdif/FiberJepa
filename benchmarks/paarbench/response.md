# Online correction with Fiber Response

On PAARBench's three unfamiliar shapes, Fiber Response solved **153 / 450 (34.00%)**, up from **135 / 450** for the published batched Frozen baseline. Its gain of **4.00 percentage points** had a paired 95% interval of **[0.48, 7.57]**. The result supports the [registered improvement over Frozen](adapter-protocol.md) on these shapes. The published AdaJEPA v2 result was higher on all three settings.

[Implementation](../../experiments/paarbench/fiber_response/) · [Every first hit](response-first.csv) · [Selection and test receipts](response-panels.json) · [Statistics](response-results.json) · [Per-replan records](https://github.com/tomdif/FiberJepa/releases/download/research-v1/paar-response.zip)

## What changes during an episode?

Every five commands, the robot can see how the pusher moved and how far the new visual embedding was from the base model's prediction. Fiber estimates which part of those commands explained the pusher's final position. It uses both that part and the remaining path to predict future errors. This changes what the fixed planner expects to happen if it tries a particular push. The adapter starts fresh on every episode and keeps no learned weights afterward.

The [upstream benchmark](https://github.com/ThomasWalker1/PAARBench/tree/0695d8e0649575ecc025a802a4ba0c9de0da4824) provides the checkpoint, targets, optimizer, action budget and grader. The method only changes the forecasts. Success requires joint pusher and object position error below 20 and wrapped orientation error below 20° at the same five-command checkpoint. There are twenty chances within 100 commands. The [separate frozen Fiber controller](README.md#frozen-controller) has different inputs and a different planning budget.

## Paired results

| Setting | By 25 | By 100 | Frozen | AdaJEPA v2 | Change vs Frozen, points | Change vs AdaJEPA v2, points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PushObj Shift | 113 | 153 / 450 (34.00%) | 135 | 184 | +4.00 [0.48, 7.57] | −6.89 [−10.67, −3.22] |
| PushObj | 296 | 373 / 600 (62.17%) | 300 | 418 | +12.17 [8.74, 15.66] | −7.50 [−10.85, −4.22] |
| PushT | 120 | 177 / 450 (39.33%) | 157 | 215 | +4.44 [0.25, 8.63] | −8.44 [−13.03, −3.80] |

The first column is an additional diagnostic. The two reference columns count hits by 100. On Shift, Fiber Response gained 39 cases over Frozen and lost 21, with 390 ties. Against AdaJEPA v2 it won 19 and lost 50. Both Fiber Response and Frozen ran 50 scenes per batch. AdaJEPA v2 used episode isolation. Results are from a local run and the pinned [upstream records](upstream.csv). No external submission was made.

| Unfamiliar shape | Fiber Response | Frozen | AdaJEPA v2 |
| --- | ---: | ---: | ---: |
| I | 44 / 150 | 34 / 150 | 53 / 150 |
| Small tee | 73 / 150 | 71 / 150 | 84 / 150 |
| Square | 36 / 150 | 30 / 150 | 47 / 150 |

The three test seeds sample some of the same segments. Intervals resample entire source episodes within each shape and weight shapes equally. They describe these specific shapes, checkpoints and selection outcomes. See the [20,000-draw bootstrap](../../experiments/paarbench/paired.py). Selection and test share no shape on Shift. On regular PushObj, excluding test draws from sources used for selection leaves **349 / 565** with a gain of **12.38 points [8.88, 15.99]** over Frozen. On PushT it leaves **166 / 422** and **3.56 points [−0.75, 7.90]**. That last result is inconclusive.

## Selection and cost

Each value below is a complete selection column on cohort seed 0. Both settings selected the middle value. PushObj Shift inherited the PushObj choice without a new sweep.

| Selection set | Ridge 0.1 | Ridge 1 | Ridge 10 | Total wall time |
| --- | ---: | ---: | ---: | ---: |
| PushObj | 113 / 200 | 118 / 200 | 113 / 200 | 3,819.3 s |
| PushT | 56 / 150 | 58 / 150 | 55 / 150 | 2,334.2 s |

Test cohorts consumed 2,307.3 s on Shift, 3,519.5 s on PushObj and 2,630.1 s on PushT. The adapter took 37.51 s across the 180 Shift batch calls. Peak logged memory for the adapter was 887.74 MB. These measurements include effects of a shared GPU. Every batch timing appears on 50 rows of the upstream log and is counted once.

## Verification

The release contains 1,050 selection draws and 1,500 test draws. Each has twenty recorded decision points, including later checkpoints after an initial hit. The first command verifies the published case identities, selection, rates, differences and confidence intervals. The last line reconstructs all first hits and timing data from 51,000 records. The per-replan files expose upstream hit flags and distances. They do not contain sufficient state to independently re-simulate each action.

```bash
python -m experiments.paarbench.analyze_adapters response
python tools/artifacts.py fetch paar-response
python -m experiments.paarbench.analyze_adapters response --traces results/paarbench
```

For a fresh run, follow the [PAARBench installation](README.md#verify-the-results), use the [adapter's setup and evaluation commands](../../experiments/paarbench/fiber_response/README.md) and keep the upstream task arrays and solver fixed. From this project use `python -m experiments.paarbench.analyze_adapters response --collect --out reports/my-response` to create separate tables and numeric records. The collector refuses to overwrite an earlier export.
