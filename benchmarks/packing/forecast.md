# Do the embedding targets improve a forecast on the same actions?

The [eight-action experiment](chunks.md) tests a controller. Each controller changes its own future inputs. If it moves more slowly, it can appear more accurate because the forecast has become easier. Here we hold the complete observed prefix and upcoming eight commands fixed. We also test all three archived training seeds, including the versions trained without the direct embedding objective.

## Planned analysis

This is a follow-up on already collected trajectories. Early controller results were visible when we chose it. No weights or policies will change. The primary evaluation uses **only actions chosen by FIR**, an 84-coefficient linear controller trained on three-cube play which uses neither of the neural networks being tested. Use tasks 2 through 5 at 16 cubes. Include timeouts.

* Start from every real observation that precedes eight executed commands. If an episode ends at exactly eight, use the measured terminal state. Never use an unused suffix. Include zero actions after a move ends. The block of interest is the one selected at the start of that burst.
* Give the six neural models the same local observation of the hand and one block and the same recorded commands. Apply eight consecutive model steps without measuring anything between. Use the pre-existing static gain, FIR and persistence controls. FIR gets the last three executed commands before the burst, with zero padding only at reset.
* Compare predicted to measured wrist XYZ at the next boundary in Euclidean millimetres. Average errors within an episode, then across the three training seeds. The **primary change** is error without the direct embedding loss minus error with it, averaged over the 320 complete rearrangements. A positive number favors the embedding objective. Use 20,000 paired episode resamples within task and a two-sided 95% percentile interval. Training seeds remain fixed. Show each seed separately.
* Secondary measures are absolute wrapped yaw error in degrees, absolute error on observation 17 (gripper channel, native units) and Euclidean XYZ error of the selected cube in millimetres. For unmodeled channels linear controls predict persistence. Use the same evaluation on 2, 4, 8 and 12 cubes, and on actions chosen by the static gain, GripJEPA and state-prediction controllers. These comparisons diagnose shifts in the distribution of actions. They are exploratory.
* Publish the scores per episode, controls and intervals. Source observations and commands are included with the [controller ledgers](chunks.md). No follow-up fit or per-size calibration is allowed.

The state model still has an internal learned representation and predicts physical changes. This comparison asks about the particular embedding loss used to train GripJEPA. Even a clear result would say little about other JEPA objectives or about learning from raw video.

## Results

On the registered sixteen-cube actions the embedding target improved wrist prediction by **0.0241 mm** [0.0187, 0.0291]. This was a small, action-dependent effect. The direct state control was better on the three secondary measures and on the wrist for all three other sources of commands.

| Who chose the commands? | Complete bursts | Hold | Gain | FIR | State | GripJEPA | State minus GripJEPA [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FIR | 93,141 | 75.37 | 12.88 | 7.65 | 2.0330 | 2.0089 | +0.0241 [0.0187, 0.0291] |
| Gain | 98,228 | 71.86 | 12.39 | 9.35 | 2.4697 | 2.5203 | −0.0507 [−0.0557, −0.0455] |
| GripJEPA | 68,046 | 86.37 | 14.24 | 10.17 | 1.2114 | 1.3556 | −0.1442 [−0.1467, −0.1417] |
| State | 68,001 | 86.42 | 14.16 | 10.09 | 1.2433 | 1.3736 | −0.1303 [−0.1329, −0.1277] |

Values are mean eight-step Euclidean wrist errors in mm on the 320 full rearrangements per row. Episodes receive equal weight even when the controller takes longer. In the first row the State and GripJEPA errors respectively were 2.125 and 2.105 mm at training seed 0, 1.964 and 2.088 at seed 42 and 2.010 and 1.833 at seed 3072. **One of three fits reversed the result.** Resampling episodes with these fits fixed gives no uncertainty estimate for training a fourth model.

| FIR actions at sixteen cubes | State | GripJEPA | State minus GripJEPA [95%] |
| --- | ---: | ---: | ---: |
| Absolute yaw, degrees | 0.1848 | 0.1923 | −0.0076 [−0.0084, −0.0067] |
| Absolute gripper channel | 0.0813 | 0.1032 | −0.0219 [−0.0226, −0.0212] |
| Selected cube, mm | 4.0340 | 4.2948 | −0.2608 [−0.2685, −0.2534] |

### Does the sign change at other object counts?

These are State minus GripJEPA differences in mean wrist error, in mm, on tasks 2 through 5. Each column uses one controller's complete executed actions.

| Cubes | FIR | Gain | GripJEPA | State | Records |
| ---: | ---: | ---: | ---: | ---: | --- |
| 2 | +0.0702 | −0.0354 | −0.1180 | −0.0868 | [CSV](forecast/cube2.csv) · [Estimates](forecast/cube2.json) |
| 4 | +0.0610 | −0.0559 | −0.1348 | −0.1168 | [CSV](forecast/cube4.csv) · [Estimates](forecast/cube4.json) |
| 8 | +0.0265 | −0.0544 | −0.1344 | −0.1208 | [CSV](forecast/cube8.csv) · [Estimates](forecast/cube8.json) |
| 12 | +0.0470 | −0.0468 | −0.1372 | −0.1222 | [CSV](forecast/cube12.csv) · [Estimates](forecast/cube12.json) |
| 16 | +0.0241 | −0.0507 | −0.1442 | −0.1303 | [CSV](forecast/cube16.csv) · [Estimates](forecast/cube16.json) |

Which controller produced the actions predicted the **sign** of the result across all five sizes. Each method visited different hand poses and objects, so this cannot distinguish the effects of actions from those of visited states. In [closed loop](chunks.md#sixteen-cubes) the two neural systems tied on success. Both improved sharply over the linear controls.

### Recompute

Fetch any one size, or all five as below. The script verifies actual simulator replay receipts and checkpoint hashes and checks the measurements against the published tables.

```bash
python tools/artifacts.py fetch multi-models packing-chunks-2 packing-chunks-4 packing-chunks-8 packing-chunks-12 packing-chunks-16
python -m experiments.packing.forecast 2 4 8 12 16
```

[Implementation](../../experiments/packing/forecast.py) · [Tests](../../tests/test_packing_forecast.py) · [Shared motor system on the same commands](../multimodal/motor.md#transfer-to-sixteen-cubes)
