# A missing measurement should not change the machine

The [motor comparison](motor.md) exposed a failure. Removing contact information hurt performance so much on CRIA and the sliding cart that even predicting no movement was better. The same bit tells the learned motion map whether a contact channel exists and whether it reported a reading. A dropped packet can therefore change how a given motor command is interpreted.

## Intervention

Keep the instrument's channel layout fixed when the force reading disappears. The observation encoder still receives no contact input. Only the recurrent initializer and the command-to-displacement gain use the preserved layout. Where an expected reading is absent, supply a standardized zero (the training mean). The network weights are unchanged. All forecasts with measured contact should remain identical. No task-specific routing is added.

We also try reconstructing the missing sensor using another view of the same instant. From 4,096 distinct training timestamps per instrument, take one state and its simultaneous force reading. Encode each separately. Score how well the query state predicts each reference force embedding. For the reciprocal score, average that similarity with the reverse prediction of the query state from the reference force. Softmax at inverse temperature 32 gives a weighted average of candidate readings. The observation encoder still sees no force measurement at prediction time.

Controls are the learned numeric prediction at time zero, physical zero in the native units, a mean over 16 neighbors in standardized state coordinates and the same reciprocal weighting with readings permuted. There are no future labels, action plans or evaluation readings in the support set. The **absent** and **measured** controls reproduce the original experiment.

## Development

Eight-command state RMSE, averaged over the same three seeds. All settings here used 2,048 development windows per source. A separate diagnostic on seed 0 restored the gain and initialization masks independently. For the sliding pad, the original 1.407 error became 1.519 using only the restored gain, 0.803 restoring only the initializer and 0.244 restoring both. Both paths use the information.

| Source | Measured | Absent | Layout | Reciprocal | Neighbors | Numeric prediction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single cube | 0.3509 | 0.3730 | 0.3580 | 0.3511 | 0.3513 | 0.3511 |
| CRIA | 0.1053 | 0.6290 | 0.1193 | 0.1081 | 0.1091 | 0.1088 |
| Sliding pad | 0.1022 | 1.4350 | 0.2412 | 0.2495 | 0.2405 | 0.2576 |

The reciprocal estimate improves over the layout alone on two development sources. It still trails the actual measurement. The neighbor estimate uses no learned representation.

## Follow-up protocol

Use all original motor test windows at the three sources, the complete paired cart test, the higher-friction cart test and the held-out CRIA tasks. These data were used to find the failure. The evidence will measure recovery and cannot serve as independent confirmation. Keep the weights and controls above. The principal question is whether the layout change alone reduces error at each of the three original sources without changing predictions when readings are present. Report paired 95% intervals across whole episodes (or pairs) using 20,000 resamples, and a separate comparison of reciprocal estimation against layout alone and the neighbor method. Count incorrect cart orderings and ties even when the motion error is small.

[Layout-aware interface](../../fiberjepa/instruments.py) · [Evaluation and controls](../../experiments/multimodal/instruments.py)

## Results

The layout change reduced eight-command error in all three main tests, without changing any weight. With a measurement, the two interfaces produce the same predictions. Without it, the motion map keeps the channels that the machine was built with. In the encoder the reading remains absent.

| Source | Measured | Absent | Layout | Reciprocal | Neighbors | Numeric prediction | Absent minus layout, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single cube | 0.2942 | 0.3211 | 0.3012 | 0.2941 | 0.2944 | 0.2940 | 0.0199 [0.0170, 0.0236] |
| CRIA | 0.1050 | 0.6320 | 0.1182 | 0.1082 | 0.1093 | 0.1086 | 0.5138 [0.4993, 0.5284] |
| Sliding pad | 0.1030 | 1.4273 | 0.2477 | 0.2573 | 0.2454 | 0.2570 | 1.1796 [1.1501, 1.2095] |
| CRIA, held-out tasks | 0.1122 | 0.6158 | 0.1192 | 0.1142 | 0.1140 | 0.1137 | 0.4966 [0.4854, 0.5082] |

The reciprocal query improves on the layout alone by 0.0071 [0.0055, 0.0091] for the cube and 0.0100 [0.0080, 0.0125] on familiar CRIA. Relative to the neighbors, those improvements shrink to 0.00026 and 0.00111. For the cart, reciprocal lookup *increased* error by 0.0095 [0.0060, 0.0135] versus layout alone. The [public interface](trajectory.md) therefore uses the simple layout rule. It needs no support set.

### Does the repair recover the effect of command order?

Each column uses all 4,096 matched programs at each of the three seeds. Incorrect counts sum over seeds. The same 37 familiar and 21 higher-friction pairs had ties per seed under each of these methods. Each tie receives half credit.

| Input | Familiar | Incorrect | Higher friction | Incorrect |
| --- | ---: | ---: | ---: | ---: |
| Measured | 93.65% | 725 | 92.12% | 937 |
| Absent | 49.69% | 6,126 | 56.97% | 5,256 |
| Layout | 90.40% | 1,124 | 87.66% | 1,485 |
| Reciprocal | 90.49% | 1,113 | 87.80% | 1,468 |
| Neighbors | 90.95% | 1,056 | 88.61% | 1,368 |

Most of the original drop in ordering accuracy was a side effect of changing the motor assumptions. The actual force still matters, especially for absolute position. This study reuses the examples that exposed the problem. It cannot measure performance on new machines.

[Full tables](scores/motor/instruments.csv) · [Intervals, per-seed counts and hashes](scores/motor/instruments.json) · [Raw per-example records](../artifacts/multimodal-motor-instruments.json) · [Tests](../../tests/test_instrument_layout.py)

```bash
python tools/artifacts.py fetch multimodal-motor-instruments
python tools/artifacts.py fetch multimodal-motor-predictions
python -m experiments.multimodal.instrument_report
```

### Independent simulation check

Freeze the shipping [5.24M checkpoint](../artifacts/multimodal-motor.json), with motor seed 0, and the two public interfaces. Generate 16,384 new sliding pairs per friction range with the existing [simulator](../../experiments/multimodal/shear.py) at seeds 907311 and 907312 in that order. Compare the original absent-contact path, the layout repair and measured force on the identical programs. Primary measure is the paired difference in correct order, layout minus absent, in each range. Report the measured-force gap and cart position RMSE in millimetres as secondary results. Use paired 95% intervals over 20,000 resamples of complete pairs. Include ties with half credit. Keep the original training distribution, higher-friction range and two-command history. No tuning or additional support data.

### New pairs with the released checkpoint

The repair replicated on **32,768 new pairs**, with no retraining or lookup. Each of the 65,536 simulated trajectories was predicted with three input conditions. We ran inference twice from the released weights and compared all the resulting positions exactly.

| Friction | Absent | Layout | Measured | Layout gain in points [95%] | RMSE in mm, absent / layout / measured |
| --- | ---: | ---: | ---: | ---: | ---: |
| Familiar | 50.45% | 90.39% | 94.16% | +39.94 [39.07, 40.82] | 38.16 / 7.31 / 3.17 |
| Higher | 55.81% | 86.77% | 91.39% | +30.96 [30.04, 31.87] | 42.95 / 10.12 / 6.50 |

Measured force still improved the ordering by 3.77 [3.36, 4.19] and 4.62 [4.16, 5.08] points respectively. The repair protects against dropping a sensor. It cannot recover all the information in the observation. These are fresh samples from two known simulated distributions.

[Counts and intervals](scores/motor/resample.json) · [Every predicted and actual cart position](../artifacts/multimodal-motor-resample.json) · [Generator, inference and statistics](../../experiments/multimodal/resample.py)

```bash
python tools/artifacts.py fetch multimodal-motor-resample
python -m experiments.multimodal.resample
```

For a fresh prediction run start in a separate checkout, fetch only `multimodal-motor` and run `python -m experiments.multimodal.resample --predict --write`. Compare the counts and estimates to the archived report. Exact output bytes may differ between platforms.
