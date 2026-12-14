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
