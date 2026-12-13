# Can the same model learn how to finish a push in progress?

The camera returns a new observation after five or ten moves. Some of the most useful training examples may start partway through a turn, when contact and momentum have already developed. [Hindsight training](../hindsight/design.md) added full approach and return sequences with zero history at the start. The original archive still contains examples in motion. We can now compare the beginnings and endings of exactly the same extra sequences without more simulation.

## Training

Keep the 3,588,993-parameter Combined network, visual features, global and local forecasts, path representation, initialization, optimizer and 18,000 proposal updates. Freeze all other weights. Use the three fits 0, 42 and 3072. Use only [the extra frames](../rollout/frames.json) from 33,218 training examples that last 25 moves. Build targets from the two RGB measurements at the selected ends, the actual requests and the original feature-to-command map. The actual pose, grade and simulator contact signal are unavailable. Use the same trajectory indices in all three new variants.

Each update uses the original source balance, with 384 slots per domain. At lengths 10, 15 and 20, replace 192 PushT slots as follows. Keep the other slots and every other length as in the earlier hindsight run. At length 10 these slots were ordinary archive examples. At 15 and 20 they were full simulated paths of those lengths. Keep the original draw even at replaced positions so the remaining samples and optimization noise stay paired.

| Condition | Slice of a 25-move training path | Context from the preceding command |
| --- | --- | --- |
| Original | Earlier hindsight training | Unchanged |
| Start | First 10, 15 or 20 | Zero |
| Finish, no history | Last 10, 15 or 20 | Zero |
| Finish | Last 10, 15 or 20 | Actual previous request transformed into visual motion |

The full 25-move examples stay in every condition. A change between the two finish conditions isolates the use of prior motion in these slots during training. The start versus finish comparison without history tests the part of the path. The comparison against original also changes the distribution of examples. As in the original learner, on some draws the objective masks recent motion. Store hashes for the selected indices, all retained weights and the initialization.

## Duration at planning time

The proposal model can ask what actions a demonstration of a given duration might contain. It then adjusts those actions to the current horizon. For each training condition compare the original range of requested durations against a version that sets the 32 even-numbered slots, numbered from zero, to the actual planning horizon or the training minimum of 10, whichever is larger. Keep the other 32 slots, all random inputs, pose checks, boundary cost, curved approaches and 641 forecasts. Apply the change to initial and retry searches. No task identifier, true time to completion or experiment deadline enters the policy.

## Decision

Use [the same practice procedure](../secants/design.md) on 128 archive and 256 simulated cases, three matched fits and both camera rates. This gives 18,432 attempts. Independently replay every first hit. Retain the unmodified contact predictor and leave input correction off here to isolate the proposal component. Verify that all 2,304 first hits in the original setting reproduce its earlier results. Give each source equal weight, each fit and camera rate equal weight, and successes by 25, 50 and 90 weights 2, 1 and 4 respectively. Select the highest total, breaking ties by fewer capped moves then name. Report every variant. A practice win requires independent confirmation. Do not use any other evaluation to choose among these variants.
