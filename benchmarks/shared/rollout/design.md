# Can the contact predictor learn to recover from its own drift?

The [original training objective](../../../experiments/shared/local_fit.py) starts from the measured image state every five commands. Planning can ask the contact predictor to advance 25 times before comparing a prediction with the goal. An earlier attempt at backpropagation through all 25 steps [became unstable](../policy.md). The new experiment keeps the **values** for all 25 moves while cutting the **gradient** every five. It tests this independently of showing the model new intermediate images.

## Additional measurements from existing training paths

Use every trajectory with exactly 25 commands from [the training augmentation](../hindsight/design.md), including near returns, misses and collisions. Run the same recorded commands again from the same reset, keeping the intervening images. Require the first and last RGB arrays at 112 pixels to be identical to the original collection. This gives 33,218 trajectories with 26 observations each. These are additional observations of 830,450 commands already in the training pool. None is a goal from a test or development set. Upstream poses are only for resetting physics. The learner receives visual measurements, history and commands, with no reward or native pose.

## Controlled training

Start each run with an existing combined fit. Keep every parameter outside the 102,500-parameter visual contact module frozen. Keep the original action mapping, learned proposal network, pose checks, number of candidate forecasts, calibration and retry rules across all tasks. Train four copies for each of seeds 0, 42 and 3072. Each continuation gets the same 4,096 updates of 256 examples. Keep all original training draws and replacement indices synchronized. Include the unmodified model as a fifth condition at evaluation.

| Copy | Measured or predicted state at steps 5, 10, 15 and 20 | Source of examples |
| --- | --- | --- |
| Restart | Measured state and zero recent effect | Four original archives |
| Carry | Predicted state and recent effect | Four original archives |
| Restart with extra frames | Measured state and zero recent effect | Same draw with 32 PushT windows replaced |
| Carry with extra frames | Predicted state and recent effect | Identical replacement |

Use one quarter of the batch from each archive. For the replacement sample uniformly among all 33,218 trajectories and start their five-command histories at zero. The original archives retain normal command history. Use the same one-step and segment losses including future embedding agreement in all four settings. Keep the five-step discount pattern for longer rollouts. In a continuing prediction, the starting directly controlled feature is also the previous prediction. No goal label enters a prediction. Detach the state and recent effect at each segment boundary. The resulting gradient cannot cross that boundary. Count training cost separately.

## Decision before practice

Use the [same practice sources and weighting](../secants/design.md) as the earlier screens and all three fixed fits at both camera rates. Use the search selected by [that screen](../secants/README.md), with correction disabled for this comparison so that the original control can be checked against the previous ledger. The deployment candidate retains [online calibration](../combined/controller.md) for every task. Do not tune on the results from the combined, actuator, short or external comparisons. Choose the largest weighted total, then lower capped mean command count, then alphabetical name. Rebuild all 11,520 first hits from action tapes. Keep all results, including regressions and numerical failures. Practice rankings only nominate a model for a separate test. None changes an earlier registered study.
