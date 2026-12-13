# When to trust a new movement measurement

After a shift in the controls, past observations may be misleading. Erasing the estimate every time the robot touches an object could also cause harm. A separate problem arises when the first measured movement tells the controller very little about a perpendicular one. Test both hypotheses on practice data with the same actor, weights, feedback schedule, camera and action bounds.

The [previous response test](../response/protocol.md) and [new combined evaluation](../combined/protocol.md) have separate frozen protocols. Their outcomes cannot change these settings or select a controller. This experiment uses only the 256 [practice scenes](../turn_return/practice.jsonl). It starts from the existing Combined weights with no changes to the 641 forecasts.

## Estimator

Use the existing discounted ridge fit from [image observations](../response/design.md), with corrections to outgoing commands only. Keep the same accepted observations, discount 0.90, confidence, response limits, minimum motion and shrinkage of small effects. Compare three interventions.

1. Reduce the ridge penalty from 0.01 to 0.0025. This lets fewer observations contribute a larger correction.
2. Reduce the statistical weight of past samples after a surprising observation. Compare the measured motion with the motion predicted under the current estimate. Measure excess error relative to a noise floor of 0.015 image units and 10% of the expected movement. Increase forgetting continuously over another interval of that size. Use the measured direction's existing support in the normal matrix, the confidence in the marker and the original credibility check. Reduce old weight by at most 95% per step. An outlier the underlying estimator would discard cannot trigger this response.
3. When there is little evidence in another direction, add a weak preference for uniform scaling and rotation. Rotate both sides of the previous observations by 90° before adding their normal equations to the prediction only. Use weight λ / (λ + trace of the observed Gram matrix), where λ is the ridge penalty. Keep only real measurements in memory. A second independent direction can override the preference.

Test the original fit, the smaller penalty alone, adaptive forgetting with each penalty, the directional preference with the smaller penalty, and the smaller penalty with both changes. Apply the same rules for every task, with no task ID, true matrix, indication of a change, clock deadline or score.

## Practice procedure

Use three fixed fits and both camera rates. Test the existing nominal, uneven (20%) and rotated (12°) practice conditions. Add a different condition where the cross-axis response varies gradually. Keep the diagonal at one. Give one off-diagonal entry an initial magnitude of 0.25 and the other 0.125, balancing signs independently across four cases. Starting after ten moves, interpolate both continuously to the opposite sign over 50 moves and then hold them there. Saturate after the transformation. This new condition is solely for development.

Replay all 36,864 trials in fresh simulators and verify full request and effective action hashes. The first physical success at or before command 90 counts. Use CPU, batch size 16 and two threads. Give nominal control half the weight, split the other half equally among altered responses. Use two points for success by 25, one by 50 and four by 90, adding across thresholds, with fits and camera intervals weighted equally. Choose the highest sum, breaking ties by fewer weighted commands charging 90 for misses, then by name. Publish all results. A practice gain alone cannot establish a transfer advantage.
