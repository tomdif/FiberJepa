# What if the next camera image arrives after ten commands?

With fresh RGB feedback every five moves, Unified succeeded on 148 of 150 familiar H-JEPA pushes. Calling the planner twice on the same image before acting reduced that to 13. Both policies passed all 300 cube and room trials. These results motivated this experiment. The public checks remain descriptive, including any subsequent improvement.

## Choose once in practice

Keep the three published Unified fits. The [ten-command controller](../../../fiber/interval.py) takes ten moves from one plan with 641 candidates. If a five-command plan ends early, execute five zeros. The next decision uses fresh RGB, the goal, the last five applied controls and internal memory. The controller receives no intermediate observation, task label, remaining budget, hidden state or grade.

Cross six repeating sequences of horizons (in five-command blocks, advance one entry per new image) with two ways of storing memory. Predict the missing midpoint with the existing latent dynamics and calibrated pixel response, or retain the last observed representation (`_raw`).

| Name | Sequence |
| --- | --- |
| quarter | 5, 3, 1 |
| double | 4, 2 |
| mixed | 5, 3, 1, 4, 2, 4, 2, 4, 2 |
| finish | 4, 2, 4, 2, 4, 2, 5, 3, 1 |
| simple | 2 |
| rolling | 5, 5, 3, 4, 2, 4, 2, 4, 2 |

Include regular five-command Unified and the twice-planned stale-frame policy as ineligible controls. Differences include timing, search per command and how the second half is generated.

Use all 128 [practice pushes](../transfer/practice-distance.csv) and 64 [practice room crossings](../transfer/practice-breadth.csv), fits 0, 42 and 3072, 90 commands for PushT and 210 for FourRoom. Retain all 8,064 trials. Maximize successful pushes plus **twice** successful crossings, giving both domains equal weight. Break ties by lower mean fraction of budget used, averaged equally across domains with misses charged the full limit. Equivalently minimize seven times total push cost plus six times total crossing cost. Then prefer the lexicographically first name. Freeze one rule and its same-clock memory alternative before grading any new ten-command results.

## Two comparisons

1. Reuse the public H-JEPA image starts with deadlines of 30 commands for Cube, 90 for PushT and 210 for FourRoom. Test both selected and alternate memory on 50 starts per task with all three fits. Compare these 900 trials to the [public checks](../transfer/) and reference controllers. Equal observation intervals do not equalize training or computation.
2. Use the same 834 pushes and 856 room crossings as the [retry study](../deadlines/protocol.md). These episodes are independent of practice and shared across studies. Test both memory rules, the stale-frame control and regular Unified with all three fits for **20,280** trials. Use 90 and 210 commands, respectively, and the same batches, inputs, native simulators and reset seeds as the retry study. Compare the five-command baseline to the original traces censored at the same times. Replay every trajectory and require the complete set before grading.

## Interpretation

Compare first successes by the deadline with the selected rule on the left. The main recovery test is improvement over stale frames on PushT. To recommend ten-command updates as an alternative to five, require lower bounds above −3 percentage points for PushT and −1 point for FourRoom against regular Unified. These are practical tolerances for this test. Separately ask if the chosen memory improves PushT over the other memory at the same clock. Make no claim for prediction unless it wins directly.

Follow the [paired bootstrap](../deadlines/protocol.md) with NumPy PCG64 seed 98276045 and 100,000 draws, resampling reset families on pushes and episodes on crossings, keeping fits together. Run the four contrasts in the order above, consuming one set of draws per contrast even if the result is constant. Report unadjusted 95% and Bonferroni-adjusted two-sided 98.75% linear percentile intervals. For identical binary outcomes in equally sized clusters, use the exact one-sided 98.75% upper bound on the chance of any regression per independent cluster for the tolerance check. A tie gives no evidence of superiority. Report per-fit totals, earlier deadlines, paired wins and losses and mean cost. Publish all traces regardless of the outcome.
