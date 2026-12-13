# Test of rapid recovery with matched histories

## Design

Use the [fresh, separately seeded panel](design.md) of 1,024 simulated PushT goals. They cover four equally sized motion groups. Test all four [control conditions](../response/protocol.md#independent-sample-and-practice-rules) including a reversal immediately after command 40. Keep all cases, even if a rounded inverse of the known solution fails. The policy receives RGB observations, its own previously requested commands, the width of the interface, the start indicator and the fixed interval of five or ten moves. It cannot observe the actuators' true response or the simulator state. Give every controller zero initial history and no extra final observation.

| Controller | What changes |
| --- | --- |
| `previous` | [Previous Combined policy](../combined/controller.md) from reset |
| `uncorrected` | Joint v2 model with no online response estimate |
| `ordinary` | Joint model with the [original outgoing correction](../response/README.md) |
| `adaptive` | Joint model with the correction chosen by the [practice decision](../adaptation/design.md) |
| `paired` | Start with ordinary. Use the same history and transition to the adaptive rule only at the first observation of the new response |

Only reversing trials include the last row. If ordinary wins practice, use `both` as the experimental adaptive condition and ordinary for the complete policy. Otherwise the adaptive condition is the complete policy. The correction comparison uses the same network weights throughout. Comparison against the previous policy also changes training, path sampling and visual registration. The full policy receives no intervention clock.

Hold budgets at 641 forecasts per decision and 90 commands per trajectory. Use fits 0, 42 and 3072 and both observation rates for every case. This is **104,448 attempts**, covering four controllers on four conditions plus one matched-history comparison. Run CPU inference in batches of 16 using two PyTorch threads and highest float32 matmul precision. Keep the first native success and stop there. Report capped means charging 90 for misses. Use [the same replay and integrity checks](../outlines/protocol.md#accounting-and-integrity). The input mapping operates in float64 and saturates each component after transformation. Check hashes of padded requested and unpadded applied commands.

## Recovery on a shared trajectory

A reversal starts on command 41. Both paired controllers send the same next block. The first affected observation is after 45 or 50 commands. Keep the whole policy state including all previous sufficient statistics at that time. Use the other estimation rule only from that observation onward. Validate equal SHA-256 hashes of the float32 requests and float64 effective inputs through that block, or until success if earlier. Require identical early completion times as well. The [intervention wrapper](../../../experiments/shared/reversal_methods.py) uses time only to hold the two histories together. It supplies no change flag, sign or magnitude to either estimator.

For this contrast, measure the difference in success by 90 among all paired attempts still open at the common observation. Report counts at risk, the number of distinct starts contributing, gains and losses, and the difference in percentage points. Within each bootstrap replicate, divide the difference in successful attempts by that replicate's number of unfinished paired attempts. A case keeps all three fitted models together. Reject an empty denominator. This estimates recovery under the ordinary policy's prior history. It differs from asking which deployed policy solves the most tasks from reset.

## Twelve decisions

At each observation interval, in order, compare the following at 90 moves.

1. Adaptive versus ordinary from reset on unaltered commands, unequal gains, rotation and reversal. For unaltered commands require the adjusted lower bound to exceed −2 points to establish preservation. Apply the [extra bound for zero losses](../outlines/protocol.md#thirty-six-primary-comparisons) when applicable.
2. Complete policy versus previous on reversal from reset.
3. Paired versus ordinary on the common unfinished set after the first affected observation.

For positive effects require a lower bound above zero. For losses require an upper bound below zero. Report any overlapping cases as unresolved with their intervals. All other results are descriptive.

Keep all fits paired. Stratify the 1,024 starts by the four motion groups crossed with position modulo four within a group. Preserve these 16 block sizes and resample cases with replacement, using 100,000 multinomial draws of the paired counts within each block. In the recovery comparison resample joint counts of paired differences and numbers still at risk. Use NumPy PCG64 seed 711846207, five before ten, in the [declared order](../../../experiments/shared/v2_lock.py). Use linearly interpolated percentiles for nominal 95% intervals and two-sided Bonferroni intervals at a 5% family error rate over 12 comparisons. Base decisions on the latter. Neither resampling nor matched histories address transfer to different hardware or contact physics.
