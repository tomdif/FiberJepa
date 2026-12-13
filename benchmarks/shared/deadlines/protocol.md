# Can earlier retries preserve the 90-command score?

This is a second study of the same trained controller. The wider retry in [Unified](../unified.md) improved the 90-command development result, but missed many of the same cases at command 75. Of the 36 attempts it finished after command 50, only one finished by 75. This protocol was written before running the shorter schedules or grading the [first transfer test](../transfer/protocol.md). It does not modify that study.

## Select exactly one rule in practice

Keep the three Unified fits, 641 candidate paths per call, five-command observations and all decisions for the first 50 commands. Starting on command 51, give two or three separate plans the same total time as one wider retry. Repeat that sequence for as long as the episode continues. The planner receives no stop time, simulator state, grade or task name. The choice of 40 commands per sequence is informed by our 90-command development budget.

Cross four partitions of 40 commands with four fixed proposal settings. The partitions are 20 + 20, 15 + 25, 25 + 15 and 15 + 15 + 10. The proposal settings are fixed narrow noise on every attempt, wider changing noise throughout, or alternating these two starting either way. Use the [code](../../../fiber/second_chance.py) unchanged for all panels.

Test all 16 settings on the same [128 development starts](../transfer/practice-distance.csv) with each fit. Keep all 6,144 attempts. Score each schedule as the sum of successes at 75 plus **twice** its successes at 90, counting all 384 attempts. Choose the highest score. Break ties by higher success at 90, then lower mean commands with misses charged 90, then lexicographically smaller method name. This weights final success while giving the earlier deadline explicit value. Publish the choice, source digests and the three checkpoint hashes before running any of the following comparisons.

## Independent episodes

Use [windows.py](../../../experiments/shared/windows.py) to take **all remaining eligible episodes** after the other long study. No endpoint in either new panel matches a previous long practice or transfer endpoint. All goals are 75 recorded commands from the initial image.

* [PushT](distance.csv) has 834 episodes across 108 reset families. The families are absent from fitting and long practice. These exact families occurred in the first long test, so this comparison concerns new episodes within those families. The same current image appears at indices 26 and 280 with different goals. Keep both. No frame matches a short confirmation endpoint. Use seed 82110072 for selection, 585681513 plus case index for simulator resets and batches of 16.
* [FourRoom](breadth.csv) has 856 additional opposite-quadrant episodes beyond the first 950 source episodes. All have distinct start and goal frames. Use seed 72161109 for selection, 42 plus index for resets and batches of 10. Copy the distractor positions at each reset and require exact initial rendering.

Run the selected rule, the original wider Unified controller and its fixed 25-command cycle control on every new episode using all three training fits. Retain the [same inputs and solver boundary](../transfer/protocol.md), hardware type, native task package and first-success definition. Extend PushT observation to 150 executed commands to expose complete time curves. The primary limits there are still 75 and 90. Leave FourRoom at 210. Verify the prefixes through 50 and independently replay every command. Grade together only after all 15,210 attempts have passed replay.

## Interpret the tradeoff

All five comparisons use the selected schedule on the left. Compare paired first successes by the stated command. The first three are requirements to recommend replacing the longer retry.

| Panel | Limit | Comparator | Required adjusted lower bound |
| --- | ---: | --- | ---: |
| PushT | 75 | Unified | Above 0 percentage points |
| PushT | 90 | Unified | Above −1 point |
| FourRoom | 210 | Unified | Above −1 point |
| PushT | 90 | 25-command cycle | Above 0 points |
| FourRoom | 75 | Unified | Above 0 points |

The one-point tolerances are engineering choices for these simulators. Reuse the [paired cluster bootstrap](../../../experiments/shared/transfer_report.py) with NumPy PCG64 seed 186752469, 100,000 draws, PushT first and FourRoom second. Resample families for PushT, episodes for FourRoom and keep fits together. Give each case equal weight within each sample. Use two-sided linear percentile intervals at 95% and 99% (Bonferroni adjustment across five comparisons). A bootstrap that never varies because no paired outcome differs gives no evidence of equivalence. If this happens for a required tolerance comparison, use the conservative one-sided 99% exact upper bound for the chance of any regression across independent clusters, marking the bound separately. This fallback is for equal-sized clusters only. Require the upper bound to be below one percent.

Also report all deadlines, paired losses and recoveries, success by fit and mean commands with misses charged the stated budget. No deployment change is justified by the development score alone.
