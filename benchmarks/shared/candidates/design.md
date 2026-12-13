# Did Fiber propose a solution and discard it?

Every first decision in Unified considers 641 paths for 25 commands. We usually see only the first five commands of the chosen path before feedback changes the plan. Here we ask how often any of the 641 would have worked if we had stayed with it.

Use the [256 generated practice starts](../turn_return/practice.jsonl) exclusively, first with fit 0. Use the previous ordinary Unified policy without pose variations or adaptation. The first 65 options include the direct plan and programmed alternatives. The next 64 are learned proposals. Four rounds add 128 refinements each, some descended from those learned proposals. Preserve duplicate slots.

1. Record every request and cost at the first planning call before using the simulator to evaluate alternatives. Apply the same confidence blend and offscreen recovery to each. Check that the minimum-cost sequence is exactly the model's original 25-move answer and that its executed prefix matches the earlier [practice trace](../uncertainty/README.md).
2. Separately replay each candidate from the original start, with no intermediate decision. Store first native success in 25 steps and component errors at step 25. An unselected plan has the same grade rule as the selected plan.
3. Count cases solved by the selected candidate, by any of the top 2, 4, 8, 16, 32 or 64, and by any candidate in the entire bank. Break ties by the initial slot index. Compare with the actual five-command feedback run as context.

**This is a diagnosis.** Choosing with knowledge of the true outcomes is unavailable to the controller. Failure of every candidate does not imply an impossible goal. The known 75-move paths all work. Conversely a good 25-move candidate can fail as soon as replanning changes the path. Neither an upper bound from the simulator nor a practice result is an online success rate.
