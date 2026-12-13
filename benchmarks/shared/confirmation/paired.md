# Share the first eight observations

After the [original study](results.md) we found occasional changes in the first 35 commands of two policies whose rules first differ at command 36. This follow-up is a diagnostic. It cannot replace the original data or be used to tune a model.

## Question

When the control that disables late corrections receives the same images through decision 35, does the apparent advantage of the full policy persist? How much can two independently rendered streams differ after the same sequence of requests?

## Procedure fixed before this repeat

Repeat all Reacher and Cube cases in both the reserved and additional panels with the three registered fits. This gives 2,176 start and goal pairs and 13,056 attempts across the two conditions. Use the original weights, native resets, seed sequence, batch size, CUDA inference, command history, start and goal images and 50-command deadline. Do not select cases by a previous disagreement.

1. Run the original Shared policy from reset. For each batch hold the RGB observations at decisions 0, 5, 10, 15, 20, 25, 30 and 35 in memory. A solved trial receives no subsequent decisions.
2. In a second simulator pool start the same batch from its original resets with the late corrections disabled. Collect fresh RGB at the same steps. Compare frame hashes, different pixel counts and maximum channel differences. Supply the *first* stream's actual RGB to the second actor through decision 35. It receives its own history and computes all its actions independently. Verify equal goals, histories, actions through command 35 and first hits through 35. A disagreement stops collection for investigation. Both policies can change the commands beginning at 36. Feed each its own later measurements.
3. Store every action through success or termination and all image comparisons. Check recorded actions in a fresh physics replay under the same reset. Do not publish frames from the original archives.
4. Report the matched changes by panel and for extreme elbow angles, the first point of divergence and the distribution of differences in independent renderings. Compare with the original counts. No confirmatory test is attached to this check.

A difference in the rendered images under matched commands would show that the evaluation can introduce variation. Only the new streams have paired frame hashes. The diagnostic alone cannot identify the source of every change in the earlier runs.
