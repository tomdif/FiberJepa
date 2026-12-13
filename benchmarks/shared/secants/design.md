# Can a planner steer with predictions it has already made?

The [first-search study](../candidates/README.md) showed that even 641 paths often omit a solution on large turns. Noise can help find new paths, but a small change can produce a useful clue even when it misses. If two almost identical pushes rotate the object by different amounts, can we use that information to choose the next push?

### Rule

The [implementation](../../../fiber/secants.py) works on the output of the learned contact predictor. It sees no true states, object identities, command transformations or simulator grades. Keep the 129 initial paths and the first 128 modifications unchanged. A path belongs to a group consisting of one retained parent and ten or eleven attempted variations. We can recover the group from the order of the search, without a new prediction.

For each newly retained path compare its predicted final position and orientation with the other members of its group. Put the differences in a matrix `D` with three columns. Express distances in estimated object radii and use the shortest signed change in angle, scaled by the square root of the estimated orientation reliability. The target vector `g` is the same measurement from the path's forecast to the goal.

Downweight large changes with `Wᵢᵢ = 1 / (1 + ‖Dᵢ‖² / r²)`. Use coefficients `W D (Dᵀ W D + λI)⁻¹ g` to combine command differences. Damping keeps the calculation defined even when all paths give the same prediction. The resulting change has zero sum in each actuator. Remove projection roundoff, bound the RMS change per actuator and vary its magnitude. In the next two rounds replace at most six groups of 12 random changes with proposals in this direction. Blend with the earlier random search in proportion to the learned contact confidence, then reproject the entire path to the same bounded actuator sum. Always score the proposed actions again using the original model. The last 128 forecasts still check the top 16 under eight small pose changes. The costs of the inverse calculation are additional to forecasting.

### Practice decision

Use the winning [proposal training condition](../hindsight/design.md) with the same 32 curved paths, [pose checks](../uncertainty/README.md), 641 predictions and three matched fits. Repeat the development controls to verify identical first hits before interpreting a difference. Use the 128 archive and 256 generated practice cases at both camera intervals. CPU, two threads, batches of 16. Reconstruct all 18,432 attempts from saved commands.

| Option | Changes out of 128 in rounds two and three | Damping λ | Scale r | RMS limit | Added noise |
| --- | ---: | ---: | ---: | ---: | ---: |
| ordinary | 0 | — | — | — | — |
| two | 24 | 0.04 | 0.60 | 0.08 | 0 |
| four | 48 | 0.04 | 0.60 | 0.08 | 0 |
| six | 72 | 0.04 | 0.60 | 0.08 | 0 |
| local | 48 | 0.01 | 0.25 | 0.04 | 0 |
| far | 48 | 0.12 | 2.00 | 0.16 | 0 |
| mixed | 48 | 0.04 | 0.60 | 0.08 | Half the previous jitter |
| reverse | 48 | 0.04 | 0.60 | 0.08 | 0 |

The reverse control negates the proposed change. All eight settings can win. If the reverse direction wins, that argues against interpreting a gain as evidence for the estimated direction. Use the same selection rule as the earlier practice comparison. Count two points for success by 25, one by 50, four by 90. Count archived cases twice to give both sources equal weight. Prefer the highest points, then lower weighted command cost charging 90 for misses, then alphabetical order. Freeze one rule for both camera intervals. This engineering screen uses no outcomes from either independent study now running. Any generalization claim requires a new draw.
