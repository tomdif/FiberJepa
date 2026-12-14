# Can all 32 cubes stay within one centimetre?

The [first stress test](dense.md#twenty-four-and-thirty-two-cubes) showed that a successful hit can vanish under a stricter check. The [raised withdrawal](withdraw.md) tackles the wrist clearance problem. This follow-up asks what it takes to place every object accurately and let go.

## Protocol fixed before the new stream

Use the same four families, OGBench mechanics, 6,000-command limit, first-hit rule and 25 quiet commands as in the [original study](dense.md#success-and-precision). Generate another 100 derangements per family with the [same generator](../../experiments/packing/layouts.py). The new stream uses seed 7810413. All 400 reset seeds must be unique and disjoint from the earlier three streams. Keep failures and timeouts. Every arm sees only public state and goal observations. The grader retains its independent target coordinates.

For the **primary outcome**, the hand must remain open and more than 120 mm above the table, with **all 32 centers within 10 mm** of their targets, throughout the final ten quiet commands. Compare the support graph against the higher withdrawal on each of the same 400 starts. Estimate the mean difference and a 95% percentile interval with 20,000 paired resamples within families. Report the original 40 mm criterion, first hits, commands and missed grasps separately. Independently replay all action streams and check their terminal observations, histories and scores.

| Arm | Observed goal and correction | Pick order | Response |
| --- | --- | --- | --- |
| Raised | Direct, no extra picks at the 22 mm stop | Original planner | GripJEPA |
| Inspect | Reconstruct columns, allow extra picks | Original planner | GripJEPA |
| Graph | Same as Inspect | Measured and requested support graphs | GripJEPA |
| Affine | Same as Inspect | Same as Graph | Affine |

All four use the same higher wrist withdrawal. The secondary comparisons are Graph against Inspect, Graph against Affine, and Inspect against Raised. Only the second of these isolates the neural response. The primary contrast changes several planner decisions.

## Controller

Reconstruct the goal using [ordered columns](supports.md#reconstruct-the-column). Use that request for both control and the decision to stop. The request stays separate from the grader. If a withdrawal leaves an estimated error over 8 mm when the original policy would declare completion, permit another transport decision. Stop authorizing these retries after 12 such decisions or with 190 or fewer commands in reserve. A retry may require further moves if it disturbs a stack. Charge them all.

The new [pick order](../../experiments/packing/rebuild.py) treats a higher block as resting on its nearest compatible support one level down. Follow these links upward to discover everything that has to be taken off before a foundation can move. Compute the same relations on the requested scene. Mark a cube as placed only when it and all its requested supports are inside an 8 mm radius. Clear blockers, then rebuild from the bottom. Aim for the requested centers instead of inheriting most of a lower cube's lateral displacement.

The graph assumes equal cubes and stable single supports. It cannot represent bridges or general load distribution. No force sensor, image or new training data enters these comparisons.

## Development exposure

On indices 10–19 per family of the development stream, the higher withdrawal alone passed 28/40 at 10 mm. The extra decisions with the original goal reader passed 36. Tracking the offset of a carried object during descent alone passed 25 and combining it with the extra decisions passed 37. We did not include that tracking heuristic in the registered arms. We used three previously observed tower failures to diagnose the goal and support rules, and exercised the implementation and action replay on two more development starts. All these layouts are excluded.

On the same 40 development assignments the support graph with column reconstruction and extra picks passed 40/40, with and without offset tracking. We chose the simpler variant with fewer commands. On the two code checks the Raised arm exactly reproduced the earlier implementation's actions and outcomes. These results guided the design and carry no independent test weight.

[Registration](precision.json) · [Runner](../../experiments/packing/precision.py) · [Correction rules](../../experiments/packing/finish.py) · [Score check](../../experiments/packing/precision_report.py)
