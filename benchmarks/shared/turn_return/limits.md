# Where Fiber wins, and where the deadline changes the answer

**Fiber-JEPA Unified beat both reference controllers on all three familiar tasks at the published deadlines.** With the final camera update matched, the variant with the boundary penalty solved **448 of 450 attempts**. The released H-JEPA solvers solved **288** and the LeWM baseline distributed with H-JEPA solved **163** in our runs. There were 150 distinct goals, each repeated three times. The best score among these shared Fiber variants is a descriptive comparison on public cases.

[Every deadline and interval](limits.json) · [Fiber first hits](public.csv) · [Reference first hits](../../hjepa/reference-first.csv) · [HWM on FourRoom](../../hjepa/hwm/reference-first.csv) · [Recompute](../../../experiments/shared/public_limits.py)

## The result by deadline

Every row contains the same 50 starts per task and three fits or solver seeds per method. A command is one action in the simulator. The two deadlines grade the same trajectories.

| Task | Commands | Unified with timing and boundary penalty | H-JEPA | LeWM | Unified minus H-JEPA in percentage points, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cube | 15 | 0 | **79** | 18 | −52.7 [−60.7, −44.7] |
| Cube | 30 | **150** | 82 | 38 | +45.3 [37.3, 53.3] |
| PushT | 45 | **15** | 1 | 0 | +9.3 [4.0, 15.4] |
| PushT | 90 | **148** | 66 | 61 | +54.7 [43.4, 65.9] |
| FourRoom | 105 | **150** | 0 | 0 | +100.0 [100.0, 100.0] |
| FourRoom | 210 | **150** | 140 | 64 | +6.7 [2.7, 11.3] |

**Cube illustrates a real tradeoff.** H-JEPA had already solved 79 of its 82 successful attempts by move 15. Unified solved its first at move 17 and its last at move 26. Its median was 22. [Replaying the motions](../pickup/README.md) showed that by move 15 all 150 had registered gripper contact and only 29 had lifted the cube by a centimeter. A client requiring a successful pickup by move 15 would choose H-JEPA between these two controllers, even though Unified eventually completed every pickup. The [earlier specialist](../../hjepa/stride/README.md) tested a faster grasp with a separate model.

On FourRoom the [stronger HWM L3 reference](../../hjepa/README.md) solved 148 of 150 by the full deadline. The two extra successes for Unified amount to +1.33 points with a 95% interval of 0.00 to 3.33. All 150 Unified attempts finished by 105 and none of the HWM attempts did. Saturation can make the full-deadline score less informative than time to goal.

## Sensitivity to which Fiber variant we report

Use the same first frames and the released observation schedule for every row. Both comparisons in the last columns are differences in percentage points. The schedule includes the additional image with five commands left.

| Unified variant | Success at the full limit | Difference from H-JEPA, 95% interval | Difference from LeWM, 95% interval |
| --- | ---: | ---: | ---: |
| Original ten-command schedule | 440/450 | +33.8 [28.8, 38.9] | +61.6 [55.5, 67.8] |
| Revised timing | 445/450 | +34.9 [30.0, 39.8] | +62.7 [56.5, 68.8] |
| Revised timing and boundary penalty | 448/450 | +35.6 [30.7, 40.4] | +63.3 [57.3, 69.4] |

The full-deadline advantage survives across the three timing variants. Use the [predeclared rule](protocol.md) for the separate comparison on new pushes. That rule uses revised timing alone.

## What the intervals mean

These are descriptive, unadjusted intervals conditional on the fitted weights, simulator setup and tasks. Keep every start and all three repeats together when resampling a source episode. There are 50 distinct sources for Cube, 21 for PushT and 50 for FourRoom. Draw an equal number of source episodes with replacement within each task, use the same draws for both controllers and average the three task rates equally. Use 100,000 draws with seed 16255823. The table reports the middle 95% of those differences. When every sampled case has the same outcome the interval collapses. This gives no guarantee about a future case.

The [timing audit](public.md) documents sensitivity to the simulator reset and the last camera update. The [upstream comparison](../../hjepa/README.md) describes weights, observation history and search. Each system kept its own training and inference budget. The table measures complete controllers under command limits. It cannot identify how much of a gain comes from path construction alone. That question needs [controlled changes within the model](../outlines/protocol.md).

```bash
python -m experiments.shared.public_limits
```
