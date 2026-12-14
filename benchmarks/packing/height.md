# Can the model learn when height matters?

The [motion update](memory.md) was trained on 2,580 eight-cube moves with visible endpoints. In 1,659 of those, the detected height did not change. The other 563 ended lower and 358 higher. An optimizer can learn a good horizontal path while ignoring the vertical one.

## Initial 80 fits

Use two sources of hand information on top of a 3D wrist path and rotation. Independently remove finger opening and touch in both training and inference. A removed channel contributes a constant. All networks have the same 3,875 weights. The table compares to 2,532 directly visible before/after camera estimates in a second collection of runs. The threshold in the last column was chosen **after** observing these runs.

| Inputs alongside wrist motion | Fits | Median count within 10 mm | Lowest count | Median of mean errors | Fits with 95th percentile >10 mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Finger opening and touch | 20 | 2,478 | 1,571 | 3.46 mm | 1 |
| Finger opening | 20 | 2,477 | 2,124 | 3.61 mm | 2 |
| Touch | 20 | 2,479 | 1,571 | 3.50 mm | 3 |
| Neither | 20 | 2,479.5 | 1,784 | 3.72 mm | 2 |

With both sensors, seed 10 produced mean absolute errors of 1.6 mm along each horizontal axis and 14.8 mm along the vertical axis. Its mean absolute predicted vertical displacement was just 0.005 mm. Seed 0, used for the robot comparison, was good with both sensors and unusually poor with wrist motion alone. Relying on that one comparison would exaggerate the value of touch.

## Fresh initialization test

In small development trials, balancing the height changes repaired several of the unstable fits. Test two sampling rules with **twenty new matched seeds** (1001 through 1020), four sensor sets and 1,536 updates per run. Natural draws 96 examples with replacement at the observed proportions. Equal draws 32 from each sign of the optical height change. Model, initialization within each seed, data, learning rate schedule, optimizer and total sample count are identical. Retain every final model.

The primary outcome is the number of fits with 95th percentile 3D error **above 10 mm**, over all four sensor combinations. Pair by seed, keeping the four conditions together. Also report the individual conditions, mean errors, median, worst and performance on level and changing heights. The resampling unit is the initialization. The camera recordings are fixed and have already been studied. This tests optimization stability on these recordings. It cannot establish whether the result generalizes to a new robot.

[Protocol](height.json) · [Training code](../../experiments/packing/height_fit.py) · [Initial weights](../artifacts/packing-coupling.json)
