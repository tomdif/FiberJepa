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

## Fresh results

**The new seeds do not establish a stability advantage.** One of the 80 Natural runs crossed the threshold. None of the 80 Equal runs did. The difference was −1.25 percentage points [−3.75, 0.00]. Natural was much more stable here than it appeared in the first 80 fits. The single high-error run used both sensors and seed 1007. Its 95th percentile error was 21.56 mm.

| Inputs alongside wrist motion | Natural fits above threshold | Equal fits above threshold | Natural mean error | Equal mean error |
| --- | ---: | ---: | ---: | ---: |
| Finger opening and touch | 1/20 | 0/20 | 3.623 mm | 3.543 mm |
| Finger opening | 0/20 | 0/20 | 3.574 mm | 3.645 mm |
| Touch | 0/20 | 0/20 | 3.526 mm | 3.567 mm |
| Neither | 0/20 | 0/20 | 3.655 mm | 3.731 mm |
| All fits | 1/80 | 0/80 | 3.595 mm | 3.621 mm |

The difference in mean error was +0.027 mm [−0.069, +0.085]. Across fits the median of mean errors moved from 3.540 to 3.625 mm and the worst from 6.547 to 3.910 mm. The worst 95th percentile went from 21.56 to 6.43 mm. Averaging across all 80 fits obscures one consistent trade-off.

| Optical height change | Moves | Natural | Equal | Equal minus Natural, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Lower | 582 | 5.236 mm | 5.013 mm | −0.223 [−0.268, −0.185] mm |
| Level | 1,593 | 3.178 mm | 3.444 mm | +0.265 [+0.184, +0.318] mm |
| Raise | 357 | 2.776 mm | 2.145 mm | −0.631 [−0.886, −0.487] mm |

All entries describe 3D position errors against the next direct optical estimate. The intervals resample the 20 matched initializations 20,000 times. The same development moves appear in every fit. We keep the original closed-loop choice. These results do not show a clear need for both finger and touch channels on this particular dataset.

### Reproduction

Using the [packing environment](../../docs/packing.md), the following runs all 240 weight files on the archived observations again and checks each against its trace. Source data come from image-based observers on two **previously released** eight-cube studies. The fitting code reads only wrist records, optical estimates and the selected object and scan indices needed to pair them.

```bash
python tools/artifacts.py fetch packing-cameras-8 packing-seams packing-coupling packing-height
python -m experiments.packing.height_report
```

For a new fit keep both camera archives and start with empty output folders for the weights and training logs. Use `python -m experiments.packing.coupling_fit --seeds {0..17} 42 3072` in Bash for the initial runs, then `python -m experiments.packing.height_fit fit` for the paired comparison. Exact digests refer to the published files. Numerical training results can vary with platform.

[160 additional fits](../artifacts/packing-height.json) · [240 rows](height_results.csv) · [Intervals](height_results.json) · [Verification](../../experiments/packing/height_report.py) · [Symmetry and visibility tests](../../tests/test_motion_fraction.py)
