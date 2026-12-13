# Where do the 25 commands go?

The ten-frame hold means a push must put the object inside both tolerances by move 16. On the [development puzzles](../development/README.md), Tempo with fit 0 finished **1,833 of 2,080**. All 247 failures missed the entry deadline. In 170 of these failures the object arrived between moves 17 and 25. The other 77 stayed outside through move 25. No failure began a qualifying hold by 16 and then lost it.

[Measurements for each start](cases.csv) · [Group summaries](summary.json) · [Analysis code](../../../experiments/tempo/deadline_errors.py)

## How close was it?

At move 16 the median miss had a center error of **62.6 board units** and an angle error of **35.7°**. The cutoffs are 20 units and 20°. Among the 247 misses, 62 were out of position alone, 25 were rotated too far alone, and **160 missed both**.

For each move, take the larger of center error divided by 20 and absolute wrapped angle error divided by 20°. For each start, keep the smallest such ratio through move 16. Only **eight** misses came within 10% of both tolerances. **196** still exceeded at least one tolerance by a factor of two or more at their best point. Move 16 was the best point for 243. Small improvements in stopping accuracy would leave most of these starts unresolved.

## How much time is available to push?

The table uses a rough [travel estimate](../development/README.md) for approaching a point 52 units behind the object and then moving by the desired translation. We take the larger absolute coordinate on each leg and add the two lengths. A free fingertip can travel about 640 units along one axis in 16 moves from rest. The estimate ignores rotation, contact location and alternative routes. It cannot establish impossibility.

| Outcome at move 25 | Starts | Median move with visible motion | Median estimated travel | Both errors over tolerance at move 16 |
| --- | ---: | ---: | ---: | ---: |
| Finished before 25 | 1,684 | 5 | 361 | 0 |
| Finished exactly at 25 | 149 | 8 | 542 | 0 |
| Missed, travel below 600 | 91 | 8 | 552 | 49 |
| Missed, travel at least 600 | 156 | 10 | 671 | 111 |

First movement is the first command after which the estimated object center changed by more than 0.95 board units or the estimated unit heading changed by more than 0.048 in Euclidean norm. Visual noise and small pushes can move this estimate in either direction. We count up to 39 transitions between 40 observed frames. Every miss showed motion.

The commands have independent limits of ±1 per coordinate. In **71** failures every one of the first 16 commands reached a limit in at least one coordinate. **111** met this condition within one millionth. These counts use the actual action components. An earlier exploratory calculation averaged single-precision magnitudes and rounded some near-limit actions up to the limit.

For a separate check, take the commands strictly before visible movement through move 16 and subtract the largest absolute coordinate of their sum from their count. Of the misses, 166 had less than 0.0001 of this slack and only 14 had at least one unit. Turning can consume slack even when necessary. This is a description of issued actions. It does not imply a faster route was unavailable. [Search with simulator access](../boundary/README.md) found such routes in a subset of earlier misses.

## Reproduce

The audit verifies hashes for both archives and requires all controls, observed features, simulated poses, fingertip states and braking flags to match through 25 commands. Only the longer trace supplies frames after 25 for measuring the first motion. Only the first 25 commands determine failure, entry and hold.

```bash
python -m experiments.tempo.deadline_errors
python tools/artifacts.py fetch tempo-development tempo-impact
python -m experiments.tempo.deadline_errors --root results
```
