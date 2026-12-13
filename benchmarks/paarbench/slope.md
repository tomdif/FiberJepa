# Does a better direction produce a better push?

**The added training objective did not pass its test.** On the three unfamiliar shapes, Slope solved 193 of 450 attempts. Continuing to train Delta for the same 24 epochs without the new term solved 200. Our [protocol](slope-protocol.md) required a positive lower confidence bound on that difference.

[All Slope results](slope-results.json) · [Continued training](continued-results.json) · [Every budget and shape](slope-switches.csv) · [Trained weights](../artifacts/paar-slopes.json) · [All 39 trace files](../artifacts/paar-slope.json)

## Why try it?

The robot can reduce its predicted distance to the target by changing the direction of a push. If the model gets the direction wrong, following its advice makes the plan worse. We trained Slope to order the costs of alternate fingertip paths. On 624 validation clips, it put the predicted finger within 20 units of the recorded location 372 times. Continued managed 318. Those were offline finger predictions. The benchmark asks the **realized object, orientation and fingertip** to reach the goal together.

## Registered comparison on Shift

The same planner received the same test schedule and five physical commands between observations. Training used identical optional videos and batches. One condition added a path ordering term on hypothetical alternatives. For each alternative, only one path was actually recorded.

| Shape | Slope | Continued | Gained | Lost |
| --- | ---: | ---: | ---: | ---: |
| Bar | 50 / 150 | 55 / 150 | 3 | 8 |
| Small tee | 89 / 150 | 88 / 150 | 6 | 5 |
| Square | 54 / 150 | 57 / 150 | 3 | 6 |
| All | **193 / 450** | **200 / 450** | **12** | **19** |

The paired difference was **−1.56 percentage points** [−4.07, +0.90]. The 95% interval resamples complete source episodes 20,000 times within shape. At 25 commands the counts were 128 and 134. Of the 181 successes shared by both, Slope finished 31 earlier and 22 later. The remaining 128 tied. Both missed 238.

There are 426 unique episode and offset combinations in these draws. Keeping one per combination gives 180 vs 186 (−1.41 points [−3.97, +1.16]). Keeping one draw per source episode gives 174 vs 179 out of 411 (equal-shape mean −1.23 [−3.89, +1.22]). These are reused benchmark draws. This study does not measure transfer to an independent test population.

## Secondary comparisons

| Schedule | By 25 | By 100 | Delta by 100 | Published AdaJEPA v2 | Difference vs AdaJEPA v2 in points, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Slope, regular PushObj | 366 | 448 / 600 | 429 | 418 | +5.00 [+1.86, +8.20] |
| Slope, Shift | 128 | 193 / 450 | 194 | 184 | +2.00 [−1.58, +5.56] |
| Continued, Shift | 134 | 200 / 450 | 194 | 184 | +3.56 [+0.32, +6.82] |
| Slope, PushT | 173 | 238 / 450 | 245 | 215 | +5.11 [+0.93, +9.31] |

Removing shared selection sources leaves Slope ahead of the [batched reference](upstream.csv) by 4.44 points on regular PushObj and 5.45 on PushT. These intervals are descriptive and unadjusted for the number of comparisons. Continued only ran on Shift, so the extra term's effect on the other two tasks is unknown. We used the upstream runner locally. We did not submit to the leaderboard.

The most informative follow-up would compare paths with **executed alternatives** on training examples. An order inferred from commanded fingertip motion can miss whether a different path contacts a particular corner. [Branch](branch/README.md) measures the consequences of several actions from the same simulated reset in a separate controller study.

## Verification

[Prediction summaries for Slope](slope-panels.json) and [Continued](continued-panels.json) accompany [first hits](slope-first.csv) and the [paired control](continued-first.csv). The [upstream metrics for Slope](frontier/slope.json) and [Continued](frontier/continued.json) also measure the cost of misses. Hardware was shared.

```bash
python -m experiments.paarbench.slope_audit
python -m experiments.paarbench.slope_report
python -m experiments.paarbench.frontier slope continued
python tools/artifacts.py fetch paar-slope
python -m experiments.paarbench.slope_report --traces results/paarbench
```

To regenerate the records, follow [training and execution](slope-protocol.md#reproduce), then run `python -m experiments.paarbench.slope_report --collect research/PAARBench --out scratch/slope-results`.
