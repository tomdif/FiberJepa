# One tower that never got its top block

All four versions of the new planner timed out on the **same single start** in the [four-cube study](cube4.csv). There were no failed grasps. After completing the first three levels, the neural controller proposed 11 temporary placements for the remaining cube. By step 490 it was alternating between two staging spots.

The fourth center requested by the observed XYZ goal was at 172.215 mm, with the third at 100.614 mm. The expected gap was 40 mm, with 15 mm tolerance. At 71.601 mm the upper cube had no recognized support. The planner kept clearing space instead of constructing the remaining level. The other 1,999 state and goal pairs across all five sizes had no missing support under the original geometric rule.

## A small change to goal interpretation

[Project a dangling level](../../experiments/packing/supports.py) onto the next physically supported height. Work upwards. Preserve accepted gaps and all horizontal coordinates. Act only if exactly one unused lower support is available in the same column, with an observed gap no larger than two block heights. The controller sees the same goal observation. The simulator's scoring targets and the official stop condition are unchanged.

On the already observed failure this produced the four intended placements in 338 actions, with no failed grasps. That example motivated the change. It stays a timeout in the original results. This is a planner change with fixed GripJEPA weights.

## Follow-up fixed before testing

[Lock](supports.json) · [Paired runner](../../experiments/packing/support_study.py)

Run two controllers on every start with the standard 1,000-action cap. Use the same OGBench four-cube tower task, controller, command service and stopping rule as the count experiment. Keep the original observation for scoring. Run the following panels independently.

- **Native** uses 1,000 fresh starts with the original goal observation. The primary comparison is the change in success. Count how often the projection activates and report total actions saved.
- **Noise** uses 400 further starts. Add a uniform vertical offset between −32 and +32 mm to the highest reported block in both policies' inputs. The scorer still uses the original task. This is a separate artificial stress test, with a failure mechanism chosen after seeing the earlier miss.

Keep every command. Independently replay every episode. For every unmodified goal require the same action sequence from the two policies. Use paired percentile intervals with 20,000 draws within each panel. If no native starts change, that panel cannot establish an improvement. Neither panel measures precision after release.

**Portability note.** The [first registration](https://github.com/tomdif/FiberJepa/commit/18ca527) stopped at the preflight check before any follow-up episode ran. All 1,400 reset keys matched. On the two processors, 214 offsets differed by at most 6.94 × 10⁻¹⁸ m. The runner now reads the [exact original numbers](support_stream.json), checks the independently generated values and requires the initial stream digest. Only the runner hash changed.

## Reconstruct the column

The gap repair helped when only an observed height was wrong. It left three native and ten artificially perturbed starts unsolved in the first follow-up. In the three native failures the top two reported centers differed by 23 to 45 mm horizontally. In several noisy starts the last gap was just inside the accepted range but an object already there blocked the approach. A physically plausible ordering can survive errors in individual coordinates.

We next [reconstruct whole columns](../../experiments/packing/columns.py). Assign each elevated target to the closest observed foundation within a cube width. Keep that foundation's horizontal location and use the ordering of the measured heights. Set centers to half a cube height above the table and one further cube height for each level. Leave isolated targets and ambiguous height ties alone. This rule assumes complete vertical columns of identical blocks. It cannot infer overhangs, missing supports or a different intended order from an inverted ranking.

The new rule solved all 13 previously observed failures after we removed an initial height cutoff that excluded one noisy start. These are development observations. The [new lock](columns.json) and [paired runner](../../experiments/packing/column_study.py) specify a further 2,000 independent native starts and 400 additional ones with uniform top-height errors in integer micrometres from −32,000 to +32,000. Compare to the vertical repair on every start. Keep the original grader, seeds independent of both earlier panels, and count every command. The primary comparison is the paired change in native success. Report noisy success, action differences, all failures and 20,000-draw percentile intervals separately.

## Height-only results

| Input panel | Gap repair | Earlier rule | Saved / lost starts | Difference in points, 95% interval | Commands saved per start, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary goal | 997/1,000 | 994/1,000 | 3 / 0 | +0.30 [0.00, 0.70] | 2.00 [0.00, 4.66] |
| Added vertical error | 390/400 | 173/400 | 217 / 0 | +54.25 [49.25, 59.25] | 359.23 [326.54, 392.16] |

The repair changed only five native requests. It saved 1,997 commands over 1,000 starts. The evidence for a native improvement is limited. The noise panel deliberately targets the failure mode. All 217 changes on that panel rescued a timeout and saved 143,692 commands. Both policies failed on ten unchanged noisy goals. For all 1,178 unchanged requests over both panels the action sequences were identical. Replay reproduced all 1,108,993 commands and terminal observations.

[2,800 runs in 1,400 pairs](supports.csv) · [Estimates and replay checks](supports_results.json) · [Download trajectories](https://github.com/tomdif/FiberJepa/releases/download/research-v1/packing-supports.zip)

```bash
python tools/artifacts.py fetch packing-supports
python -m experiments.packing.support_report
```

## Whole-column results

| Input panel | Ordered column | Gap repair | Saved / lost starts | Difference in points, paired 95% interval | Commands saved per start, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary goal | 2,000/2,000 | 1,996/2,000 | 4 / 0 | +0.20 [0.05, 0.40] | 1.23 [0.23, 2.56] |
| Added vertical error | 400/400 | 393/400 | 7 / 0 | +1.75 [0.50, 3.25] | 11.34 [3.10, 21.19] |

Rebuilding a column changed the requested coordinates on every start, including tiny differences that do not affect task success. On ordinary goals it saved 2,454 commands. On perturbed goals it saved 4,537. Independent replay reproduced all 1,629,543 commands. The 11 discordant pairs favored the new rule. With just four such pairs on the ordinary input, an exact two-sided sign test conditional on discordance gives `p = 0.125`, despite the positive percentile interval. The corresponding noisy result is `p = 0.015625`. Treat the ordinary improvement as uncertain.

The test reuses the same four-cube task structure. Complete success on this stream still leaves uncertainty about future failures. A one-sided 95% binomial lower bound is 99.85% for the ordinary panel if resets are independent. The [32-object follow-up](precision.md) separately asks whether rebuilding stacks improves accuracy **after release**.

[All 2,400 pairs](columns.csv) · [Estimates and checks](columns_results.json) · [Download all 4,800 trajectories](https://github.com/tomdif/FiberJepa/releases/download/research-v1/packing-columns.zip)

```bash
python tools/artifacts.py fetch packing-columns
python -m experiments.packing.support_report --columns
```
