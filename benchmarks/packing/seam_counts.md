# Does the eight-cube camera fix work on larger scenes?

The [eight-cube intervention](seams.md#fresh-results) removes thin links between large color components and tabletop markings. A change selected on these smaller scenes also helped on the [one two-view failure with sixteen cubes](cameras.md#sixteen-cubes). We have seen the first results with twelve and sixteen. Now keep the same observer and try it on new starts.

## Matched fresh comparison

Use [the same solver and camera settings](cameras.md#what-the-system-knows) as before. Keep two or four 448-pixel square color views. Supply image goals in every condition. Apply the original optical procedure or the [five-pixel opening](../../experiments/packing/seams.py) before the detector reads the images. Hold the model, robot input, planner, calibration, optics and original per-size timeouts fixed. Use all five tasks at both sizes, 80 fresh starts per task. Check seed disjointness, paired starting states, rendered goals and actual physical scoring positions.

At each size report **Clean 2 minus Raw 2** in success percentage points as primary. Include the four-view comparison as a control, total commands with timeouts charged at the cap, counts by task, errors in the selected cube and goal, and ordinary first-hit success intervals. Use 20,000 paired draws within tasks as for eight. Analyze twelve and sixteen separately, keeping all first attempts. No claims about relative model quality from these system comparisons.

Replay every start without the policy, re-estimate the visual inputs and match the action traces and score sites. Recompute every planned burst in the first group at each size. These tests cover a fixed range of orientations, colors, lighting and rigid geometry. They cannot establish performance with real cameras.

[Registration](seam_counts.json) · [Launch](../../experiments/packing/seam_counts.py) · [Rollouts](../../experiments/packing/seam_study.py) · [Analysis](../../experiments/packing/seam_comparison.py)

## Twelve cubes

On the same 400 starts the two-view filter rescued six timeouts and lost no successes. The gain was **1.50 percentage points** [0.50, 2.75]. It saved 35.99 commands [18.34, 56.27] per attempt. Four views gained 0.50 points [0.00, 1.25] and saved 8.38 commands [0.12, 20.42]. The smaller success difference still includes zero.

| Views | Filter | Solved, 95% Wilson interval | By 1,250 | Missed grasps | Commands | Selected positions >10 mm off |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Two | Off | 391/400 [95.78%, 98.81%] | 378 | 381 | 382,546 | 382/5,002 |
| Two | On | 397/400 [97.82%, 99.74%] | 389 | 101 | 368,150 | 103/4,722 |
| Four | Off | 397/400 [97.82%, 99.74%] | 393 | 72 | 367,186 | 74/4,704 |
| Four | On | 399/400 [98.60%, 99.96%] | 396 | 27 | 363,835 | 26/4,643 |

### When an accurate placement disappears

All four remaining filtered timeouts happened on task 4. In each run the robot chose cube 7 at scan 12. At scan 13 the cube was within **1.94 to 3.13 mm** of its physical target. Neither the top detector nor the support assignment produced a new position for it. [The fallback](../../experiments/packing/sight.py) retained its last observed position, **319.97 to 322.01 mm** from the cube. The planner chose that same cube at every subsequent scan until timeout. Repeated choices drive the tail of the error count, so those individual errors are correlated.

Indices are zero-based. The two-view cases are group 1279456 index 0 and group 4105037 indices 5 and 8. The four-view case shares the last reset. The four runs cover three distinct starts. They suggest testing a prediction of where the gripper left the cube, with any new optical reading able to override it. All four timeouts count here.

The replay matched all 1,481,717 commands and every goal and scan. Reconstructing the planner from the saved readings matched all proposed actions in the first group. The analysis regenerated from the released archive.

[1,600 trials](seams12_results.csv) · [Intervals and replay records](seams12_results.json) · [Action archive](../artifacts/packing-seams-12.json) · [Reproduction](../../docs/packing.md#larger-scenes)
