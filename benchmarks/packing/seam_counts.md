# Does the eight-cube camera fix work on larger scenes?

The [eight-cube intervention](seams.md#fresh-results) removes thin links between large color components and tabletop markings. A change selected on these smaller scenes also helped on the [one two-view failure with sixteen cubes](cameras.md#sixteen-cubes). We have seen the first results with twelve and sixteen. Now keep the same observer and try it on new starts.

## Matched fresh comparison

Use [the same solver and camera settings](cameras.md#what-the-system-knows) as before. Keep two or four 448-pixel square color views. Supply image goals in every condition. Apply the original optical procedure or the [five-pixel opening](../../experiments/packing/seams.py) before the detector reads the images. Hold the model, robot input, planner, calibration, optics and original per-size timeouts fixed. Use all five tasks at both sizes, 80 fresh starts per task. Check seed disjointness, paired starting states, rendered goals and actual physical scoring positions.

At each size report **Clean 2 minus Raw 2** in success percentage points as primary. Include the four-view comparison as a control, total commands with timeouts charged at the cap, counts by task, errors in the selected cube and goal, and ordinary first-hit success intervals. Use 20,000 paired draws within tasks as for eight. Analyze twelve and sixteen separately, keeping all first attempts. No claims about relative model quality from these system comparisons.

Replay every start without the policy, re-estimate the visual inputs and match the action traces and score sites. Recompute every planned burst in the first group at each size. These tests cover a fixed range of orientations, colors, lighting and rigid geometry. They cannot establish performance with real cameras.

[Registration](seam_counts.json) · [Launch](../../experiments/packing/seam_counts.py) · [Rollouts](../../experiments/packing/seam_study.py) · [Analysis](../../experiments/packing/seam_comparison.py)
