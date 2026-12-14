# Where can a cube wait without getting trapped?

Two [one-centimetre failures](precision.md#results) made a specific problem visible. The previous planner could put an object in the space between four others. When it came back to pick it up, there was little room for the fingers. Repeated lifts disturbed adjacent cubes and the policy used the full budget.

## Diagnosis and pilot

We ran Graph again, reconstructing both exact terminal states. On start 35 the policy made 94 transfer decisions. In 11 of its last 16 decisions it tried to bring cube 20 from near (425, 2) to (465, −120) mm. On start 68 it made 92 decisions and repeatedly returned to cube 1 near (420, −82) mm. Its four nearest neighbors finished only 58–63 mm from its center. The earlier buffer heuristic traded distance to other cubes against carry distance and left a clear strip unused near the edge of the reachable surface.

We changed how the policy picks a **temporary** destination. Both variants align the cube with the workspace on release. Rim searches a denser grid including the perimeter. Shelf can instead stack the cube on top of a completed, exposed low column if the best clear spot has less than 80 mm of separation. An eligible column must have no unfinished goal above it. It and its requested supports must be within 5 mm of their goals. If none qualify, use Rim. The next decision still follows the original support rules.

Both variants passed on the two old failures, making no detected grasp errors. Rim used 3,141 and 2,946 commands, Shelf 3,081 and 2,929. We also tried the two changes on the older miss at index 48 using Graph and on all three affine failures with the affine controller. On 15 development permutations, indices 22 to 36, Graph, Rim and Shelf each passed 15 times. They used 3,688.60, 2,919.87 and 2,886.27 commands per start, with 93, zero and zero detected misses. These runs informed the new comparison.

## Plan before the new runs

Generate 100 fresh layouts per family with the [same generator](../../experiments/packing/layouts.py). All 400 seeds must be disjoint from those in the four preceding 32-cube streams. Keep the [strict grade](precision.md#protocol-fixed-before-the-new-stream), 6,000 commands including release and quiet checks, state observations, projected column goals and identical correction rule. Replay all 1,600 action streams without the controller. Check each first-hit time, score history and final observation.

* **Primary** is the number of commands saved by Shelf against Graph on the 100 dense permutations, averaging within-start differences. Include the full 6,000 for each timeout. Report two-sided 95% percentile intervals with 20,000 paired resamples. Check the number of strict successes alongside the saving. Require at least as many observed successes for a practical win. This count safeguard cannot establish equal underlying reliability.
* Keep Rim as a simpler comparison to see how much vertical storage contributes. Also test Shelf with the fitted affine response in place of GripJEPA. All other comparisons are descriptive. Include all four families, counts of temporary placements and how often an elevated one was used.

[Registration](parking.json) · [Controller](../../experiments/packing/parking.py) · [Trial and replay](../../experiments/packing/parking_study.py)
