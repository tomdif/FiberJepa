# A short contact test and longer detours

The earlier [turn task](../turn_return/design.md) proved that a solution exists in 75 moves. It left a question open at 25 moves. If the planner missed, was an earlier solution even possible? This time every single push has a constructive solution in 25 moves. Separately test whether changing the contact search damages control in rooms and in the two joint-control simulators. All draws below are generated before running any of the competing policies on them.

## Contact within 25 commands

Use [the waypoint generator](../../../experiments/shared/combined_push.py) with seed 65214669. Generate **512** new stationary starts in each of the four earlier groups. Use the same constraints on the motion of the T and fingertip, and the same native grade. One pair of images defines the entire motion request. The model sees no waypoints, start pose, case identifier, group, feasibility or deadline. These draws have different geometry and timing from the earlier 75-command arcs.

Sample the T origin uniformly in the central square from 176 to 336, its angle and the fingertip bearing uniformly on the circle, and fingertip distance from 150 to 182. Draw three independent waypoints in the square of half-width 115 around the T. Choose the last point at the start or independently on the annulus of radius 75 to 181. Allocate at least two moves to each segment. After meeting the command bounds, assign each spare move to the segment with the largest maximum per-axis step. Use constant commands along each segment. Reject infeasible segments and invalid resets. Run physics, require contact, apply the movement group filters, and verify the native solution from the original reset in a second run. Retain the first qualifying cases in draw order. Check that every image hash is new relative to the earlier constructed [short](../arrangements/README.md), [turn](../turn_return/README.md) and [actuator](../response/cases.md) draws.

These are conditional samples. They overrepresent difficult but feasible rotations, especially fast rotations on which the fingertip must return. The four direction changes and their parameter choices belong to the evaluator. The planner cannot retrieve a known solution. Parameters and acceptance rules were tested with a separate generator-only pilot. No accepted pilot case is eligible.

## Routes without source recordings

The previous procedure exhausted eligible FourRoom source episodes. TwoRoom has no unused eligible episodes after the training prefix. [Generate](../../../experiments/shared/combined_rooms.py) 512 new cases for each task. Render both frames from the simulator and keep the actual endpoint image after executing the route, including any moving distractors. Run the entire solution twice. Verify both image hashes, the native first success and the final marker position. Every reset receives the recorded seed. A separate pilot uses different seeds and two cases per group.

* **TwoRoom** uses the ordinary simulator and a five-unit speed. Cross a vertical or a horizontal wall, with a single opening located near either end. Vary the opening and the two positions with independent draws. Both endpoints are on the side away from the opening along the wall. Alternate direction within each group. Require a route within 90 commands.
* **FourRoom** uses the H-JEPA simulator, its 2.5-unit speed and its default moving distractions. Sample two positions in adjacent quadrants, close to opposite sides of the same wall. Close exactly the door connecting them. Require a three-door detour through the two other quadrants. Balance the four closed doors and both travel directions. Require a verified route within 210 commands.

All simulator parameters, coordinates and route solutions are evaluator-only. The controller has to infer the passage from the images. The room tests are new tasks in these simulators and have no official ranking.

## Policy selection and evaluation

Keep one checkpoint per fit across all tasks, including the two camera intervals. Choose the training condition only from the [proposal practice rule](../hindsight/design.md). Choose the search change only from the [forecast reuse comparison](../secants/design.md). Test the [preselected correction](../response/practice.md) on top of them. Include the previous Unified controller with the same 641-forecast budget. Report the fitting and computational costs. No modification is selected using reserved tasks, any independent control-response results or the external comparisons. Freeze all panels, variants, first-hit rules, analysis and artifact hashes before grading.
