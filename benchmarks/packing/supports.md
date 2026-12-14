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
