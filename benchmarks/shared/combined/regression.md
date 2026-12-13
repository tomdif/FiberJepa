# Retesting the combined checkpoint on earlier draws

Does a single fixed combination carry over to the specific tests that led to it? The [new study](protocol.md) uses different episodes to test that question prospectively. This separate check is descriptive. All earlier data have either been available during development or belong to a separate registered comparison. These runs cannot alter the model, its training procedure, search, weights or the design of either comparison.

Use the [frozen package](https://github.com/tomdif/FiberJepa/tree/b7c58c7) at both camera rates with its selected path training and original refinement. No task flag. Use all three training fits on a single A100 with the same batch sizes, precision, action convention, histories, simulator fork and first-hit rules as the earlier Unified and turn studies. Repeat every failed attempt as well as every success in a fresh simulator using the logged requests. Report paired gains and losses against the earlier policy for the matching camera rate when available.

| Historical source | Rows per fit | Schedules | Attempts across fits |
| --- | ---: | --- | ---: |
| LeWM public starts in four domains with history, the same starts with zero history and the 50-start panel | 2,600 | 5 | 7,800 |
| Public H-JEPA Cube, PushT and FourRoom starts | 150 | 5, 10, reference | 1,350 |
| The original short confirmation | 5,376 | 5 | 16,128 |
| First transfer draw | 1,536 | 5 and 10 | 9,216 |
| Additional transfer draw | 1,690 | 5 and 10 | 10,140 |
| Turns with and without return | 1,024 | 5, 10, reference | 9,216 |
| **Total** | | | **53,850** |

For the reference clock, take one real observation after each ten commands until ten remain. Use fresh observations for the two last blocks of five. Preserve the ten-command model’s existing internal phase, pending tail, visible movement estimate and previous requests. For a skipped observation the wrapper only releases the last five requests from the preceding ten. The observation is unavailable to the policy. Compare first hits up to the last possible extra look with the strict ten-command run and publish any changes. The other schedules do not receive a final extra image.

Use the [existing comparison on independent turns](../turn_return/protocol.md) exactly as registered. Its formal primary Fiber variant remains `late_final`. The comparison of the combined policy on the same 256 goals is a secondary check. It uses all 64 selected indices per group across all three fits, irrespective of success. The external runs are the same ones as in that study.

Additional training, weights, elapsed compute and some evaluation hardware differ across controllers. Reused data, repeated starts, several clocks on the same cases and outcomes for related fitted models make a single aggregate success rate misleading. Report per-panel performance. The new one-checkpoint result can be better or worse than any earlier result.
