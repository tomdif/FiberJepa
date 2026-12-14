# Beyond a first hit on a fixed arrangement

This is a **new simulation stress test**. It uses OGBench mechanics and our own task generator. The [W0 comparison](README.md) uses different layouts and an earlier stopping point.

## Design fixed before the reserved runs

Keep the two controllers in [the original lock](protocol.json) called `fiber` and `affine`, with no weight changes. Use the same decision logic at every size, with a common completion check after withdrawal. The [extension lock](dense.json) records the generator, scoring script and reserved reset stream. A 32-object tower case with the affine controller was used to exercise the implementation before running the reserve. Development cases are separate.

Every block begins outside the success radius. For each of 16, 24 and 32 cubes, generate 100 new assignments in each of four families. Use a new random subset or permutation of an eight-by-four lattice and the normal OGBench planar jitter and yaw. Choose the following targets independently per episode.

* **Permutation** rearranges every cube among occupied cells.
* **Scatter** moves every cube to a new, irregular flat layout.
* **Pairs** builds towers of height two.
* **Towers** builds towers of height four.

The final three layouts use farthest point sampling in the reachable rectangle, with a minimum target-site separation of 64 mm. Target identity is randomized independently of the repeated display colors. An assignment is rejected at generation time if an initial cell center is within 64 mm horizontally of its assigned goal. No reset or outcome can be dropped by a controller. We use state observations and XYZ-only requested goals. The grader reads the exact physical targets separately. No image identification test is implied.

## Success and precision

Give 3,000, 4,500 and 6,000 actions for 16, 24 and 32 objects, respectively. Run with termination on success disabled. Record ordinary simultaneous success at any point. Keep going until the controller declares completion or the budget expires.

After a withdrawal, if observed positions are all within 22 mm of the requested goal and the hand is above 120 mm, declare completion. Allow 25 quiet commands with open fingers inside the action budget. For the last ten of those commands, require the hand to remain above 120 mm with the scaled gripper closure below 0.2. Every object must remain within the following Euclidean distances of its true target for **all ten steps**.

* **Primary** uses 40 mm and the 400 new 32-cube starts. Report the absolute rate and the paired difference from affine feedback.
* **Precision** uses 10 mm, stricter than the controller's own stopping threshold. Also report rates at both smaller sizes, all timeouts, first hits, declarations and command counts.

Use paired, task-stratified bootstrap intervals across 100 resets per family. Keep model identities fixed. Preserve every action and independently replay each rollout without the controller. The [generator](../../experiments/packing/layouts.py) and [runner](../../experiments/packing/dense.py) contain the full rules. This is a test of the entire controller on unfamiliar arrangements. It is not evidence of physical robot safety or of hardware precision.

## Sixteen cubes on fresh assignments

Both systems first placed all objects on **399 of 400** starts. GripJEPA declared completion and completed the wait in 399, with the blocks remaining within 40 mm on all 399. Only **106 of 400** passed the registered test. The remaining 293 completed waits failed wrist clearance. The median minimum wrist height was 105.33 mm and the median drop over the check was 35.45 mm. The affine system also passed 106.

| Response | First simultaneous | Quiet interval complete | Blocks within 40 mm | Hand and blocks within spec | Also within 10 mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| GripJEPA | 399 | 399 | 399 | 106 | 106 |
| Affine | 399 | 399 | 399 | 106 | 105 |

Among the 399 completed waits, the median of the worst object error over the final ten steps was 1.90 mm for GripJEPA and 3.81 mm for affine feedback. These are conditional measurements. They exclude the timeout and are separate from the pass rate.

Both controllers timed out building towers at index 9. The observed request for cube 14 had a center height of 243.76 mm. The grading site was 140 mm high. The controller sees an observation after physics has run on the goal scene. Its geometry can depart substantially from the target used for scoring. See the [analogous native problem](supports.md). The main test retained the original goal reader.

[All 800 episodes](dense16.csv) · [Breakdown](dense16.json) · [Actions and replay receipts](https://github.com/tomdif/FiberJepa/releases/download/research-v1/packing-dense-16.zip) · [Checksums](../artifacts/packing-dense-16.json) · [Score calculation](../../experiments/packing/dense_report.py)

```bash
python tools/artifacts.py fetch packing-dense-16
python -m experiments.packing.dense_report 16
```

## Twenty-four and thirty-two cubes

**The primary 32-cube score was 112/400** for GripJEPA, 28.00% [26.25, 29.75]. Affine control passed 110. Ten starts passed only with GripJEPA and eight only with affine feedback. The paired advantage was **0.50 percentage points [−1.50, 2.50]**. The registered difference is inconclusive. On the 10 mm secondary test, the difference was +2.50 points [0.50, 4.50], with 14 gains and four losses. Intervals are nominal and do not adjust for multiple comparisons.

| Count | Response | First hit | Wait complete | Blocks at 40 mm | Blocks at 10 mm | Full check at 40 mm | Full check at 10 mm | Commands |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | GripJEPA | 399 | 399 | 399 | 389 | 112 | 108 | 884,317 |
| 24 | Affine | 399 | 399 | 399 | 386 | 112 | 104 | 885,196 |
| 32 | GripJEPA | 399 | 399 | 399 | 279 | 112 | 104 | 1,326,694 |
| 32 | Affine | 399 | 399 | 399 | 255 | 110 | 94 | 1,320,990 |

Each row has 400 starts. The two columns headed “Blocks” ignore wrist height and finger closure but still require the entire quiet interval. On the 399 completed waits at 32 cubes, the median worst error was 6.33 mm for GripJEPA and 8.06 mm for affine. At that size GripJEPA used 14.26 more commands per start [−11.93, 41.16] and registered 579 missed grasps to affine's 370.

| 32-cube family, 100 each | GripJEPA first | 40 mm with clearance | 10 mm with clearance | 10 mm blocks alone | Missed grasps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Permutation | 100 | 0 | 0 | 30 | 492 |
| Scatter | 100 | 0 | 0 | 81 | 40 |
| Pairs | 100 | 13 | 8 | 72 | 27 |
| Towers | 99 | 99 | 96 | 96 | 20 |

On both sizes, 287 full checks failed solely on wrist height for GripJEPA. The controller withdraws higher over tall structures and allows too little headroom on both flat tasks. On 32 cubes the median minimum wrist height during the check was 105.43 mm, below the 120 mm requirement. The [withdrawal test](withdraw.md#results) isolates this mechanism on fresh arrangements. Raising the wrist increased the 40 mm score from 113 to 399 on those 400 starts. Even a perfect withdrawal cannot fix the remaining placement errors by itself.

### Two distinct timeouts

* At 24 cubes both methods looped on tower case 21. Blocks 16 and 21 were repeatedly selected. The observed third height of about 117.6 mm put the required support outside the allowed vertical gap. The largest discrepancy between a reported center and its target was 21.05 mm.
* At 32 cubes both methods timed out on tower case 2. No requested center was more than 0.26 mm from its scoring target. The last loose cube, 27, was about 42 mm horizontally from another tower. A 45 mm obstruction rule interpreted the tower as lying over that cube. GripJEPA removed and restored block 22 repeatedly. Replacing the obstacle before moving the blocked cube undid the clearance.

[24-cube trials](dense24.csv) · [24 scores](dense24.json) · [24 traces](https://github.com/tomdif/FiberJepa/releases/download/research-v1/packing-dense-24.zip) · [32-cube trials](dense32.csv) · [32 scores](dense32.json) · [32 traces](https://github.com/tomdif/FiberJepa/releases/download/research-v1/packing-dense-32.zip)

All 2,400 control episodes across the three counts have independent replay receipts. No unsuccessful starts were excluded.

```bash
python tools/artifacts.py fetch packing-dense-24 packing-dense-32
python -m experiments.packing.dense_report 24
python -m experiments.packing.dense_report 32
```
