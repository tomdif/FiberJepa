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
