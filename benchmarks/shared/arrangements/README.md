# Can the policy move the object and bring the fingertip back?

[Generator and replay](../../../experiments/shared/arrangements.py) · [256 development cases](practice.jsonl) · [1,024 reserved cases](new.jsonl) · [Why create new starts?](../families.md)

This is an in-house test in the standard PushT simulator. Each puzzle has a verified solution within 25 bounded commands. The images, dynamics, object and success test are familiar. The reset poses and paths are new. The scenes are deliberately chosen to stress interaction. They do not estimate an average over the demonstration archive or establish performance with other objects.

## Four kinds of goals

| Group | How a puzzle qualifies |
| --- | --- |
| Translate | Move the block at least 95 units with at most 45° of rotation. Move the fingertip at least 85 units. |
| Rotate | Rotate the block at least 60°. Move the fingertip at least 85 units. |
| Return | Change the block position by at least 70 units or orientation by at least 60°. Bring the fingertip within 15 units of its starting position. |
| Avoid | Move the fingertip at least 250 units without contacting the block. A straight line with the same total control must hit and disturb the block and fail the goal. |

These descriptions concern the generating path. The evaluated policy is free to take any legal path that satisfies the native grade. The board is 512 units across. Position is measured at the simulator's reference point, which can differ from a visible region's center. The generator checks final displacement, wrapped angle and feasibility using the simulator. It never calls a learned agent.

## Construction and separation

Sample the object position in the central 110 × 110 square, orientation uniformly around the circle, and a stationary fingertip 150 to 181 units away. Try three straight command segments with a bend near the object, or four segments around it. Reject waypoints outside the inner board, excessive controls and goals outside the requested group. Reset each retained case and repeat its 25 commands in the native simulator. Check both the final state and the first success. The first development-only generator attempt allowed a radius down to 135. It stopped on an unstable reset before any policy trial. The revised minimum keeps the stability assertion and applies to both sets.

Each group uses its own NumPy random stream seeded with the panel seed and group index. Keep the first 64 qualifying cases per group with seed 891509 for development and the first 256 with seed 20116641 for the reserved panel. The first rendered images are all distinct. Both JSONL files contain the initial vectors, goals, solution commands and image hashes for reproducibility. Only the evaluator reads these files. The policy sees the current RGB, goal RGB and five past commands, initially zero. It can remember its own observations and plans. The generator's solution is never used for fitting, proposal generation, scoring or recovery.

The reserved set is public before policy selection. It is withheld from our model development and cannot be considered secret. We use the practice set to examine failures and choose the shared design. The file hashes are SHA-256.

| Panel | SHA-256 |
| --- | --- |
| Practice | `cb0f814d9e3dc7882816627f6c622711d8e82f50b867322c354aa7757399b1df` |
| Reserved | `ec945a09327d9013e0455dd46508d4b339a71951127ca6f41d5e2e16fae1bacd` |

## Evaluation

Each policy gets five commands per decision and a maximum of 50 commands per puzzle. We record the first native success. The Euclidean norm of the combined fingertip and block position errors must be below 20 and the angular error below 20° on the same step. We report both deadlines, 25 and 50. Success at 50 is the primary measure. We keep the four groups equally weighted. Compare one shared controller to the earlier shared planner and to the released INTACT E5 Direct actor with matched feedback. Report different search costs and the use of task-specific heads in E5. Keep three fits together when resampling a case.

## Rebuild

Use the [standard simulator environment](../../../docs/standard.md#environment-and-data). Without `--write` these commands repeat generation and compare every saved value, then cache the paired images locally.

```bash
source scripts/env.sh
python -m experiments.shared.arrangements practice
python -m experiments.shared.arrangements new
```

`--offline` checks saved shapes, constraints, group identities and duplicate starts only. The [unit tests](../../../tests/test_arrangements.py) compare both panels, including the first frame digests.
