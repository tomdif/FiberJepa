# Does a better rectangle model improve pushing on unused PAARBench episodes?

## Primary endpoint

Compare Space with the original [Orbit controller](../orbit/protocol.md) by command 100, averaged equally across bar, square and small tee. These are the three shapes in PushObj Shift. We predict that the complete change improves success. The [registration](lock.json) binds all controller sources, training checkpoints, the [sampling plan](panel.json), practice results and [analysis code](../../../experiments/turns/audit.py) before running any controller on the reserve.

This is a new sample from the same task collection with the upstream simulator and grading rule. Its cases differ from the official test cohorts, and the model, solver and planning schedule differ from the [adaptation comparison](../adapter-protocol.md). It cannot establish a new leaderboard result.

## Separation from development

The [source selector](../../../experiments/turns/segments.py) uses the pinned [PAARBench checkout](https://github.com/ThomasWalker1/PAARBench/tree/0695d8e0649575ecc025a802a4ba0c9de0da4824). For each shape, exclude every source episode in the original selection and test draws at seeds 0, 100, 200 and 300. This leaves 610 sources for I, 616 for square and 607 for small tee. Sample 550 sources without replacement per shape, using one randomly selected offset per episode. The seed is 8471073 plus the zero-based position of the shape in that order.

Set aside the first 100 for each shape. Use only the 100 bars and 100 squares to develop the new rules with model fit 0. Leave the 100 set-aside small tees unused. Preselect the remaining 450 sources per shape for the reserve, 1,350 unique tasks overall. Each has a fresh environment seed. The [compact practice table](practice.csv) includes all 14 versions, including unsuccessful changes. We know the earlier external results and have examined practice failures and [camera-derived forecast errors](forecast.json). The method and parameters were selected on development starts.

There is no new representation training. We reuse the three Orbit fits (0, 42, 3072) and the corresponding motion-only controls. The networks used supervised states and contact dynamics from four upstream training shapes, T, L, Z and plus. The image tracker knows a catalog of all seven outlines and their coordinate conventions. These are new episodes of familiar outlines, with no bar, square or small tee transitions used in network fitting. This design cannot assess generalization to an unknown silhouette.

## Controllers

All five use the same 224 × 224 RGB goal and initial images and subsequent RGB observations. No shape name, success flag, target commands, simulator state or hidden object orientation goes to the controller. For symmetric shapes, the policy tries additional equivalent target angles when it estimates that it has finished. The robot still executes 100 commands in every trial. It never learns which of these angles passes.

| Controller | What changes |
|---|---|
| `rim` | Original Orbit represents a bar or square with two coincident boxes. |
| `split` | Divide the single rectangle into two adjacent halves along its longest axis. Leave its total outline, center of mass and origin intact. Ties split the x axis. |
| `inertia` | Also adjust the predicted translation and rotation of one-box objects using a dimension-based approximation. |
| `space` | Also allow at least 15 commands between forced withdrawals, instead of checking for another at every fifth step. |
| `motion` | Same as Space with the corresponding predictors fitted without the future-embedding loss. All supervised motion targets and the separate representation regularization remain. |

The rotation multiplier is `clip(2400 / J, 1, 2.6)` where `J = (half_width² + half_height²) / 3`. The translation multiplier is `clip(0.96 − 0.06 × rotation_multiplier, 0.81, 0.90)`. The constants are heuristics motivated by practice errors. The change applies to the object prediction only. It does not alter the requested goal, finger response or simulator. The new logic activates on an inferred single box. The small tee serves as a check for unintended changes. Report differing action and frame digests even if scores tie.

## Fixed procedure

1. Verify all hashes, the pinned simulator revision and the complete draw. Reconstruct each goal by replaying the upstream commands in a separate process. Reset to the same source and send images to the controller. The runner uses the registered cyclic order of the five methods within each fit.
2. Reset controller state and Torch planning seed 1900 at each batch of 50. Make two rounds of 192 predictions of length ten at every move. Execute only the first command, including any forced withdrawal. An identical forecast count does not imply equal latency.
3. Use the first successful checkpoint among 5, 10, …, 100. The Euclidean distance across all four positional coordinates of finger and object origin must be less than 20, and the wrapped angle error must be less than 20°. Use the actual full-turn orientation even for a square. There is no consecutive hold. Also report a separate diagnostic in which visually interchangeable orientations qualify. That diagnostic cannot replace a hit.
4. Require exact replay of the actions, grades, error vectors and image hashes. Rerun any interrupted, incomplete batch in the same order. A completed batch is only reusable after successful replay. Record every first hit, all unsuccessful cases, digests and paired controls. Do not distribute upstream images or goal sequences.
5. Evaluate 5 × 3 × 1,350 = 20,250 trials. Grade the 25-command endpoint from the same trajectories for sensitivity. A training fit, observation, replay or checkpoint does not create a new source episode.

## Inference

Take each pair's difference in success, averaging the three fits on a source. Bootstrap whole source episodes independently within each shape, then average the three shape means. Use the 2.5th and 97.5th percentiles of 20,000 draws with NumPy PCG64 seed 27805478. A positive lower endpoint supports an advantage for Space over Orbit by 100 on these shapes and fits.

Report all six paired differences at 25 and 100. They cover Space, Inertia and Split versus Orbit, Inertia versus Split, Space versus Inertia, and Space versus Motion. Only Space versus Orbit by 100 is primary. The other intervals are unadjusted and exploratory. Report wins and losses, per-shape and per-fit hits, all 20 cumulative checkpoints, and how many starts every fit passes or every fit misses. Intervals do not include uncertainty over other shapes, new training jobs or alternate camera systems. A tie cannot establish equivalence.
