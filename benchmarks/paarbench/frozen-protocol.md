# Cross-benchmark test of the released Fiber policy

This second experiment asks how well our existing standard PushT system transfers without modification. We recorded the design after running a four-case integration check on T with selection seed 0 and before executing the policy on any test cohort. Published reference scores, sample identifiers and shape names are known.

## Design

Use PAARBench's pinned PushObj target files, sampled indices, simulation, start handling and goal reconstruction. The official task calls `eval_state` on each five-command boundary through 100. It requires the joint norm of pusher and block position errors to be below 20 and the absolute wrapped angle error to be below π/9. The pusher matters here. A hit persists even if later poses leave that tolerance. We use the first such checkpoint. We also report the fraction with a hit in the first 25 commands.

- **Primary** is mean success on the held-out shapes I, small tee and square after at most 100 commands. Use all 450 scheduled draws, repeated across the three released training seeds. Report counts by shape, each fit separately and the arithmetic mean over the three fits. Report results on T, L, Z and + as a secondary panel of 600 draws per fit. The 3,150 trials reuse the same 1,050 draws. The [segment manifest](segments.json) identifies repeated draws.
- Reuse the released standard [Covered controller](../../fiber/posterior.py). Use the `standard-models` checkpoints for seeds 0, 42 and 3072, including the edge and border priors. Keep its preprocessing and nominal T geometry, 25-command horizon, 256 proposals, 12 iterations and fixed search seed 1900. Use four 25-command plans. The policy gets only current and goal RGB images and its own command history, initialized to zero. It never receives a shape name or identifier. Continue every episode even after a hit so the policy cannot infer a grade from the batch order.
- Publish first hits, diagnostic errors, input hashes, sampled indices and the controller's commands. Replay every command from a clean reset and require exact agreement in every recorded checkpoint. Validate the success predicate a second way. Neither the target sequence nor the hidden object poses go through the observation pipe.
- In descriptive comparisons to published baselines, pair observations by target, average the three Fiber fits within each target and use the cluster procedure in the [adapter protocol](adapter-protocol.md). Aggregation over the three drawn shapes gives no measure of sampling error over new shape populations.

## Limits of the comparison

This is **a separate controller comparison**. Fiber brings its own fits, input processing, proposal budget and replanning schedule. The official PAARBench [adaptation experiment](adapter-protocol.md) fixes the visual predictor and planner and also supplies pusher measurements. Only that experiment meets the method interface for a leaderboard row. Both comparisons rely on local simulations.
