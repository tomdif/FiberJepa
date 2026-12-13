# Fiber Bridge

A PAARBench method for the three channel-concatenated pushing settings. Copy this directory to `methods/fiber_bridge` in PAARBench at commit `0695d8e0649575ecc025a802a4ba0c9de0da4824`. Keep that repository's LICENSE and follow its data and installation instructions. Run `python scripts/validate_method.py fiber_bridge`. Evaluate `pushobj` before `pushobj_shift`, then `pusht` with `python scripts/evaluate.py fiber_bridge --setting SETTING --gpus 0`.

## What is fitted

For each physical step, regress displacement and final velocity against the measured action and incoming velocity. The two axes share four scalar coefficients within an episode. A normalized ridge term of 0.001 stabilizes the first fit. Each new command has a position tap and a velocity tap for every subsequent chunk boundary. Their projection predicts where the pusher will be and how fast it will be moving. Different routes to the same position can have different final velocity and different visual effects.

The base predictor still sees each full command sequence through the existing action encoder. Before predicting the next chunk, blend the predictor's proprioceptive channels with the frozen encoding of the estimated sensor reading. The mixing fraction is 0.8. The planner receives the same visual channels, history length and action encoding as the upstream rollout. Its optimizer, objective, horizon and calls are unchanged. Gradients pass through the impulse responses to command variables.

A separate low-rank update predicts the visual and proprioceptive embeddings observed after real actions. Fit all overlapping windows of the last six observed transitions up to depth five. Compare the previous raw forecast to the frozen forecast on the newest sample before learning from it. Reset the episode's correction and both moments when loss exceeds 1.25 times the frozen loss. The learned response itself uses the entire physical observation prefix. No success, target pose, corpus statistics beyond the supplied normalization, or shape label is available to the fitting rule.

## Isolation

Rank-two updates to each final-block matrix and an affine correction to the final LayerNorm are concatenated into one vector per episode. Each row has its own losses, gradient clipping, moments, bias correction, slope estimates and reset decision. Losses are summed over rows solely to take independent derivatives in one reverse pass. Logs report means after fitting. Starting an episode clears the tensor views, observations, impulse fit and optimizer state and restores the original model. No batch statistics or outcome-based adaptation are used.

## Attribution

The last-block parameterization, nested rollout losses and fresh-evidence reset follow [PAARBench AdaJEPA v2](https://github.com/ThomasWalker1/PAARBench/tree/0695d8e0649575ecc025a802a4ba0c9de0da4824/methods/adajepa_v2). See the [MIT notice](../../../licenses/PAARBench.txt). Fiber adds the substep response and its feedback into predicted representations. It implements row-local fitting with a six-chunk memory. A direct comparison to that upstream row alone cannot isolate any one change.
