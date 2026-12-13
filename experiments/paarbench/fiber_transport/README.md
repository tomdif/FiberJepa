# Fiber Transport

Use the action interface to adapt a visual predictor to changed robot dynamics. Assume that over short periods away from contact, displacement and exit speed are nearly linear functions of command and incoming speed. Fit this response on the source trajectories, then independently from each episode’s observed command and motion history. Four regressions give less weight to large residuals at walls. Under nominal motion or insufficient information the measured response defaults to the source.

For a five-command chunk `u` and an incoming velocity `v`, call the two response matrices `M₀` and `M₁`. They map `[v, u]` to the chunk’s displacement and exit velocity. Let `A₀` be the five command columns of `M₀`. The smallest Euclidean command change for the source model to predict both desired moments in free space is

```text
δu = pinv(A₀) (M₁ − M₀) [v, u]
```

The correction is orthogonal to every change that leaves both source moments unchanged. This preserves how the path varies within that family. Feeding transformed actions to the **predictor only** lets the planner see a change of dynamics while leaving the optimizer, objective, commands sent to the simulator and budget intact. Saturation and contact break the exact identity. We estimate incoming speeds at later boundaries under free motion, bound extreme corrections smoothly and apply 80% of the result. The new motion estimate is used consistently in recent training windows and imagined futures.

The online model update is the same as [Fiber Bridge](https://github.com/tomdif/FiberJepa/tree/main/experiments/paarbench/fiber_bridge) with proprioceptive mixing disabled. At each replan, use the last six transitions for a small independent low-rank predictor update per episode. It follows the PAARBench AdaJEPA v2 last-block adaptation and fresh-evidence reset. See the [MIT attribution](https://github.com/tomdif/FiberJepa/blob/main/licenses/PAARBench.txt). No information about the selected environment, maze layout, success, final distance or ground-truth physics enters the method.

To install, copy this directory to `methods/fiber_transport` in the [pinned PAARBench checkout](https://github.com/ThomasWalker1/PAARBench/tree/0695d8e0649575ecc025a802a4ba0c9de0da4824). Also copy `experiments/paarbench/fiber_bridge/adapter.py` alongside this file as `fiber_bridge_core.py`. The resulting directory is self-contained. Run `python scripts/validate_method.py fiber_transport` there. For the setup and experiment sequence see the [maze study protocol](https://github.com/tomdif/FiberJepa/blob/main/benchmarks/paarbench/maze/protocol.md).
