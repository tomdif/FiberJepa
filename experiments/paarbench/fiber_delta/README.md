# Fiber Delta

[PAARBench](https://github.com/ThomasWalker1/PAARBench/tree/0695d8e0649575ecc025a802a4ba0c9de0da4824) supplies the visual world model, planner and scorer. This adapter augments [Bridge](../fiber_bridge/README.md) and [Chart](../fiber_chart/README.md) with a frozen network trained on changes in the visual embedding. Each base encoder uses one Chart and one Delta. Both require the optional upstream training split to retrain.

A push across the block and a detour around it can end at the same fingertip position. A position correction alone has limited information about what happened along the way. For each prediction step, summarize the estimated motion up through this step, including path length and accumulated offset. Feed this to the network with the current camera embedding, the change in Bridge's forecast since that image, and Chart's proposed adjustment. Learn a residual and two gates on these changes. Average the resulting embedding with Chart's original forecast to limit overcorrection. This leaves the first plan, goal encoder, recurrent rollout, proprioceptive output and planning objective intact. The adapter has no object pose labels, rewards or future measurements. It adds no persistent online state beyond Bridge.

## Install

Fetch the [two Chart files](https://github.com/tomdif/FiberJepa/releases/download/research-v1/paar-charts.zip) and [two Delta files](https://github.com/tomdif/FiberJepa/releases/download/research-v1/paar-deltas.zip) in the FiberJepa checkout with the artifact tool. Point `--repo` to a clean PAARBench installation. Installation creates a new self-contained directory including the supporting source and weights.

```bash
python tools/artifacts.py fetch paar-charts
python tools/artifacts.py fetch paar-deltas
python -m experiments.paarbench.package_delta --repo PATH_TO_PAARBENCH
cd PATH_TO_PAARBENCH
python scripts/validate_method.py fiber_delta
python scripts/evaluate.py fiber_delta --setting pushobj_shift --gpus 0
```

Repeat with `pushobj` and `pusht` in the upstream environment. See the [registered design](https://github.com/tomdif/FiberJepa/blob/main/benchmarks/paarbench/delta-protocol.md) for controls, provenance and retraining. Retain the [PAARBench MIT notice](https://github.com/tomdif/FiberJepa/blob/main/licenses/PAARBench.txt) for the AdaJEPA v2 components of Bridge. Upstream checkpoints and videos remain subject to their original terms.
