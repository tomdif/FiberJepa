# Fiber Slope

A good visual predictor can still make the wrong command attractive. This adapter keeps the [Delta](https://github.com/tomdif/FiberJepa/tree/main/experiments/paarbench/fiber_delta) rollout and changes the training of its offline visual correction. It uses the same optional training videos, fixed image encoder, measured action response and per-episode online adaptation.

For each demonstrated interval, compare predictions for its actual commands, an alternative and the midpoint between them. The alternative removes the command, introduces drift or changes direction across chunks. Encourage a smaller visual distance to the observed future along commands closer to the demonstrated path. The scale comes from the median change in image features associated with fingertip motion on training clips. A moving object can affect this estimate. We have no ground truth image for a hypothetical command.

`training_rule=slope` uses the directional loss. `training_rule=continued` omits it. Both start with the same Delta weights and take the same number of offline updates. No target object pose, perturbed rollout, motion label or episode outcome is available to the adapter during evaluation. The standard planner still supplies its own image matching objective. See the [training code](https://github.com/tomdif/FiberJepa/blob/main/experiments/paarbench/fit_slope.py).

## Install

From the FiberJepa repository with the [pinned PAARBench checkout](https://github.com/ThomasWalker1/PAARBench/tree/0695d8e0649575ecc025a802a4ba0c9de0da4824) set up separately, run

```bash
python tools/artifacts.py fetch paar-charts paar-deltas paar-slopes
python -m experiments.paarbench.package_slope --repo PATH_TO_PAARBENCH
cd PATH_TO_PAARBENCH
python scripts/validate_method.py fiber_slope
python scripts/evaluate.py fiber_slope --setting pushobj_shift --gpus 0
```

Repeat the final invocation for `pushobj` and `pusht` with the PAARBench environment. The adaptation loop derives from the MIT-licensed AdaJEPA v2 method in PAARBench. Retain the [upstream notice](https://github.com/tomdif/FiberJepa/blob/main/licenses/PAARBench.txt).
