# Fiber Chart

Fiber Chart adapts the pretrained visual JEPA inside the [PAARBench](https://github.com/ThomasWalker1/PAARBench/tree/0695d8e0649575ecc025a802a4ba0c9de0da4824) planner. It uses the optional PushObj training split. The two small networks supplied here require the corresponding upstream pretrained encoders.

At a predicted visual embedding `z`, one network decodes a normalized fingertip position `r(z)`. The other predicts a 384-by-2 matrix `B(z, r(z))` in local channel units. Compute a second position `p` using a linear response fitted to the measured substeps of this episode and the proposed commands. Return a corrected visual embedding

```text
z' = z + B(z, r(z)) (p − r(z))
```

The update vanishes when the two position estimates agree. Its two directions vary with the image. Distinct command paths reaching one endpoint still have different visual forecasts. This preserves a role for the full action path and for the learned pusher–object interaction. The restriction to two directions at a time does not guarantee that the object is unaffected.

**Where it acts.** The first plan is identical to the base rollout. From the second plan on, use [Fiber Bridge](https://github.com/tomdif/FiberJepa/tree/main/experiments/paarbench/fiber_bridge) for the entire recurrent forecast. Modify the predicted visual outputs once at the end. The chart has no access to the goal, rewards, benchmark pose or other rows' observations. The goal and initial visual tokens, action optimizer, control budget and upstream score remain unchanged. Gradients flow through both estimates of position. The chart itself is frozen. The mutable variables are those of Bridge and are reset on every episode.

**Build in the FiberJepa checkout** with `python tools/artifacts.py fetch paar-charts` and `python -m experiments.paarbench.package_chart install --repo PATH_TO_PAARBENCH`. The command assembles this method, copies the two shared modules and adds the two weights to a new self-contained directory `methods/fiber_chart`. Within the upstream checkout, run `python scripts/validate_method.py fiber_chart` and `python scripts/evaluate.py fiber_chart --setting pushobj --gpus 0`. Repeat with `pushobj_shift` and `pusht`. Use the evaluation version and data checksums in the [protocol](https://github.com/tomdif/FiberJepa/blob/main/benchmarks/paarbench/chart-protocol.md).

The last-block parameterization, overlapping prediction loss and reset comparison derive from PAARBench AdaJEPA v2. Retain the [MIT notice](https://github.com/tomdif/FiberJepa/blob/main/licenses/PAARBench.txt). The upstream model and data have separate terms and remain upstream.
