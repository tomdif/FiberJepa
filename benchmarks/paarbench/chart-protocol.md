# Does lifting a measured position into the visual embedding help planning?

This is a prospective test of [Fiber Chart](../../experiments/paarbench/fiber_chart/README.md). All settings, test cohorts, evaluation scripts, checkpoint hashes, budgets, grading and paired resampling follow the [pushing protocol](adapter-protocol.md) at PAARBench `0695d8e0`. Previous results for the same public cohorts are known, including Bridge on PushObj and Shift. The new method has been checked on the optional training split and on generated inputs. No scored episode with this method precedes this registration.

## Hypothesis and test

With a differentiable estimate of the fingertip position, correct predicted visual channels along two learned directions. We expect this to improve the gradient used to optimize commands. This could also hurt planning if the correction moves object features or encodes finger motion differently from the goal.

**Primary.** Compare to [Bridge](bridge-protocol.md) on all 450 PushObj Shift draws. The reported measure is Chart minus Bridge in success percentage points, weighting I, small tee and square equally. Use the two-sided 95% percentile interval from 20,000 source-episode resamples within shapes, PCG64 seed 492317. A lower bound above zero supports an improvement on these cohorts at the shared settings. A higher point estimate alone is insufficient.

**Secondary.** Report all 600 PushObj and 450 PushT results, comparisons to Frozen, Response, Bridge and published AdaJEPA v2, source overlap sensitivity, per-shape outcomes, runtime and memory. No test retries for performance, new target selection, extra planner calls or changes to the upstream scorer. Use a single fixed [configuration](../../experiments/paarbench/fiber_chart/method.yaml) for all three settings, with no new selection columns. The predictor update rate of 0.002 and the other online parameters match Bridge on both PushObj cohorts. The PushT comparison may also reflect a different rate if its Bridge sweep selects one. No external submission.

## Offline development

Chart uses more training information than Bridge. It receives **only** RGB, fingertip position and velocity, and executed commands from the optional training data. The two new 371,716-parameter networks are each tied to one encoder by weight digest. Keep both remote base checkpoints frozen. The chart weights remain fixed across and within evaluations. The episode-specific actuator function and optimizer are still fitted independently per row and cleared on reset. On the first plan no commands have been observed, so there is no correction. The initial image and goal always use the original encoder.

The [cache builder](../../experiments/paarbench/features.py) splits 7,200 training videos into 6,480 training and 720 validation videos using PCG64 seed 448671. Draw two windows per video. Each comprises 25 physical commands and six images at five-command intervals. Exclude windows where the fingertip is within 18 units of the edge or outside the visible area in any reading. This leaves 7,273 training and 824 validation windows. The filter is a limitation, as the evaluation can send the pusher off screen. The optional upstream validation set is unused.

We first tried linear changes of coordinates and quadratic to fourth-order extensions. For the learned version, train a readout for 60 epochs to estimate the normalized position from authentic frozen visual embeddings. Then freeze that readout, fit the two local visual directions to multi-step errors using the training-split mean actuator response and check the readout after the update. The loss is visual MSE plus a coefficient times squared normalized position discrepancy. The second fitting stage showed validation overfitting late in training. We selected the 20th epoch and coefficient 0.4 for both encoders, applying the full update. The validation set guided this decision. The chart is fitted to response-conditioned predictions without online low-rank updates. Online deployment adds the current episode's updates.

| Encoder | Position error before → after | Change in mean visual MSE | Within 20 in an offline planning check |
| --- | ---: | ---: | ---: |
| PushObj | 10.70 → 2.28 | −5.16% | 87 → 112 of 200 |
| PushT | 16.92 → 4.84 | −9.33% | 66 → 80 of 200 |

The position error uses the chart's own readout, which also contributes to its training objective. It is no independent measure of control. The [planning check](../../experiments/paarbench/plan_check.py) optimizes a 25-command sequence from zero, with Adam at 0.1, 100 steps, cosine decay and the upstream temporal weights. It measures the **predicted** final fingertip position against the actual fingertip position of the goal in 200 development windows. It uses a fixed response and leaves out online updates, object motion grading and repeated observations. It provides no benchmark score. See [every validation curve, projection and diagnostic](calibration/) and the [weights and checksums](../artifacts/paar-charts.json).

## Reproduce the offline fits

Follow the [upstream setup](https://github.com/ThomasWalker1/PAARBench/tree/0695d8e0649575ecc025a802a4ba0c9de0da4824), including its pinned push checkpoints. From the FiberJepa root, use a PAARBench checkout at `research/PAARBench` with its Python environment active and a fresh scratch directory. The upstream data downloader verifies the training manifest. The cache contains training observations and is never packaged.

```bash
export PYTHONPATH="$PWD:$PWD/research/PAARBench"
cd research/PAARBench
python scripts/download_data.py
python -m experiments.paarbench.features --folder ../../scratch/tokens --workers 5
python -m experiments.paarbench.calibration
python -m experiments.paarbench.fit_chart --target ../../scratch/short
python -m experiments.paarbench.plan_check
cd ../..
python -m experiments.paarbench.package_chart pack
```

Use the [installation instructions](../../experiments/paarbench/fiber_chart/README.md) with these weights or the published weights. The published files came from repeating training for the two nonzero consistency coefficients. The validation curves agreed exactly with the corresponding first fits at recorded precision. The selection of checkpoints, other offline variations and prior use of these targets make this a local method comparison.
