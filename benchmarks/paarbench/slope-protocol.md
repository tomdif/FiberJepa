# Does improving the direction of a plan help the robot?

A prediction can have low average error and still send the optimizer the wrong way. Imagine pointing a little farther right. Even if the predicted image looks plausible, it matters whether that movement makes the goal appear closer. [Slope](../../experiments/paarbench/fiber_slope/README.md) tries to teach these differences with a second training objective.

## Decision before the benchmark

The **primary comparison** is Slope minus Continued on PAARBench PushObj Shift at 100 commands. Both use the same 496,386-parameter visual correction for each encoder. Start from [Delta](delta-protocol.md) and run 24 additional epochs using identical data, minibatch order, optimizer, checkpoint rule, online updates and planner. Only the weight on the ordering objective changes. Use three public test cohorts, 450 draws in total, equally weighted across I, small tee and square. Count a win for this objective if the lower end of the two-sided 95% percentile interval exceeds zero. Use [20,000 paired resamples](../../experiments/paarbench/paired.py) of source episodes within shape, seed 492317. Include gains, losses and the sensitivity to repeated episodes. Report the result regardless of sign.

Use [the pinned upstream benchmark](https://github.com/ThomasWalker1/PAARBench/tree/0695d8e0649575ecc025a802a4ba0c9de0da4824) with [these files](slope.sha256) and the existing [Delta lock](delta.sha256). No selection sweep or new target-specific hyperparameters. Run Slope on Shift, regular PushObj and PushT using the upstream evaluation entry point. Run Continued on Shift using the same runner with the training rule changed. Treat the other two settings, comparisons against prior methods and intermediate budgets as descriptive. The control is local. We have made no leaderboard submission.

We knew results of earlier controllers on these targets, including Delta's Shift result. We had not evaluated Slope or Continued on a scored target at registration. This comparison does not establish generalization to independent public tasks.

## What was trained

Reuse the [Chart split](chart-protocol.md), 7,273 training windows and 824 validation windows from different training videos. Each training window gives 15 intervals. For each interval, compare three paths ending at the same time in the forecast. The first follows the recorded actions, the last removes them, adds a drift or bends the path, and the middle averages those two plans. **Only the recorded path has an observed future image.** The other two are hypothetical. Equal fingertip motion can still have very different effects on an object.

The first objective matches the recorded future and the amount of visual change, as in Delta. For all three paths add 0.15 times the squared change from the original Delta forecast. Slope also penalizes reversing the expected ordering of visual errors, using a margin equal to half the median visual variation associated with the predicted fingertip displacement. Interpolate a monotone curve from training images. Use this term on the 102,486 of 109,095 intervals where the three corresponding finger forecasts stay inside the central square. The two coefficients are 0.7 and 0. Both use the final epoch, training seed 43502971. [Training](../../experiments/paarbench/fit_slope.py) · [Loss](../../experiments/paarbench/slope.py) · [Weights](../artifacts/paar-slopes.json).

## Calibration

Keep half of the visual correction, as in Delta. We also probed a quarter and the full correction on 200 validation clips. The half correction led on both sets. The remaining 624 clips were checked after that choice. The validation split has also been used for predictor diagnostics and model selection in prior work. These are offline checks on PushObj videos with two frozen encoders. The second row uses the PushT encoder on those same videos.

| Encoder | Delta | Continued | Slope ¼ | Slope ½ | Slope full |
| --- | ---: | ---: | ---: | ---: | ---: |
| PushObj, first 200 | 116 | 116 | 125 | 128 | 117 |
| PushT, first 200 | 91 | 92 | 93 | 94 | 91 |

Counts measure the **predicted fingertip** ending within 20 units of the recorded endpoint after optimizing 25 commands. No simulator or online correction is involved. At zero physical action we also compare the gradient of visual mismatch with the gradient of squared fingertip endpoint error. A negative dot product means that locally the two directions disagree.

| Encoder on remaining 624 | Training | Finger hits | Opposed directions | Final visual MSE on recorded commands |
| --- | --- | ---: | ---: | ---: |
| PushObj | Delta | 318 | 161 | 0.1774 |
| PushObj | Continued | 313 | 161 | 0.1740 |
| PushObj | Slope | 372 | 120 | 0.1749 |
| PushT | Delta | 279 | 144 | 0.5918 |
| PushT | Continued | 278 | 143 | 0.5906 |
| PushT | Slope | 292 | 118 | 0.5939 |

Both encoders improve the finger check against Continued while slightly increasing final visual error. Neither check requires the object to reach its target. [Full records](calibration/) include the losses in every epoch and all probed strengths.

## Reproduce

Follow [Delta](delta-protocol.md#reproduction-and-isolation) through feature caching. Place the released Chart and Delta weights in this repository. To refit instead of fetching `paar-slopes` use the upstream environment, both roots on `PYTHONPATH`, and an empty `scratch/slope` folder.

```bash
cd research/PAARBench
python -m experiments.paarbench.fit_slope
python -m experiments.paarbench.slope_probe pilot
python -m experiments.paarbench.slope_probe remaining
cd ../..
mkdir -p models/paar-slope
cp scratch/slope/*/*.pt models/paar-slope/
```

The exact run below verifies released bytes, so use a separate directory for independent fits. The upstream checkout is at `research/PAARBench` and its environment at `research/PAARBench/.venv`. Use a fresh adapter directory and empty result folders. From the Fiber-JEPA root on Linux with CUDA, after installing the upstream targets and models, run the following.

```bash
python tools/artifacts.py fetch paar-charts paar-deltas paar-slopes
python -m experiments.paarbench.slope_audit --weights
python -m experiments.paarbench.package_slope --repo research/PAARBench
bash scripts/paar_slope.sh
```

The upstream validator passed. Two upstream adapter checks skipped because no observations were supplied. We also used generated images and actions to exercise both encoders and the PushObj control, changing the other 49 episodes in a 50-row batch. For each of seven update calls the first row's tracked values remained exactly equal, the neighbor changed and the cross-row command gradient was zero. This is a finite test of those pathways. [Isolation observations](calibration/slope-isolation.json).

```bash
cd research/PAARBench
source .venv/bin/activate
export PYTHONPATH=../..:.
python -m pytest -o addopts= -q tests/test_adapter_reset.py -k fiber_slope -rs
python -m experiments.paarbench.slope_isolation
```
