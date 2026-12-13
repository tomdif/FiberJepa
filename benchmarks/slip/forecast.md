# Does visual memory identify grip?

**Yes in this simulator.** After 21 practice moves the grip coefficient can be read from the 16-number memory with R² of **0.851** using visual prediction alone, **0.866** with normal impulse supervision and **0.887** with both normal and tangential supervision. All three controllers see only motion inferred from camera frames and commands. The pressure and shear training targets come from the simulator. The effect on future motion accuracy is much smaller.

[Training comparisons](design.md) · [Evaluation](../../experiments/slip/probe.py) · [All measurements](forecast.json) · [First minus second](contrasts.json) · [Six checkpoints](https://github.com/tomdif/FiberJepa/releases/download/research-v1/slip-fits.zip) · [Digests](../artifacts/slip-fits.json)

## Seeing the contact and forecasting the next push

The first three numbers per row are R² for estimating the constant grip coefficient from the accumulated history. Higher is better. The next four are mean errors across all five coefficients after forecasting 1, 3, 6 or 9 recorded commands. Lower is better. The last column keeps only the original setting, 0.3.

| Training or control | R² at 8 | At 16 | At 21 | Error 1 | Error 3 | Error 6 | Error 9 | Error 9 at 0.3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tempo` | — | — | — | 1.192 | 3.616 | 8.595 | 14.131 | 5.984 |
| `static` | 0.000 | 0.000 | 0.000 | 0.820 | 2.878 | 7.626 | 13.167 | 9.090 |
| `visual` | 0.550 | 0.850 | 0.851 | 0.662 | 2.242 | 6.177 | 11.258 | 7.373 |
| `pressure` | 0.559 | 0.864 | 0.866 | 0.664 | 2.246 | 6.175 | 11.268 | 7.479 |
| `shear` | 0.567 | 0.885 | 0.887 | 0.661 | 2.235 | 6.149 | 11.219 | 7.266 |
| `motion` | 0.570 | 0.893 | 0.895 | 0.658 | 2.230 | 6.151 | 11.228 | 7.256 |
| `label` | 0.584 | 0.919 | 0.921 | 0.669 | 2.251 | 6.194 | 11.284 | 7.394 |
| `forget` | — | — | — | 1.103 | 3.509 | 8.465 | 14.022 | 6.549 |

- `tempo` is the original predictor. `static` trains on varied grip without memory. `visual` learns from errors in visual motion and future contact embeddings.
- `pressure` adds normal impulse prediction. `shear` also predicts sideways impulses and the ratio of summed absolute tangential to normal impulse. `motion` keeps this supervision and drops the **additional** embedding loss. Every arm still uses the original frozen Tempo predictor.
- `label` is a separate training control directly supervised on the coefficient. `forget` zeros the memory of the fitted shear model at prediction time. We omit probes for Tempo and the forced-zero inference control.

Adding shear to pressure reduced error in decoding the coefficient in 63 of 64 held-out groups. The mean R² gain was 0.0209 [0.0179, 0.0243]. Relative to visual memory alone the gain was 0.0363 [0.0327, 0.0400]. On future motion, shear minus visual gave −0.0012 [−0.0036, 0.0013] at one step and −0.0392 [−0.0723, −0.0056] at nine. These are small absolute changes. At 0.3, the original model outperformed every memory variant on the nine-step forecast. Remembering a material and learning to act on that knowledge are different problems. Removing the extra embedding loss gave a slightly higher R² on this fit.

## How to interpret the numbers

**Probe.** At each duration we fit a linear ridge regression from memory to the coefficient. It uses 64 calibration groups (IDs 192–255 from model training) and is evaluated on 64 other groups (960–1023). Every group contains the same number of sequences at each grip. We use the same five coefficients on new shapes, views and commands. Each regression is fit with its own intercept and training standardization and a 0.001 ridge coefficient. The controller never receives the probe's answer. The five groups of predictions from `shear` at step 21 have means 0.023, 0.139, 0.327, 0.625 and 0.926 for true values 0.025, 0.125, 0.30, 0.55 and 1.05. The estimates understate the strongest grip on average. R² is a measure of explained variation. It cannot be interpreted as a completion rate.

**Forecast.** We evaluate 61,440 held-out sequences of 21 recorded commands. At each of three offsets (4, 8 and 12) the predictor receives the history up to that frame. We freeze memory and forecast the next nine commands without another observation. Compare each predicted pose to what the RGB sensor later measured. Combine center error in aligned pixels and angular error in radians multiplied by 24.5 using their Euclidean norm. This gives 184,320 overlapping windows per horizon. The comparisons resample whole groups, retaining all repetitions and time offsets, with 50,000 draws and 95% percentile intervals. All intervals are exploratory and conditional on these fits. This test does not evaluate the policy in feedback.

## Verify

The first check uses the grouped records and the manifests. The second also inspects the six weights, code digests and per-batch sample checksums. The last recomputes the probe and forecasts with a CUDA device. Hardware and precision can cause small numerical differences.

```bash
python -m experiments.slip.audit
python tools/artifacts.py fetch slip-fits tempo-models slip-practice tempo-tournament
python -m experiments.slip.audit --models models/slip
python -m experiments.slip.probe --out results/my-grip-forecast.json
```
