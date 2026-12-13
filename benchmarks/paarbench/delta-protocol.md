# Can a better prediction of change improve pushing?

[Delta](../../experiments/paarbench/fiber_delta/README.md) estimates the change in the visual embedding since the latest image. It uses predicted motion of the finger up to each forecast and sees neither the goal nor the object's true pose. A learned residual can put more weight on the measured starting image when a model predicts too much change. It can also erase genuine motion and make a bad plan look promising.

## Decision before scoring

Run the upstream [PAARBench](https://github.com/ThomasWalker1/PAARBench/tree/0695d8e0649575ecc025a802a4ba0c9de0da4824) script once per setting with the [fixed configuration](../../experiments/paarbench/fiber_delta/method.yaml) and [checksummed files](delta.sha256). Use the same base checkpoints, planner, observations, goal, 100-command cap, success condition and test cohorts as [Chart](chart-protocol.md). The online parameters are unchanged. There is no selection sweep. All three settings use half the learned correction. No external submission.

**Primary comparison.** Estimate Delta minus Chart in success percentage points on PushObj Shift, across 450 test draws with equal weight on I, small tee and square. Use the same [20,000 paired resamples by source episode within shape](../../experiments/paarbench/paired.py), seed 492317. A positive lower endpoint of the two-sided 95% percentile interval supports improvement on these cohorts. Include losses, gains and overlap sensitivity even when the comparison is inconclusive.

**Descriptive results.** Report all 600 PushObj and 450 PushT draws, timing, memory, task breakdowns and comparisons with Frozen, Response, Bridge and published AdaJEPA v2. Restrict claims to the cohorts tested. Earlier results for these public targets, including both Chart PushObj settings, were known during development. No Delta run on a scored target preceded this registration. These are repeated comparisons on public data.

## How the correction was selected

Reuse the [Chart split and filters](chart-protocol.md). Each of the 7,273 training windows yields 15 intervals with lengths of one to five five-command chunks, for 109,095 examples. The 824 validation windows come from other videos. The only labels are future visual embeddings. Inputs use actions, fingertip position and velocity, and camera frames from the optional PushObj training set. The edges are underrepresented because all six sampled finger positions must be at least 18 units inside the board.

Fit 496,386 new parameters per pretrained encoder for 60 epochs, seed 564903. Add to the mean squared visual error a quarter of the squared error in the predicted length of the embedding change per dimension. Use half the mean of the five horizon errors relative to Chart plus half the final relative error to select a checkpoint. The selection is from 13 recorded evaluations at epoch one and multiples of five. The minimum occurred at epoch 10 on PushObj and 35 on PushT. Online updates are absent in these offline checks.

| Task | Chart final MSE | Full correction | Half correction | Chart hits | Full | Restore readout | Tangent | Half |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PushObj | 0.19570 | 0.18072 | 0.18060 | 112 | 105 | 113 | 109 | 116 |
| PushT | 0.76737 | 0.55621 | 0.59991 | 80 | 87 | 81 | 78 | 91 |

MSE measures embedding prediction error after 25 commands. Hits count endpoints within 20 units of the recorded finger after optimizing a plan using the same 200 validation windows per encoder as Chart. This uses the **predicted** fingertip and ignores object success. The full update improved the prediction loss on both sets but hurt the finger check on PushObj. We then tried [three restrictions](../../experiments/paarbench/delta_guard.py). Reproject to Chart's initial finger estimate, subtract Chart's estimate of the component that moves the readout, or use half the correction. We chose half because it led on finger hits on both sets and kept both final visual errors below Chart. These checks guided development and cannot independently validate the method. See all [validation curves and probes](calibration/).

## Reproduction and isolation

Follow the [Chart setup](chart-protocol.md) through feature caching. Keep the two original [Chart weights](../artifacts/paar-charts.json) in `models/paar-charts`. With the upstream environment active and both repositories on `PYTHONPATH`, run from `research/PAARBench` in a clean scratch area.

```bash
python -m experiments.paarbench.fit_delta
python -m experiments.paarbench.delta_probe
python -m experiments.paarbench.delta_guard
cd ../..
mkdir -p models/paar-delta
cp scratch/delta/delta_*.pt models/paar-delta/
python -m experiments.paarbench.package_delta --repo research/PAARBench
```

Alternatively fetch the [published Delta weights](../artifacts/paar-deltas.json) before packaging. The first training launch had chained a call to an upstream evaluation routine returning no model. We separated that call before fitting. No benchmark job ran during troubleshooting.

The upstream validator passed. The upstream reset suite passed its idempotence test and skipped two checks because they supply no measurements. The [supplementary test](../../experiments/paarbench/smoke_adapter.py) used generated inputs, 50 rows and seven updates with each encoder. For the first row, each terminal visual gradient was finite and nonzero on its own commands and exactly zero on the other 49 rows. The base guard, episode buffer, actuator fit and installed low-rank corrections all cleared on reset. This checks the tested pathways without claiming complete independence from every possible implementation detail.

```bash
cd research/PAARBench
python scripts/validate_method.py fiber_delta
python -m pytest -o addopts= -q tests/test_adapter_reset.py -k fiber_delta -rs
python -m experiments.paarbench.smoke_adapter fiber_delta pushobj --batch 50
python -m experiments.paarbench.smoke_adapter fiber_delta pusht --batch 50
for setting in pushobj_shift pushobj pusht; do
    python scripts/evaluate.py fiber_delta --setting "$setting" --gpus 0
done
```
