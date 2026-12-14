# Can the shared embedding improve fine motion?

Small movements in the early [development study](interventions.md) exposed a weakness. On some real robot streams a separate linear fit tracked the next few sensor readings better than the full predictor. A simple physical extrapolation can preserve small differences that a compressed representation loses.

This is a **secondary experiment**. It was added after looking at development results, while fitting the first ten-source readout and before evaluating the eleven-source models. The [primary checkpoint](protocol.md) stays unchanged. Report both versions of this extension, including regressions.

## Results on held-out recordings

**The extra readout cut CRIA arm-position error from 6.88 to 4.16 mm on the eleven-source network. Most of that gain remained when the new gate could not see the embedding.** On SoundAct the embedding connection itself lowered the error by a further **4.18 mm** [3.49, 4.83]. This is the clearest benefit of that connection across these measurements.

[All scores](scores/refinement.csv) · [Fixed weights](frozen/refinement.json) · [Eleven-source comparison](scores/paired/precision11_latent_vs_precision11_local.json) · [Ten-source comparison](scores/paired/precision10_latent_vs_precision10_local.json) · [Four checkpoints and ledgers](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-refinement.zip) · [Archive checksums](../artifacts/multimodal-refinement.json)

All entries give mean translation error in **millimeters** after eight samples. Smaller is better. SoundAct averages every valid origin within each demonstration before averaging demonstrations. The other rows use the [four-origin panel](results.md#where-do-simpler-motion-predictors-win). The two CRIA columns compare known setpoints with forecasting without them.

| Model | DROID | SoundAct | CRIA | CRIA passive | New tasks | New tasks passive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ten sources, parent | 65.04 | 34.16 | 7.02 | 8.92 | 8.02 | 9.94 |
| Ten, local | 63.46 | 32.54 | 4.20 | 4.39 | 4.35 | 4.57 |
| Ten, latent | 62.74 | 28.88 | 4.14 | 4.24 | 4.30 | 4.47 |
| Eleven sources, parent | 65.51 | 35.83 | 6.88 | 9.16 | 7.52 | 9.47 |
| Eleven, local | 63.84 | 33.66 | 4.18 | 4.40 | 4.33 | 4.52 |
| Eleven, latent | 63.29 | 29.49 | 4.16 | 4.35 | 4.34 | 4.42 |

The eleven-source embedding connection reduced DROID error by 0.55 mm [0.11, 1.00] over local. On the main CRIA task that change was just 0.014 mm [−0.035, 0.062]. On five unfamiliar CRIA tasks the local and latent fits were also indistinguishable. Each interval is an unadjusted 95% paired interval over episodes. The ten-source fit also benefited from the embedding on SoundAct, by 3.65 mm [2.97, 4.33].

### Remaining limitations

- The eleven-source latent readout **still lost to separate regression** by 0.425 mm [0.274, 0.574] on the main CRIA measurement. The specialist achieved 3.74 mm.
- Hiding measured force now increased translation error by 0.368 mm [0.292, 0.444]. Predicting the forces themselves remained difficult. Normalized error changed from 0.440 to 0.445 on CRIA and 0.623 to 0.630 on the new tasks. Both change intervals include zero.
- The sliding-order rate went from 74.40% to 74.48%. Speech, instruction retrieval and spoken path choices stayed fixed. The new readout addresses a narrow weakness. The [original checkpoint](results.md) remains the primary eleven-source result.
- The ten-source readout trained without phone motion. Its 400 ms phone error increased from 1.061 to 1.112 with the latent version. The eleven-source readout changed it from 0.931 to 0.927.

After the [primary verification downloads](results.md#verify-the-evidence), run `python tools/artifacts.py fetch multimodal-refinement` followed by `python -m experiments.multimodal.tables refinement`. The audit checks every parent tensor, the training-only windows, paired schedules, calibration, controls and individual predictions.

## What changes

Starting with a frozen Small model, train one [additional readout](../../fiber/multimodal/refinement.py). At each numeric coordinate the readout mixes four forecasts. They are the original forecast, holding the last value, and extrapolation at each of the last two rates. A low-rank linear correction uses measurements, measured rates, prior controls, the available part of the proposed program and the original numeric prediction. A single gate mixes these responses for every source. It sees the requested delay, sensor type and availability masks. The masks can carry information about which apparatus is in use.

- In `local`, set the additional gate's embedding input to zero. This control retains information from the original physical prediction.
- In `latent`, supply the unit JEPA prediction to the gate too. This comparison isolates the value of that additional connection.

The two models have 4,541,568 parameters each, including 105,552 in the new layer. The local control stores the same number of coefficients, although some see only zeros. The inference call uses one checkpoint. No benchmark ID, per-task expert, lookup table of regressors or selection rule is added. Inference still needs the appropriate input calibration.

The path applies to a future state or contact reading with at least one complete recent interval. With missing rates, an explicit nonzero goal cue or a request for another sensor, keep the original prediction. Keep the original embedding for every request. A single camera frame with no numeric history is therefore a useful negative control.

## Fit and check

Use only the training recordings of each parent with numeric state targets. This includes nine sources in `joint_small` and another source, phone motion, in `unified_s0`. The extra TwoRoom intervention pack and the isolated word dataset are excluded. No test examples, held-out participants, evaluation scores or raw source IDs go into the readout.

Sample 32,768 windows per source. Hide the future program on about one quarter of windows with a logged program. Train on the available state and contact coordinates at one, four and eight samples. Scale the smooth L1 training loss by training-only RMS change for each source, output and delay. Use the exact same windows, optimizer settings, initial weights, random streams and number of steps for the two controls. Freeze the original network and verify every original tensor is unchanged when exporting.

```bash
python -m experiments.multimodal.refine models/multimodal/joint_small.pt --name precision10
python -m experiments.multimodal.refine models/multimodal/unified_s0.pt --name precision11
python -m pytest -q tests/test_multimodal_refinement.py
```

The [fit script](../../experiments/multimodal/refine.py) uses seed 39, AdamW with peak rate 0.001, a global norm limit of 1, 12,288 steps and batch size 256. Compare all numeric predictions to the relevant frozen parent and to the [existing controls](protocol.md). At eight samples the main diagnostic is the CRIA translation error with and without the logged setpoints. Check the cost to the other sensors, the sliding-pair ranking and the original categorical decisions. An improvement in a supervised readout alone does not establish that the underlying representation improved.
