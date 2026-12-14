# Can the shared embedding improve fine motion?

Small movements in the early [development study](interventions.md) exposed a weakness. On some real robot streams a separate linear fit tracked the next few sensor readings better than the full predictor. A simple physical extrapolation can preserve small differences that a compressed representation loses.

This is a **secondary experiment**. It was added after looking at development results, while fitting the first ten-source readout and before evaluating the eleven-source models. The [primary checkpoint](protocol.md) stays unchanged. Report both versions of this extension, including regressions.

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
