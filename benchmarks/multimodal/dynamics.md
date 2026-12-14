# A common rule for a new sensor

The [initial development comparison](outside.md) on unfamiliar instruments exposed a particular problem. A forecast can be accurate when its first three inputs are robot positions and poor when those same positions in an array describe power readings. Changing the unit convention or reordering the channels can affect the result. We want the model to recognize patterns like a repeating cycle, a short impulse or a near-constant signal independently of where the measurement sits.

## Mechanism

1. Read up to 64 samples of a coordinate, respecting gaps, availability and the observation clock. Subtract the mean of its visible history. Scale by its historical standard deviation. Include backward rates in their own local units as well as the normalized observations and time offsets.
2. Use a single [scalar dynamics function](../../fiber/multimodal/dynamics.py) across all sensor positions. Supply the delay and ask for a change in local units. Multiply the answer by the observed scale. A constant history gives zero change. Apply the same function independently to every measured coordinate.
3. Combine this estimate with the [fine-motion prediction](refinement.md) from the multi-sensor model. A [shared coefficient](../../fiber/multimodal/adaptive.py) between zero and one uses the predicted embedding, disagreement between estimates, observed history, horizon and availability of commands. Its inputs contain no dataset ID. All channels share its parameters.

The independent component commutes with channel reordering. It respects positive scale changes and translations up to precision and small denominator floors. These properties apply to this component only. The full forecast can use relationships between coordinates, force, cameras and commands. It can therefore depend on the measurement schema. A convex combination of two predictions can still be wrong.

Only visible state and touch measurements with an adjacent pair ending at the present and a delay of 1 through 8 can use the addition. A supplied nonzero goal disables this readout. Inverse actions, text predictions, camera predictions, embeddings and the neural parameters upstream of the new layer remain unchanged. The same weights handle serial, batched and streaming input. The observation cache can hold 64 measurements for each of the three numeric streams.

## Learning and controls

**First stage.** Generate independent trajectories with oscillations, jumps, noisy or quantized measurements, drift, autoregression and level changes using [this generator](../../experiments/multimodal/processes.py). Train the scalar component on 8,388,608 draws, 8,192 updates with 1,024 samples, seed 8251. Use the [same three target times](../../experiments/multimodal/prior.py) as the joint model. Clip normalized training targets to ±12 and use smooth L1. No home, power or weather record enters training. The generated processes were chosen after inspecting the initial sensor results on development.

**Second stage.** Starting with `precision11_latent` and the frozen 106,369-parameter scalar prior, train only 13,889 new interpolation weights. Use [16,384 training examples](../../experiments/multimodal/adapt_fit.py) for each numeric source plus generated multichannel signals. Randomly extend half of the measured histories up to 64 readings without crossing a recording boundary. Keep original sensor context and hide a quarter of available future command programs on average. Sample sources in shuffled rounds for 6,144 updates of 256 examples each, seed 341. Use a single optimizer, peak rate 0.001, and global norm limit 1. Store one **4,661,826-parameter checkpoint** called `adaptive11_s0`.

The plan was fixed while fitting the scalar prior, before training the interpolating coefficient. Test the final step. Compare the complete model to `unified_s0`, its immediate parent `precision11_latent`, the scalar estimate alone, persistence and fitted controls on the [new instruments](outside.md). Use the same network for the earlier panels and report changes in both directions. These controls can distinguish improvements supplied by the independent signal model from any further benefit of joint prediction. This study follows the initial development results. It is not a blind evaluation of an architecture designed without knowledge of the application.

[Model tests](../../tests/test_multimodal_adaptive.py) · [Units, missing values and gradients](../../tests/test_multimodal_dynamics.py)
