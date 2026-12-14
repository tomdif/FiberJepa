# A common rule for a new sensor

The [initial development comparison](outside.md) on unfamiliar instruments exposed a particular problem. A forecast can be accurate when its first three inputs are robot positions and poor when those same positions in an array describe power readings. Changing the unit convention or reordering the channels can affect the result. We want the model to recognize patterns like a repeating cycle, a short impulse or a near-constant signal independently of where the measurement sits.

## What changed on the earlier tests?

We [checked every original parameter](../../experiments/multimodal/adaptive_lock.py) and [recorded the final hashes](frozen/adaptive.json) before evaluating this checkpoint. The scalar prior and interpolation fits both completed with finite losses, gradient norms and tracked update ratios. Neither training stage reached the norm cap on any step. The earlier supervised readout and the joint encoder were frozen during these fits.

| Test, lower is better | Fine-motion parent | Adaptive | Difference, 95% paired interval |
| --- | ---: | ---: | ---: |
| WISDM phone, 50 ms | 0.751 | 0.711 | −0.040 [−0.097, +0.004] |
| WISDM phone, 200 ms | 1.058 | 1.035 | −0.023 [−0.060, +0.022] |
| WISDM phone, 400 ms | 0.927 | 0.954 | +0.027 [−0.017, +0.057] |
| WISDM watch, 50 ms | 0.932 | 0.840 | −0.092 [−0.131, −0.054] |
| WISDM watch, 200 ms | 1.300 | 1.253 | −0.048 [−0.099, +0.013] |
| WISDM watch, 400 ms | 1.324 | 1.322 | −0.002 [−0.050, +0.040] |
| DROID, mm | 63.29 | 63.30 | +0.014 [−0.040, +0.087] |
| SoundAct, mm per recording | 29.49 | 29.46 | −0.032 [−0.079, +0.005] |
| CRIA, mm | 4.16 | 4.16 | under 0.001 mm |

The watch forecast improved at 50 ms on all nine held-out participants. The 400 ms phone result moved in the opposite direction on average, with a wide interval. The translation changes on the robot data were small. Spoken decisions remained 1,006/1,024 and the identical encoders produced the same retrieval scores. The interpolation has the largest mean weight on the independent estimate during synthetic training (0.643), followed by WISDM (0.174). This is a training summary. It does not measure usage on unseen data.

[Download both checkpoints and the complete trace](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-adaptive.zip) · [File hashes](../artifacts/multimodal-adaptive.json) · [Complete scores](scores/adaptive.csv) · [Paired changes](scores/paired/adaptive11_s0_vs_precision11_latent.json) · [External sensors](outside.md)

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

## Rebuild the scores

```bash
python tools/artifacts.py fetch multimodal multimodal-development multimodal-interventions
python tools/artifacts.py fetch multimodal-controls multimodal-size multimodal-shared
python tools/artifacts.py fetch multimodal-refinement multimodal-adaptive
python -m experiments.multimodal.adaptive_lock
python -m experiments.multimodal.tables adaptive
```

To train independently, [pack the training recordings](data.md) and use `python -m experiments.multimodal.prior` in an empty output tree. Then run `python -m experiments.multimodal.adapt_fit` with the path to the parent, `--sha256` for its file, `--prior` for the generated-signal checkpoint, `--statistics` for that checkpoint's SHA-256 and a fresh `--name`. The [registration](frozen/adaptive.json) records optimizer settings, batch shapes, training sources, software hashes and the hashes of the original parents. New fits can differ.
