# Can the movement survive a new camera?

The [two-cue experiment](composition.md) exposed a major weakness. Exchanging two color channels practically eliminated success. Inverting the image did the same. Here we keep the encoder, command map, action rule and budget. The new part is how a pair of pictures reaches the model.

[Study lock](frozen/contrast.json) · [Camera changes](../../experiments/multimodal/contrast_world.py) · [Prediction](../../experiments/multimodal/contrast_eval.py)

## Prior exploration

We used the first composition scenes to try two simple ideas. Taking the difference of the two centers of moving image energy could still give large errors near walls. Projecting the whole change onto an estimated direction of contrast worked better. With a scale calculated using the pilot answers, its mean visual error was 0.17 units in color and 0.19 in grayscale. Neither number is an evaluation. The pilot influenced the design. Its fitted scale is discarded.

## How it works

1. [Register the frames](../../fiberjepa/registration.py) by matching the mostly static background. Search integer offsets up to three pixels in each direction. A nonzero shift has to reduce a capped mean absolute difference by more than a quarter. Fill unobserved pixels from the first frame.
2. [Estimate a common contrast](../../fiberjepa/contrast.py) from the median background and high-contrast pixels around the largest changes. Project **both full frames** onto that line. Reversing two already registered inputs reverses the change. If only one material moves, a color transformation can preserve its one-dimensional appearance even when RGB values change substantially.
3. Draw those scalar fields in the median palette of the **training pairs**. Pass the resulting images through the frozen command map. Calibration uses no movement labels. It also discards useful color information when several materials differ.
4. Take the same speech prediction as before. Use the nearest of the four known directions. We know this vocabulary is discrete. The continuous control skips this step.

We estimate the reference from the original 31,202 training windows. For the separate baseline we also fit a two-by-two robust linear regression from first moments of contrast changes to the observed mean commands, including obstructed motions. This baseline uses training targets and **no learned vision representation**. Neither fit receives a new task's camera parameters or expected displacements. [Training code](../../experiments/multimodal/contrast_fit.py)

## Registered evaluation

Use 3,486 new simulated starts, new continuous demonstrations and a new permutation of the same 3,486 recordings. The earlier speech predictions are reused by recording, with no new inference on the recordings. These are new visual trials. They give no new evidence about generalization to other speech. For each example, present the following variants to the same procedure, without giving it a condition label.

- Original images.
- **Primary** change of color coordinates. Apply a fresh random orthogonal three-channel mixing matrix per example, shrink the range to 48% and add a color offset. Both frames have the same transform.
- Grayscale.
- The random color transform plus a camera translation of one to three pixels in at least one direction on the second 64 × 64 frame. The algorithm knows the search range. It receives no displacement label.
- The random color transform plus independent Gaussian noise of standard deviation two intensity levels.

The target and strict four-unit scoring radius are unchanged. Average the success rates over all three parents. Compare mapped images against the unchanged images with the **same quantized speech** on the primary condition. For evidence of robustness require a positive lower 95% limit, over 90% success after mapping and no more than one percentage point loss on the original images. Compare separately against the two-by-two visual regression, unregistered, continuous, original continuous and swapped-cue alternatives. No claim for learned vision over the separate fit unless that interval also clears zero. The camera-shift and noise conditions test limits. Retain every failure.

Use 20,000 paired draws of speaker groups with seed 34103615, preserving episodes and all fits within groups. Report two-sided percentile intervals. Additional conditions are descriptive. Run mapped, unchanged, separate and continuous programs through the simulator in all five conditions. Other variants use the previously verified open-space position updates. All models use the same eight commands of duration, with no alternative paths or feedback.

## Results

The primary change raised success from 8.19% to **95.90%** on fresh random palettes, a paired increase of 87.71 points (95% speaker interval +86.70 to +88.71). It preserved the original-color result. This meets the registered robustness criterion. The separate visual fit tied the full map at the main tolerance. The learned visual correction did not demonstrate a benefit here.

| Appearance | Original method with nearest word | Mapped | Skip registration | Separate visual fit | Mapped with continuous speech |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 95.89% | 95.90% | 95.90% | 95.90% | 90.95% |
| New color per example | 8.19% | 95.90% | 95.90% | 95.90% | 90.94% |
| Grayscale | 0.02% | 95.90% | 95.90% | 95.90% | 90.89% |
| New color with frame shift | 1.30% | 95.90% | 0.54% | 95.90% | 90.94% |
| New color with noise | 6.32% | 86.91% | 86.91% | 65.91% | 81.23% |

The procedure recovered all 3,486 integer camera shifts. It left the images in place in every other condition. The background is static with distinct edges. This result says little about parallax, rolling shutter or many moving objects.

In the primary condition, providing the correct word achieved 100%. Swapping voice or demonstration reduced the mapped rate to 28.26% or 6.20%. The hardest word was “north” at 89.91% over 370 clips. At a stricter radius of two units, the separate fit achieved **95.90%** against **91.97%** for the mapped model. With noise, removing the learned visual correction while retaining the palette and the same voice rule reached **87.69%**. Robust input processing explains much of the improvement.

### Audit

[Complete scores](scores/geometry/contrast.csv) · [Intervals and word breakdown](scores/geometry/contrast.json) · [Simulator runner](../../experiments/multimodal/contrast_replay.py) · [Raw results](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-contrast.zip)

We executed 209,160 programs for the four specified variants. Every position from the 1,673,280 steps exactly matched the open-space updates. The CSV flags additional variants evaluated by calculation. Install the [composition prerequisites](composition.md#audit) first, then run the checks below.

```bash
python tools/artifacts.py fetch multimodal-contrast
python -m experiments.multimodal.compose_report --contrast
```
