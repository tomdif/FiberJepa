# A shared command map for pictures, speech, writing and movement

If you can say “right”, show where to go, or demonstrate an arc to the right, can one map put those requests in the same place? We tested a deliberately small case. A frozen model encodes observations. A shared function returns **two numbers**. For a pair of images we subtract the value at the start from the value at the goal. An external rotation then edits the resulting request.

**On the reused 16-choice development set**, one version reached 93.87% for familiar spoken directions, 91.16% for spoken compass words, 99.51% for writing and 99.50% for image goals. It also scored above 99% on three kinds of motor examples. The image result depends heavily on a simple property of this simulator. A linear fit to raw measurements alone scored **99.61%** on images. At 32 choices the shared map lagged that control by 2.27 points.

[All 29 variants](scores/geometry/potential.csv) · [87 fits, per-run results and intervals](scores/geometry/potential.json) · [Analysis](../../experiments/multimodal/potential_report.py) · [Reproduction](#reproduction)

## What the two numbers mean

Write `Φ` for the function. The same function is evaluated on each observation. Examples of its training constraints are

- `Φ(commands) ≈ mean(commands)`
- `Φ(after) − Φ(before) ≈ Φ(commands)`
- `Φ(text) ≈ named direction`
- `Φ(voice) ≈ Φ(text)`

The direction labels define an external coordinate system. For example, “right” and “east” are both anchored at (1, 0). The correspondence between those two words is taught. The system has no way to discover their meaning from their spelling alone. Endpoint subtraction makes image differences add along a path. This algebraic identity says nothing about whether the learned value predicts a real movement.

**Three distinct operations matter.** The shared readout constructs a vector with no explicit sensor label. The experiment supplies the rotation. The existing candidate scorer has access to the current scene and physical state. It chooses among shuffled, simulated alternatives. The result measures selection, not a robot's ability to infer an angle from free speech or execute an arbitrary plan.

## Where the visual information comes from

The first attempt used the average of the frozen model's learned slots. That was enough for many words. It often lost the difference between two nearby images. [Spatial summaries](../../fiberjepa/moments.py) retain which patches changed. [Channel centers](../../fiberjepa/locations.py) also measure where positive and negative responses concentrate at three resolutions.

The simplest useful observation came from the uncompressed data. Imagine placing a weight at every pixel proportional to its intensity. Add up the weights times their positions. For a translated patch with constant total weight, the change in this sum equals that weight times the patch displacement. The contributions of a static background cancel. We use the same [integral features](../../fiberjepa/integral.py) on channel arrays, time rows and spectrograms. A robust linear fit maps nine numbers and an intercept into two coordinates. With just these features the system failed on speech.

With a nonlinear correction, the [full model](../../fiberjepa/tangent.py) has the form

```text
Φ(x) = B m(x) + O [ (V P h(x)) ⊙ sigmoid(G h(x)) ]
```

Here `m` holds the nine measurements and a constant, `h` holds 768 learned features and a constant, and `⊙` is elementwise multiplication. A filter `P = λ(C + λI)⁻¹` shrinks the directions of large second moment in `C`. The training rows for `C` are visual changes, absolute visual features and motor features. The default λ is 0.00001. The filter applies to a single branch and is folded into `V` for inference. The gate can still affect motion. The model has **49,280 learned correction parameters and 20 fitted base coefficients** above a frozen 4,436,016-parameter network. Each run uses one set of weights throughout.

The filter retained about 0.17% of the entire visual feature matrix norm and 45.3% of the audio feature norm in seed 0. This can act as implicit routing. Good results do not demonstrate one identical hidden representation across sensors. We are measuring a shared supervised output and how to keep it usable across inputs.

## What happened on the same starts?

Percent correct on fine turns. “Voice” uses 1,771 new-speaker recordings of right, left or down. “Compass” uses 1,299 recordings of east, west, south or north. There were no “up” recordings in this external panel. “Text” uses the four original written directions. The two curves have a common intended direction and opposite transverse order. [The protocol](radial.md#new-evaluation) describes the 128 open spaces, 12 non-cardinal rotations per input, target tolerances and nested 32-choice test.

| Readout | Voice | Compass | Text | Straight | Left curve | Right curve | Picture |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean slots, original speech data | 84.69 | 33.36 | 99.48 | 99.72 | 99.75 | 99.73 | 52.07 |
| Mean slots, expanded training | 91.12 | 87.68 | 99.48 | 99.73 | 99.73 | 99.72 | 43.83 |
| Patch moments | 92.48 | 88.78 | 99.47 | 99.74 | 99.73 | 99.71 | 65.61 |
| Multiscale centers | 92.35 | 89.59 | 99.48 | 99.71 | 99.72 | 99.65 | 79.52 |
| Centers with 4× visual loss | 92.25 | 88.22 | 99.49 | 99.73 | 99.63 | 99.63 | 82.40 |
| Raw integrals only | 0.00 | 0.00 | 0.00 | 99.62 | 99.63 | 99.61 | 99.61 |
| Raw base and unrestricted correction | 94.04 | 90.35 | 99.50 | 99.73 | 99.72 | 99.70 | 98.63 |
| **Raw base and filtered correction** | **93.87** | **91.16** | **99.51** | **99.62** | **99.62** | **99.61** | **99.50** |
| Filtered correction, direct supervision | 93.82 | 90.91 | 99.48 | 99.62 | 99.62 | 99.61 | 99.56 |
| Shuffled filter axes | 93.57 | 90.48 | 99.47 | 99.73 | 99.71 | 99.70 | 99.35 |
| Filtered correction with base removed | 93.51 | 90.54 | 99.50 | 6.17 | 14.31 | 6.29 | 7.64 |

**At 32 choices**, filtering improved on the unrestricted correction by 4.05 points on pictures (paired 95% interval +3.05 to +5.09) and 2.48 points on compass words (+1.81 to +3.16). It reduced straight program success from 95.91% to 94.07%. Direct supervision for the correction scored 91.96% on pictures versus 91.23% with cross-view training. The two variants share the same fitted base. That contrast only tests the correction loss.

Each score averages three independently fitted maps paired with the three [frozen parents](continuation.md). Intervals in the JSON use 20,000 paired bootstrap draws of speakers for voice, or starts for nonverbal and written queries. All rotations and fits of one item stay together. These are descriptive intervals for reused cases. Many variants were tried. The [earlier radial evaluation](radial.md#results) was the predeclared test.

## Data boundary

* The additional fits see 31,202 eight-step windows from the TwoRoom training split and 16,384 synthetic motor programs. Each physical target is based on the actual **commands**. Contact or a wall can prevent the commanded movement. We give these fits no measured positions as training labels. The frozen parent had numeric state supervision.
* Training uses 12,138 Google Speech Commands recordings and, except in the original-word control, 18,825 training recordings from English [MSWC](https://mlcommons.org/datasets/multilingual-spoken-words/). Speakers linked to either external evaluation split were excluded from the added training data. The expanded rows include compass vocabulary. The increase on those words is not zero-shot transfer.
* All 29 variants use the same previously inspected recordings and simulated goals for evaluation. The simple raw fit has identical inputs across the three parents. Three copies do not provide independent evidence for that control.
* A static background and a moving colored patch favor the integral features. Lighting changes, camera motion, contact, multiple moving objects and a new palette are open challenges. Nothing here establishes general robot control or fully interpretable embeddings.

## Reproduction

The following commands use only the public weights, aggregates and anonymous output vectors.

```bash
python tools/artifacts.py fetch multimodal multimodal-controls multimodal-twelve multimodal-continual
python tools/artifacts.py fetch multimodal-compass multimodal-overlap multimodal-turn
python tools/artifacts.py fetch multimodal-parity multimodal-compass-transfer multimodal-harmonic
python tools/artifacts.py fetch multimodal-invariant multimodal-radial multimodal-consequences
python tools/artifacts.py fetch multimodal-potential multimodal-moments multimodal-locations
python tools/artifacts.py fetch multimodal-integral multimodal-transverse
python -m experiments.multimodal.radial_report
python -m experiments.multimodal.consequence_report
python -m experiments.multimodal.potential_report
python -m pytest -q tests/test_command_potential.py tests/test_predictive_consequences.py
```

The audit loads every map, checks hashes and training counts, and recalculates rotations, choices and uncertainty from the archived vectors. It does not reconstruct private training features or repeat inference on raw speech. See the [data preparation guide](data.md), [training partitions](../../experiments/multimodal/mswc_followup.py), [pooled training](../../experiments/multimodal/potential_train.py), [grid training](../../experiments/multimodal/moment_train.py), [center training](../../experiments/multimodal/location_train.py), [robust regression](../../experiments/multimodal/integral_fit.py) and [correction training](../../experiments/multimodal/transverse_train.py) for the original additional fits.
