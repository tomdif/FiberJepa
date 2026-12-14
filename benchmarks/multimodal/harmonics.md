# A continuous command from one shared readout

A [single sign](parity.md) distinguished horizontal from vertical. The [first interpolation](compass-transfer.md#results) multiplied this coordinate by cos(2θ). That erased it after a 45° edit. If its companion coordinate could retain the missing information, a second 45° edit could still yield a quarter turn. This page specifies a new experiment **after** seeing that failure.

## What motivates it

We tried reading the first two coordinates directly on the 92 previous open-space starts. Rotating this direction in image coordinates gave about 63.5% speech success on oblique requests, up from 26.5% for editing the hidden state and using the regular physical head. Mapping the three coordinates of the current scene's four written words to their named axes by an affine fit and comparing forecast angles gave 86.8%. Nearest written center plus angular scoring still gave 98.1%. These are exploratory estimates. They use explicit orientation information and change the scoring rule.

## New test, specified before fitting

Keep each of the [same four networks](compass.md) frozen. The three twelve-source seeds enter the mean and the earlier parent is reported separately. Fit a **single 192-to-4 linear readout with an intercept** per network. It receives the same normalized decoder state for a goal or a motor program. No modality switch, language lookup, benchmark ID or final position enters the readout. It is an additional supervised probe, outside the original checkpoint.

Use only the 128 original **development** pictures. In each, obtain the decoder states for the four written direction words and eight straight eight-step motor programs at 45° spacing. Supply their known directions as calibration targets. These labels refer to the requested direction even if a wall obstructs the movement. No human recording or trajectory outcome enters this calibration. Fit centered ridge regression with penalty 0.01 times the mean diagonal of the design cross-product. Keep all 192 features. Freeze the maps before evaluating the new cases.

For a direction θ use a point on each of two circles,

```text
p = (cos θ, sin θ)
q = (cos 2θ, sin 2θ)
```

A requested turn φ rotates p by φ and q by 2φ. This operation composes exactly in exact arithmetic. Read a direction from the sum of p and the reflection of p about the axis specified by q. For q = (u,v) that reflection has matrix [[u,v],[v,−u]]. Raw prediction lengths affect the strength of the correction. At the desired targets, the reflected vector equals p. A second circle cannot tell forward from backward on its own. It adds an axis preference that could help when a sensor prediction is noisy. Rotation composition is guaranteed by the mathematics. Learning useful coordinates is the test.

### Evaluation

- Use **all 153 recordings** of the four words left after the earlier geometry tests. There are 50 left from the development split and 103 from the test split. The speakers can repeat. These recordings may have appeared in broader recognition tests, including selection of models in earlier work. Never choose by the quality of the recording. Balance reported word rates separately from pooled rates.
- Use one new open-space start per recording with all 16 headings, 8 commands, 40-pixel nominal path length and 8-pixel tolerance. Draw new positions disjoint from earlier work. Replay each path twice and check that every step equals free motion. Evaluate all 16 rotations for a spoken input, the corresponding typed word, and a **straight motor input starting at an odd multiple of 22.5°**, not in the eight motor calibration directions. Use only the original program as input. Randomize candidate order independently.
- Also test each recording at a different new door start, both door positions and both eligible destinations. Determine the two required signed turns from the recorded source and permissible endpoints only for scoring, after predicting all four quarter-turn multiples. The choice includes the unedited direction when eligible. Keep all 612 decisions. Replay the simulator twice.
- The primary outcome is speech success for the 12 between-cardinal turns in the circle test, or 1,836 decisions per fit. Compare both circles against the same first circle alone, using identical forecast scoring. The next comparison uses the unmodified motion readout followed by numerical rotation. A positive paired 95% lower bound against both would support the additional circle on these inputs. Report the individual fits, seed average, angular error and action success. Use 20,000 paired resamples over recording and layout groups. Preserve every rotation, sensor and run for the same recording in each group.
- For the primary score, aim at a displacement in the estimated direction whose length is the median predicted travel across **all** available programs in native units. Choose the forecast closest to this target in Euclidean distance. Also report angular similarity, physical dot product, the original hidden interpolation and original normalized dot scoring where applicable. Angular similarity can choose a badly obstructed path. Compare against the same frozen four-center lookup, a typed affine map using the current picture, the raw two coordinates, and a control using the actual source direction. The latter is an explicit upper reference on direction information. Score the same methods separately on motor sources. A known direction lookup has extra information from the word list and direction labels.
- Compare using the two harmonics of each **candidate** in place of its physical forecast in open space. This is a test of matching goals to actions in the shared projected space without predicting an endpoint for scoring. A motor command's desired direction does not tell us whether a wall blocks it. Keep this diagnostic separate from the primary physical policy.

The task supplies rotation angles directly and uses previously learned words. No training on conversational commands, prediction of real hardware outcomes or broad interpretability claim is involved.

## Results

[Every count and contrast](scores/geometry/harmonic.json) · [Operations](../../fiberjepa/harmonics.py) · [Fit](../../experiments/multimodal/harmonic_fit.py) · [Frozen coefficients and trials](../artifacts/multimodal-harmonic.json) · [Analysis](../../experiments/multimodal/harmonic_report.py)

**The simpler first pair was better on the primary test.** The 153 recordings came from 77 speakers. The four words contributed 27 right, 32 left, 51 down and 43 up. Giving words equal weight yielded 70.53% for the first pair and 64.34% with both. The table uses the planned pooled rates, with three independent fits averaged after scoring.

| Source and outcome | Both pairs | First pair | Rotate physical output | Nearest word | Known source |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spoken, fine turns | 64.56% | **69.68%** | 49.40% | 97.77% | 99.47% |
| Written, fine turns | 91.36% | **98.35%** | 55.28% | 99.47% | 99.47% |
| Motor program, fine turns | 87.76% | **98.28%** | 97.64% | 0.02% | 99.73% |
| Spoken, either door | 97.49% | **97.71%** | 96.13% | 99.35% | 100.00% |
| Written, either door | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |

In the open-space test, “fine turns” means the 12 rotations other than multiples of 90°. The motor source is itself between the calibrated directions. Its rotated **target** can be cardinal. The spoken and written sources are cardinal. Nearest word has only four choices, so assigning an intermediate motor input to a word throws away its angle. Known source uses the original direction explicitly and is scored against the same imperfect candidate forecasts. The motor input already contains its own heading. The learned map's score on this input is a check on transfer through the decoder, not a substitute for commands given by users.

The second pair changed speech success by **−5.12 points** (95% interval −9.80 to −0.38) compared with using the first alone. The respective numbers of successes were 969 vs 1,232, 1,357 vs 1,318 and 1,230 vs 1,288. Only one run improved. Both pairs together beat rotating the final displacement by 15.16 points (+7.10 to +23.38). The first alone gained 20.28 points (+12.44 to +28.21) over that same calculation. The earlier interpolation with the new median-distance score had 25.49% success. Reading relative to all four written anchors computed in the current scene reached 81.61%. The four-word lookup won for spoken directions.

**The errors differ by sensor.** With just the first pair, spoken angles were wrong by 10.50° on average. The corresponding written and motor errors were 2.92° and 3.12°. The angle to the midpoint between the correct choice and its neighbor is only 11.25°. The second pair increased the average spoken error to 11.49°. An exactly composable transformation cannot recover information missing from its inputs.

Using the entire four-dimensional vector directly for cosine matching to the candidate projections gave 73.67%, 91.81% and 83.86% for speech, writing and motor input respectively. The corresponding first-pair-only matches gave 67.19%, 94.54% and 95.72%. This secondary result separates two distinct uses of the second pair. It can help a particular comparison while hurting the tested direction formula. No camera-free navigation inference follows from a circle with unobstructed paths.

The supervised probe adds 772 fitted coefficients to each 4,436,016-parameter model. The first two outputs alone require 386. The cue and motor prediction heads in the source checkpoint remain unchanged. No per-sensor readout is chosen during scoring.

```bash
# First fetch the direction archives in the geometry guide
python tools/artifacts.py fetch multimodal-harmonic
python -m experiments.multimodal.harmonic_report
python -m pytest -q tests/test_harmonic_heading.py
```

A [follow-up with another speech corpus](word-transfer.md#results) checks whether reading and hearing the same direction can reduce this error.

See the [geometry guide](geometry.md#reproduction) for the earlier archives. The code checks the rotation law for arbitrary vectors, physical scaling, shuffled candidates, stalled paths, both signed orientations, and the supervised fit. The bootstrap intervals use recordings with both layouts and all turns together. They condition on these training runs. Some speakers contributed more than one recording.
