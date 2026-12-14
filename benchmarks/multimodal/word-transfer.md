# Can a single heading readout tolerate the change from writing to speech?

The [continuous readout](harmonics.md#results) worked better with motor programs and words than with recordings. A person may say “right” with a different pitch, pace or accent. A physical goal should not change with the speaker. Can we discard the directions of hidden variation that change between hearing and reading the same word? This is a follow-up to a known speech failure. It uses a new corpus for evaluation.

## Speech source and intended interpretation

Use the [MLCommons Multilingual Spoken Words Corpus](https://mlcommons.org/datasets/multilingual-spoken-words/) English test partition from [the pinned Hugging Face release](https://huggingface.co/datasets/MLCommons/ml_spoken_words/tree/0bc9df68e92fd6bb54176bf7eb29e2b9e97cb218). The corpus uses forced alignment to cut words out of recorded sentences. These can contain other sounds and incomplete words. The speaker's original intent need not have anything to do with robot motion. We ask the model to interpret a **keyword** as a planar request.

| Panel | Valid clips | Anonymous speaker groups |
| --- | ---: | ---: |
| Right (756), left (561), down (871) | 2,188 | 2,028 |
| East (278), west (276), south (374), north (370) | 1,298 | 1,153 |

The English test partition has no “up”. It remains an available output. Keep every matching row marked valid and exclude a single invalid “south” row. No clips are added by hand. All 3,486 selected feature arrays differ. The two panels can share speaker groups. Treat compass words as a separate vocabulary transfer check, using east for right and south for down. The geographic interpretation is our scoring convention. Do not pass the compass words or this mapping to any of the policies. No speaker identities are sought. [Input hashes](mswc_sources.json) · [Preprocessing checks](mswc.json) · [Credits](../../THIRD_PARTY.md)

## Plan recorded before external inference

Keep the first harmonic, with two linear outputs and a common intercept for every sensor. Use the same 192 hidden coordinates. Keep the same three twelve-source checkpoints and the earlier parent. Each calibration starts from the original 128 development pictures, four written and eight motor queries per scene. Every model is frozen. Use one prediction map per method per checkpoint, independent of which source will be supplied at test.

- **Original.** Rebuild the first two outputs of the [earlier readout](frozen/harmonic.json) and check agreement.
- **Invariance on the four directional words.** Sample 1,024 different training recordings for each of right, left, down and up from [Speech Commands](data.md). Assign each to an existing development scene with identical exposure per scene and word. Run the same decoder on the sound and on the corresponding written word with all other inputs unchanged. Add the average squared change of the projected pair as a penalty, with coefficient one relative to the mean calibration squared error. This is a form of supervised consistency. Keep the same intercept convention and ridge penalty as the base fit. No additional parameter is needed at inference.
- **Controls.** Randomly permute the written labels by a fixed nonidentity cyclic shift in the paired penalty. Repeat the paired penalty with 4,096 examples drawn from other English training words, excluding all four directions. Also fit direct regression on the 4,096 directional recordings, weighting its squared loss equally with the original calibration. Use no external evaluation labels in fitting. No model is selected by external scores.
- **Single-model reference rules.** Include the ordinary goal displacement, nearest of the four fixed written centers in the inferred three-dimensional space, and nearest of the four input text keys to the predicted text key. Rotate the resulting source direction by the specified angle. For the closed vocabulary, use the known word-to-direction table. Run the known source direction as an explicit reference. A high score on a readout compared with its own baseline is insufficient to beat these discrete rules.

Reuse the 153 unobstructed simulator layouts and 16 shuffled straight paths in the previous study. Assign each recording to a layout independently of scores by a fixed pseudorandom permutation of a balanced list. Keep the 12 turns between the multiples of 90° as primary. Score the same median length and Euclidean candidate rule as before. A forecast is successful only if its selected endpoint is within eight pixels. Preserve all 16 alternatives for each turn. This tests a change of recordings, not novelty of the simulator.

The **primary comparison** is paired invariance on the four directions minus the original first harmonic for spoken fine turns in the first panel. Pair the three-seed mean by speaker, resampling whole speakers 20,000 times with each recording and its turns kept together. Weight outcomes by recordings. Also report word-balanced accuracy, absolute direction error, accuracy among the four cardinal labels and the same fine-turn performance on the second panel. Check the original 153 examples, writing and off-axis motors separately as exploratory retention tests. Look for a positive lower 95% bound on the primary improvement, loss under two percentage points in the mean motor and written retention rates, and performance relative to the simple lookup. All conclusions are specific to the supplied angle and candidate set.

## Rebuild the inputs

```bash
python -m experiments.multimodal.mswc_source --download
python -m experiments.multimodal.mswc_data
```

Allow about 4 GB for the 12 compressed Opus test shards, split metadata and selected features. The scripts verify all source SHA-256 digests, stream audio members without writing files from inside the archives, decode to mono at 16 kHz, center to one second and use the original [speech features](../../fiber/multimodal/features.py). Use the package versions in [the conversion record](mswc.json) to reproduce the feature digest. No source audio, spectrograms or speaker identifiers are included in the public release.

## Results

**Speech improved, but both retention targets failed.** With a penalty on the difference between the spoken and written versions of the same command, the average gain was **10.05 percentage points** on the 2,188 familiar words (paired 95% interval **+9.06 to +11.05**). The goals and simulated rooms did not change. Only the map reading direction from the frozen decoder changed. Direct regression on the labels was 1.64 points better than the paired fit (+1.20 to +2.08). A four-word lookup was stronger still.

| Source of heading | Familiar fine turns | Equal weight per word | Mean error | Compass fine turns |
| --- | ---: | ---: | ---: | ---: |
| First harmonic | 51.61% | 50.86% | 21.57° | 10.28% |
| Paired speech and writing | 61.66% | 60.47% | 19.89° | 14.58% |
| Deliberately wrong pairing | 9.98% | 9.83% | 65.50° | 7.51% |
| Paired on other words | 58.09% | 57.35% | 19.81° | 15.29% |
| Direct supervision | 63.30% | 62.11% | 19.43° | 15.50% |
| Physical displacement | 39.67% | 38.90% | 27.78° | 15.55% |
| Nearest center in three dimensions | 90.09% | 89.16% | 11.38° | 43.84% |
| Nearest input text key | **90.71%** | **90.16%** | 11.06° | **44.56%** |
| Supply the actual direction | 99.45% | 99.44% | 0° | 99.52% |

Mean error and word balancing in the table refer to the first panel. Each fit makes 26,256 fine-turn decisions on that panel, with only 2,188 distinct clips. Pairing **other** words alone gained 6.48 points (+5.43 to +7.53). Correct directional pairs added another 3.57 points over that control (+2.63 to +4.52). This suggests that a useful part of the correction reduces variation common to many words. Swapping the partners broke it. The spelling of each held-out clip is used only for scoring.

| Earlier 153 examples | Original | Paired | Direct |
| --- | ---: | ---: | ---: |
| Spoken | 69.68% | 81.05% | 86.38% |
| Written | 98.35% | 93.65% | 97.84% |
| Motor between anchors | 98.28% | 95.62% | 95.26% |

The same 386-coefficient linear map has to work everywhere. Pairing cost 4.70 points on writing and 2.65 on motors. Even direct supervision cost over two points on motors. **The discrete controls have a different limitation**. They always return one of four headings. The [motor test](harmonics.md#results) needs continuous outputs.

### Where the word fails

Nearest text key identified the closest cardinal class in 91.22% of the familiar cases and 44.79% of the compass cases. The latter hides an extreme asymmetry. In seed 0, 262 of 278 instances of “east” and 260 of 276 instances of “west” were both assigned to “left”. A good “west” rate alone would be misleading. A learner trained to hear four direction words has no demonstrated general rule for attaching new terms to a compass.

[Full scores by run, word and turn](scores/geometry/invariant.json) · [Frozen protocol](frozen/invariant.json) · [Calibration](../../experiments/multimodal/invariant_fit.py) · [Inference](../../experiments/multimodal/invariant_eval.py) · [Analysis](../../experiments/multimodal/invariant_report.py) · [File checksums](../artifacts/multimodal-invariant.json)

### Reproduce without audio

Fetch the direction archives in the [geometry guide](geometry.md#reproduction), then run

```bash
python tools/artifacts.py fetch multimodal-harmonic multimodal-invariant
python -m experiments.multimodal.invariant_report
python -m pytest -q tests/test_sensor_invariance.py
```

The archive supplies anonymous group indices, training moments and per-recording predictions. The analysis refits the readout from the moments, checks the model and source digests, repeats the 16-way choices and resamples speakers. With the original datasets prepared, `invariant_fit --fit` and `invariant_eval` in `experiments.multimodal` run the two neural passes. As elsewhere, a new fit may produce a different hash and cannot be substituted into the locked record.

The [next test](radial.md#results) reserved 1,771 additional recordings from speakers absent here. Follow the [shared map study](potential.md) for subsequent training on the separate training split.
