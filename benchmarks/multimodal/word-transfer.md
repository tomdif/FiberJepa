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
