# Can the same model interpret a multi-part spoken command?

A single word makes a useful [controlled intervention](voice.md). Real commands can combine speed, direction, distance and an action. Here we ask whether recorded speech lets the same network identify those meanings in **a new collection, including another language**. We evaluate intended command identity, without running a vehicle or scoring physical outcomes.

This plan was fixed after checking the KU Leuven [Grabo](https://www.esat.kuleuven.be/psi/speech/downloads) archive and its label definitions, before scoring the network. We compare the eleven-source `unified_s0` and all six [caption continuations](continuation.md). The main comparison is `shared12_s0` versus its parent. Report the two additional seeds, the training controls and later extensions separately.

## Data and separation

Use only the first 24 command groups, whose annotations agree on the navigation effects. There are twelve relative moves, six absolute moves and six turns. We omit the remaining commands. Among other issues, the English transcripts and semantic frames disagree on several absolute turns in the archive. We do not infer a command from file order or use transcripts as features.

Each speaker has between 14 and 16 recordings per included command. Take the first 12 in numeric filename order for every pair. The input to the neural encoder is a single spoken instruction. Average the two channels, resample 44.1 kHz audio to 16 kHz and use the same [four-part encoder input](../../fiber/multimodal/utterance.py) as the caption study. The [manifest](grabo.json) pins the archive, feature preparation and hashes.

| Group | Speakers | Recordings | Use |
| --- | ---: | ---: | --- |
| Dutch support | 5 | 1,440 | Labeled examples for the across-speaker check |
| Dutch development | 2 | 576 | Check procedures |
| Dutch test | 3 | 864 | Main comparison |
| English | 1 | 288 | Descriptive case only |

We follow the language assignment in the archive documentation. These are repeated utterances. Three independent test speakers cannot support precise population estimates. Report exact accuracy and each speaker's score, with equal weighting. Each prediction is matched against all 24 commands unless stated otherwise. Chance is 4.17%. Split top credit uniformly in case of ties. Keep recordings, transcripts, spectrograms and speaker representations private. The only released model outputs are aggregated confusion counts.

## What can adapt?

1. **Direct.** No demonstrations. Compare the audio embedding and its prediction of a text embedding to candidate strings generated from the action labels. Use fixed English and Dutch templates separately. This asks for unassisted transfer. No Dutch supervision was deliberately included in pretraining.
2. **Across speakers.** Apply the same [paired-context ridge readout](../../fiber/multimodal/context.py) used on [unfamiliar instruments](outside.md) to support audio and its labels. A complete command is represented both by its identity and by its attributes. Predict from the speech embedding, its predicted text embedding, a pooled 32 × 32 log-mel grid, or the grid plus predicted embedding. Use an unpenalized intercept and the same penalty 0.02 on each input block after normalization. The main metric is 24-way exact identity using the predicted text features. Compare this with the pooled spectrogram using the same support. This is supervised calibration. No neural weights change.
3. **New combinations.** Withhold groups 1, 6, 9, 10, 14, 18, 21 and 23 from all support. Every individual attribute occurs elsewhere. Fit just the 16 binary attributes using the remaining 960 examples. On the eight withheld groups, choose the nearest legal attribute vector by squared distance. Score against the entire gallery and separately against just the eight omitted choices. The latter gives the decoder extra information.
4. **Same speaker.** Give the fitted readout one or four examples of each command from that speaker. Evaluate on the remaining eleven or eight repetitions. This is personalization. Recording order alone does not show a new occasion or a new environment.

## Reproduce

Read the [use conditions](https://www.esat.kuleuven.be/psi/speech/downloads) before downloading. Never play back the samples, reconstruct the voices or publish the feature cache. Use the versions in the manifest for bitwise checking. The download is about 2.1 GB.

```bash
python -m pip install -e '.[multimodal,unified]'
python tools/artifacts.py fetch multimodal
python -m experiments.multimodal.grabo_data --download
python -m experiments.multimodal.grabo models/multimodal/unified_s0.pt --split dev
python -m pytest -q tests/test_multimodal_grabo.py
```

[Streaming data reader](../../experiments/multimodal/grabo_data.py) · [Evaluation and fixed prompts](../../experiments/multimodal/grabo.py) · [Data credits](../../THIRD_PARTY.md)
