# Does robot language transfer through sound?

The [first three development fits](bridge.md) left two open questions. Did ordinary sampling improve description retrieval at the expense of hidden-future prediction? Can a common goal representation work when the same instruction is spoken or written? This second development comparison was specified after observing those three fits. Keep every held-out session reserved for the longer study.

**Two kinds of speech play different roles.** [SpokenCOCO](spoken.md), [Flickr](flickr.md), Speech Commands and [Grabo](grabo.md) contain real speech. This page uses a deterministic synthesizer to read normalized robot descriptions. These audio tracks have no microphone noise from the scene, timing relationship to the recording, or ground-truth user intention. We test transfer across representations of the same sentence. This cannot establish that an arm will obey a person.

## Four additional fits

Start with the same twelve-source intermediate checkpoint and update schedule as the development pilots. Run 3,120 optimizer steps for each condition. Each step revisits earlier sources and predicts a description and future observations from 64 demonstrations. Keep the passive and guided losses. Keep the joint caption updates every other batch. Use exactly the same 4,436,016 parameters in each condition. No speech-specific prediction head, text recognizer or new routing parameter is introduced.

| `--pairing` | How a clip enters a batch | Goal cue |
| --- | --- | --- |
| `random_future` | Uniform recording proposals with distinct descriptions | Text |
| `equal_future` | Uniform distinct descriptions, then one of their recordings uniformly | Text |
| `spoken_future` | Same camera inputs and labels as `random_future` | Half speech, half text |
| `equal_spoken` | Same camera inputs and labels as `equal_future` | Half speech, half text |

Use the same seed, sensor dropout and camera perturbations across each matched pair. In the speech fits, choose one of two synthetic versions independently for each example. Apply the caption audio mask augmentation. Add four directions of prediction, speech to description, speech to primary-camera history, description to speech and robot observations to speech. Their loss is the mean of four matching losses plus 0.25 of the direct speech-to-text matching loss. Add half this loss to the original objective. Speech and text cues use their own direct embeddings, with 32 of each per robot batch. Training with voice therefore adds both examples and computation.

[Paired sampler](../../experiments/multimodal/bridge_mix.py) · [Prediction loss](../../experiments/multimodal/bridge_objective.py) · [Training](../../experiments/multimodal/integrate.py) · [Trace checks](../../experiments/multimodal/integration_lock.py)

## Measurements and decision

- Repeat every Bridge and caption development comparison. Primary measures are rank one for the full instruction gallery, rank one on new sentences within that same gallery, and standardized absolute state error from the prefix. Check assignment within a session and reversed motion. Compare `random_future` with `ground_plain` and `ground_future` to complete the comparison of grouping and future prediction.
- On the same development clips, also compare retrieval of the corresponding spoken instruction. The primary spoken path predicts the audio embedding directly from the robot recording. Score both evaluation voices and use their mean over the same queries. Measure transfer through predicted text separately. Check speech-to-text, speech-to-recording, and whether a correct spoken cue beats both a mismatched cue and no cue for predicting state. Report all valid ties. Check human speech separately.
- Select the simpler sampler unless the uniform-description condition improves unseen retrieval without a clear loss on the full gallery. Include generated speech in the larger study only if paired spoken retrieval improves, with no clear loss on written retrieval, prefix forecasting or previous human-speech matching. Report all four fits. These are exploratory decisions on development data. They do not imply unbiased test results for the individual pilots.

## Scoring a sentence

A robot recording contributes its two views where available and its recorded motion, using the same input layout as [written retrieval](bridge.md#scoring). The primary score compares the predicted sound embedding to the independent embedding of each reading. An intermediate comparison predicts text from the recording and from each sound, then compares those embeddings. It has no access to the string at inference. For the reverse direction we compare a primary-camera embedding to one predicted from the spoken sentence. We also compare predicted text to written alternatives. Two voices give two retrieval problems per query. Average the two credits before taking the mean over recordings. Break ties with uniform fractional credit. Keep phonetic collisions in the gallery.

For Bridge, strip the final eight steps from every sensor before the state query. Compare the same prefix with no cue, written text, a spoken cue, and the predicted text embedding from speech. Each cue also has a wrong-instruction control using the same alternative sentence from the [first experiment](bridge.md). The final state is used only for scoring. We cross-check the passive and written outcomes against the original recording ledgers.

For [DROID](droid-words.md), count a hit on any linked description. Keep unannotated clips as distractors when retrieving a scene. For the new-sentence subset we remove any query with **even one** valid candidate present in Bridge training. Keep all gallery items, including familiar distractors. This is a stricter check than excluding only individual text matches. Voice-to-text and voice-to-recording rows use the overlap of the query sentence itself.

Use 20,000 matched resamples by session on Bridge and by scene on DROID for recording queries. Resample sentence IDs for the reverse directions. Rank differences are in percentage points and motion differences in standardized units. These intervals are descriptive. Related sentences and overlapping galleries can induce correlations.

[Scorer](../../experiments/multimodal/narration_eval.py) · [Audit and paired intervals](../../experiments/multimodal/narration_report.py) · [Cutoff and tie checks](../../tests/test_multimodal_narration.py)

## Audio protocol

Use [eSpeak NG](https://github.com/espeak-ng/espeak-ng) 1.51. Render the training gallery using `en-gb+f2` and `en-us+m3` at 160 words per minute. Use `en-us` and `en-gb+f3` at 175 for evaluation. Each recording is a separate process reading a single sentence on standard input. Resample from 22,050 Hz to 16 kHz. Use the same spectral transform for speech as in the caption experiment. The train set contains 20,048 different normalized descriptions, each read twice. The development and test galleries can repeat earlier descriptions. Report matches to training text separately. Two differently spelled descriptions can sound identical.

[Training hashes](narration_train.json) · [Evaluation hashes](narration.json) · [Training converter](../../experiments/multimodal/narration_train.py) · [Evaluation converter](../../experiments/multimodal/narration_data.py)

Use the data preparation in [Bridge](bridge.md), [DROID](droid-words.md) and [captions](spoken.md). The reference host used the Ubuntu 24.04 amd64 `espeak-ng`, `libespeak-ng1` and `espeak-ng-data` packages at version `1.51+dfsg-12build1` and their dependencies. Both scripts check a neutral probe utterance for each voice. The cache is local. The archives contain no recording or synthetic audio.

```bash
python -m pip install -e '.[multimodal,unified]'
python -m experiments.multimodal.narration_data
python -m experiments.multimodal.narration_train --workers 6
python tools/artifacts.py fetch multimodal-concepts
for mode in random_future equal_future spoken_future equal_spoken
do
  python -m experiments.multimodal.integrate models/multimodal/partial4096.pt \
    --sha256 783aa4a56b2a7b927675989c582bb090f38aef741f11708408e32638e9fb031f \
    --steps 3120 --lr 0.0002 --name "ground_$mode" --pairing "$mode"
done
```
