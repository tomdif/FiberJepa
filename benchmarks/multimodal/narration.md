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

## Development results

**Hearing a description during training made the matching problem much easier. It did little for the harder problem of acting on an instruction.** On 1,314 Bridge recordings the change from `random_future` to `spoken_future` added 21.58 percentage points to spoken retrieval, with a 95% paired interval of +13.52 to +30.72 across 72 sessions. Written retrieval changed by 0.00 points [−2.59, +2.46]. The 786 alternatives stayed fixed, including when we restricted the queries to the 711 recordings with new sentences. All four models used the same intermediate parent.

| Training condition | Spoken | Spoken, new | Written | Written, new | Error with no cue | With spoken cue | With wrong speech |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `random_future` | 0.685% | 0.07% | 22.68% | 5.06% | 0.3848 | 0.3986 | 0.3996 |
| `equal_future` | 1.64% | 0.28% | 3.27% | 3.23% | 0.4184 | 0.4269 | 0.4283 |
| **`spoken_future`** | **22.26%** | **5.77%** | **22.68%** | **6.19%** | **0.3872** | **0.3885** | **0.3952** |
| `equal_spoken` | 4.34% | 3.02% | 4.26% | 3.80% | 0.4188 | 0.4202 | 0.4219 |

Error is mean absolute error on the final measured state in standardized units. Smaller is better. With the selected fit, hearing the right description improved on the wrong one by 0.00672 [0.00187, 0.01187]. The difference from no cue was +0.00126 [−0.00447, +0.00674]. On new sentences the correct spoken cue **increased** error by 0.00638 [0.00204, 0.01146] compared with no cue. A wrong instruction can disturb a prediction even if a correct one adds little information.

Predicting the missing future mattered. With the ordinary sampler, adding future prediction to `ground_plain` changed the no-cue error from 0.6630 to 0.3848. It reduced full written retrieval by 5.25 points [−10.71, −0.64]. The new-sentence change was −0.84 [−2.05, +0.31]. Giving all descriptions equal sampling probability lost many familiar matches without a corresponding gain on new sentences.

### Where the improvement stops

- With `spoken_future` a spoken Bridge sentence retrieved its written form 81.49% of the time. A recording retrieved a spoken alternative 22.26% directly and 21.16% through the predicted text representation. For new sentences the direct advantage over training without generated speech was 5.70 points [1.20, 13.72].
- On **DROID**, 60.95% of spoken sentences retrieved their text. Only **0.55%** of 275 annotated recordings retrieved an associated spoken sentence from 726 alternatives, against a uniform 0.38%. The gain over `random_future` was 0.18 points [−0.56, +0.95]. Excluding every recording with a Bridge training sentence left 266 queries at 0.56%. Cross-voice matching is much stronger than transfer across robot and camera setups.
- On **human speech**, spoken-caption to written-caption retrieval changed from 63.24% to 63.03%, a difference of −0.21 points [−1.29, +0.88]. On the Dutch [Grabo](grabo.md) development speakers, cross-speaker command matching with the same labeled support was 40.45% without and 42.53% with the synthetic examples. Neither collection tests spoken robot control.

**Decision for the longer study.** Use `spoken_future` with ordinary recording draws. The spoken gain met the development rule. Full written matching was unchanged, and the paired intervals included zero for the changes in no-cue error and human caption matching. This is a selection on development results. Intervals covering zero do not establish equivalence. Keep the written and spoken comparisons separate and require a no-cue control for any claim of better motion forecasting.

[Full Bridge table](scores/narration/bridge_dev.csv) · [Paired effects](scores/narration/bridge_dev.json) · [Full DROID table](scores/narration/droid_dev.csv) · [DROID intervals](scores/narration/droid_dev.json) · [Camera and prefix controls](scores/grounding_followup/dev.csv) · [Human speech](scores/grounding_followup/spoken_dev.csv) · [Dutch commands](scores/grounding_followup/navigation/commands.csv) · [All four fits](frozen/grounding_followup.json)

[Download the fitted weights and outcomes](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-narration.zip) · [Hashes](../artifacts/multimodal-narration.json)

To reproduce the tables without the original recordings, fetch the earlier fits and the additional numeric outcomes. This checks the inputs and training traces, recomputes every rank summary and compares paired intervals.

```bash
python tools/artifacts.py fetch multimodal-concepts multimodal-grounding multimodal-narration
python -m experiments.multimodal.narration_report
```

[Follow-up diagnostic](cue-probe.md) · Can a small goal correction help on top of a strong forecast from the observed motion alone?
