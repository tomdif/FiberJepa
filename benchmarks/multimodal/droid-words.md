# Can language learned elsewhere identify a real robot task?

**Primary question.** Given two camera streams and measured arm motion from a DROID clip, can the same checkpoint retrieve an appropriate instruction? Compare `shared12_s0` to `unified_s0` on the fraction of clips for which the top-ranked sentence is linked to that demonstration. The first model adds [spoken descriptions of ordinary photographs](continuation.md) and further training on earlier skills. Test the same fixed predictor on every clip, with no fitted classifier or prompt search.

This follow-up uses new text targets on recordings from the earlier forecast study. Training for the two stages uses DROID observations on separate episodes and also paired instructions from LIBERO. It never uses the DROID instructions. The experiment was set up after observing the earlier forecast results and early caption development scores. The label counts were known and the baseline development encoding had begun. No DROID instruction results had been inspected. This is an internal retrieval test. A clip can be informative about an object, room, or operator even when the exact task is unclear.

[Source study](https://droid-dataset.github.io/) · [Additional annotations](https://huggingface.co/KarlP/droid/tree/bcb840c3b496533e0adf548a54b51f2f00057837) · [Inputs and digests](droid_words.json) · [Join code](../../experiments/multimodal/droid_words.py) · [Scoring](../../experiments/multimodal/droid_intent.py) · [Intervals](../../experiments/multimodal/droid_report.py)

## Build a gallery without choosing convenient examples

Start with the [existing clip index](data/droid/index.json). Use exact episode identifiers to join the later annotations released by the [DROID team](https://github.com/droid-dataset/droid_policy_learning). Keep lower-case ASCII words and numbers separated by spaces. Treat every distinct normalized instruction as a single candidate. Keep all distinct clip and sentence pairs as correct links. Overlapping descriptions can describe the same action in different ways. The answer set only includes documented links. Different clips may satisfy the same instruction.

| Split | Clips | Annotated | Distinct instructions | Valid links | Annotated scenes | Annotated clips from new scenes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 340 | 275 | 726 | 757 | 219 | 43 |
| Test | 356 | 284 | 752 | 789 | 231 | 52 |

The test includes 227 videos with three different instructions, 51 with two and six with one. There are 25 sentences linked to several test videos. Of the 72 videos without annotations, the dataset marks 56 as unsuccessful and 16 as successful. They cannot supply labeled video queries. Keep them in the reverse, sentence-to-video gallery. Repeat that comparison with only annotated candidates because treating all missing labels as negatives is conservative.

Define a scene by the lab and scene ID. Keep the scene identifiers local and release anonymous group numbers. Images may recur across different IDs. None of the 752 instructions matches an earlier LIBERO training label, speech label or SpokenCOCO training transcript after normalization. This checks exact strings only. Of those instructions, 158 also occur in the separate DROID training-episode annotations that were withheld from all training.

## Frozen predictions

Observe the same 48 sample positions per clip used for prediction. For each of the two external views, include frames 0, 7, 13, 20, 27, 34, 40 and 47. Preserve the timestamps and all 48 arm readings. The final reading is time zero. The network receives no scene ID, success indicator, episode number, instruction index or word labels with these observations. Each instruction is independently encoded using the same byte interface used for captions. No live policy acts in this test.

1. Predict the text embedding at the present. Search all distinct instructions. Compare with direct similarity to the observed clip embedding, both cameras without arm state, the first camera, its last frame alone, the arm alone and the final observations together.
2. Reverse the values within each sensor while keeping the timestamps. Separately repeat the final observation throughout the window. Differences can reflect changes in the distribution of inputs. Near-identical results would weaken an interpretation based on understanding temporal order.
3. Start from text and ask for an RGB embedding. Score the first camera sequence of each clip. Compare with the direct embedding and the smaller annotated-only gallery.
4. Check every pair of annotated clips in the same scene with no common sentence. For each clip, compare every correct sentence with every sentence of the other clip. Average both directions within a pair, counting a tie as half. Uniform choice is 50%. Two clips can differ in view, objects and other features. This check does not isolate motion.

Use recall at 1, 5 and 10 with uniform tie credit for the full galleries. Report all three seeds at both stages as well as the three caption training controls. Assess sensitivity of the primary comparison to scene sampling using 20,000 paired resamples of scenes with all their queries. Use the same grouping for the within-scene pairs. In the reverse direction resample distinct sentences. The gallery stays fixed. The small new-scene subset, repeated descriptions and unrecorded valid answers limit the conclusions.

## Reproduce

Prepare [DROID and the other training inputs](data.md) and [SpokenCOCO](spoken.md). Only the training text array is needed from SpokenCOCO for the exact overlap check. Use the registered models, training normalization and original camera archive. The release excludes the DROID instructions, raw observation arrays, file paths and operator identifiers.

```bash
python -m experiments.multimodal.droid_words --download
for split in dev test
do
  python -m experiments.multimodal.droid_intent \
    models/multimodal/unified_s{0,42,3072}.pt \
    models/multimodal/shared12_{s0,s42,s3072,bridge,sum,new}.pt --split "$split"
done
python -m experiments.multimodal.droid_report
```

## Results

**Both primary models missed all 284 top-one queries.** Only about one hit was expected from a uniform random guess. A paired bootstrap of two all-zero outcomes gives [0, 0] for the observed difference. That interval cannot establish equal capabilities or exclude rare successes. The full gallery is too hard to separate these models at rank one.

| Check | Eleven sources | With captions | Uniform |
| --- | ---: | ---: | ---: |
| Correct instruction first | 0/284 | 0/284 | 0.37% |
| In first five | 5/284 | 8/284 | 1.84% |
| In first ten | 12/284 | 14/284 | 3.65% |
| Prefer the linked description within the same scene | 48.55% | 46.64% | 50% |

For the first ten, the change was +0.70 percentage points [−2.69, 3.96] with paired scene resampling. The two caption-trained repeats found 1 and 2 correct answers at rank one. Reversing the observations also found zero top-one answers for the main continuation. Its arm-only comparison found four, and its last primary frame alone found two. Of 752 individual sentences, the model retrieved a linked clip first for just two when given all 356 candidates.

These fits had only seen the motion and imagery of other DROID demonstrations. They had learned language from different tasks and sources. Further training on captions transferred to [spoken command identification](grabo.md#results), while this experiment found no reliable benefit for assigning an instruction to an unfamiliar robot video. The [joint study](integration.md) adds paired robot demonstrations from a separate collection.

[Test rows](scores/droid_words/test.csv) · [Paired intervals](scores/droid_words/test.json) · [Development](scores/droid_words/dev.csv) · [Anonymous scores and links](../artifacts/multimodal-droid-words.json)

```bash
python tools/artifacts.py fetch multimodal-droid-words
python -m experiments.multimodal.droid_report
```
