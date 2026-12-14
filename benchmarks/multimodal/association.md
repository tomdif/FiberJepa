# Which voice belongs with this picture?

A single spoken description can often retrieve its own transcription without using a picture. To require both inputs, give the predictor a photograph and **two separate recordings**, exactly one describing that photograph. Ask for the exact sentence spoken about this scene from the full text gallery. Then change just the photograph. The correct sentence must change. This is an association test with separate candidate signals, not a source separation test on a mixed waveform.

This plan follows the [natural speech development results](continuation.md) and predates scoring this task. Use [SpokenCOCO development](spoken.md) for verification. The primary experiment is [Flickr8k](flickr.md) with its entire 5,000-caption test gallery, including descriptions that also occur in training. Use the frozen twelve-source `shared12_s0` for the main comparison. Repeat on the [integrated model](integration.md) and report all original twelve-source controls. All comparisons use the same model for selecting a partner, predicting what is missing and encoding every gallery item.

## Construct the ambiguity

For each picture keep one recording per distinct normalized sentence. Require at least five such descriptions. Randomly take five without replacement and shuffle the pictures with NumPy seed 621509. If there is an odd number of eligible pictures, set the last aside. Pair successive pictures, reshuffling if two members have any selected sentence in common. Put one recording per picture in each of five trials. The two picture queries for a trial share precisely the same unordered pair of recordings. Neither the gallery nor the target encoders see a photo ID, pair ID, speaker identity or correct-side indicator.

Each picture has five different correct answers, so a photo-only rule can score at most 20% at rank one. Each pair of recordings goes with two different correct answers, so a recording-only rule can score at most 50%. These bounds require equal weighting and the same answer for identical input. Use expected credit among tied scores. Accept any gallery row with the correct normalized sentence. Keep all gallery rows, including duplicates. For a second test reverse speech and text, with a picture and two written descriptions as input and all recordings as the gallery.

## Fixed inference rules

- **Photo only.** Predict the target embedding from the photo.
- **Options only.** For each gallery entry take the higher of the two predictions' cosine scores from each candidate alone.
- **Add scores.** Average the photo-only and options-only scores for each gallery entry. This is the primary baseline.
- **Concatenate.** Feed the two candidate sequences to the encoder as one history alongside the photo, average the resulting predictions over both orders, then search. Joining two entire utterances differs from the four time blocks used in training.
- **Reciprocal.** For each option, average the cosine between the photo's prediction of that sensor and its observed embedding, and the cosine between the option's prediction of the image and the actual image embedding. Use the higher-scoring option together with the picture to predict the missing target. On an exact tie, average the two joint predictions. Also show selection by the forward score, reverse score or direct observed cosine alone.
- **Known association.** Give only the correct option and photograph, or only the wrong option and photograph. Labels enter only these diagnostic controls and scoring.

The two image queries are solved independently. No one-to-one constraint, task classifier, learned scoring coefficients, caption reranking model, new weights or test-time fitting are allowed. This optional inference rule asks the shared predictor several questions. It is a different workload from a single forward pass.

**Primary outcome.** Report reciprocal minus added-score rank-one recall in percentage points on Flickr8k for a photo and two spoken choices. Report whether reciprocal recall exceeds the 50% single-input ceiling as a separate comparison. Give paired 95% intervals from 20,000 bootstrap draws of disjoint picture pairs. Hold the candidate gallery fixed. Shared speakers can link different pairs. Also measure the fraction of correctly chosen partners, success on both photographs of a trial and recall at five and ten. Keep failures visible, including any case where the simpler sum wins.

## Development check

**Changing only the photograph changed which sentence the model retrieved.** With the twelve-source checkpoint, the reciprocal rule found the correct sentence in 75.84% of questions. That exceeds the recording-only ceiling by 25.84 points [24.18, 27.51]. It improved on adding scores by 3.51 points [2.24, 4.78]. Choosing a recording by direct cosine also worked. The difference against that simpler association was just +0.41 [−0.06, +0.88].

This check uses 1,020 eligible [SpokenCOCO development](spoken.md) pictures in 510 pairs. There are five trials per pair, each asked twice, for 5,100 queries. All 5,123 gallery rows remain available. The speakers were in the training collection. These are custom development results. Transfer to Flickr8k is the primary test.

| Inference rule | Photo and two recordings → transcript | Photo and two sentences → recording |
| --- | ---: | ---: |
| Photo alone | 1.20% | 0.82% |
| Options alone | 46.39% | 45.88% |
| Add scores | 72.33% | 61.98% |
| Concatenate, both orders | 13.63% | 7.98% |
| Direct cosine to choose a partner | 75.43% | 76.14% |
| Predict option from photo | 75.65% | 76.37% |
| Predict photo from option | 75.80% | 76.69% |
| **Reciprocal choice** | **75.84%** | **76.59%** |
| Given the correct partner | 86.20% | 83.22% |
| Given the wrong partner | 0.04% | 0.00% |

For the spoken choices, the reciprocal rule picked the correct recording 86.98% of the time. It picked both correct recordings in 76.51% of trials, and found both exact sentences in 58.24%. The original eleven-source model chose the correct recording 50.69% of the time and never found the exact sentence through this rule. A paired photograph and voice can help when the signals are independently available. Performance on concatenated inputs shows why this result cannot be generalized to unsegmented speech.

[Protocol before scoring](https://github.com/tomdif/FiberJepa/blob/a374453/benchmarks/multimodal/association.md) · [Complete development comparison](scores/association/preview_dev.json) · [Rank files](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-association-preview.zip) · [Checksums](../artifacts/multimodal-association-preview.json) · [Evaluator](../../experiments/multimodal/association_eval.py) · [Paired analysis](../../experiments/multimodal/association_report.py)

## Try two voices

Use your own photo and two distinct 16 kHz mono 16-bit PCM WAV descriptions. Include possible answers in a UTF-8 file with one sentence on each line. [Input details](predictor.md#rank-your-own-descriptions) · [Association API](../../fiberjepa/association.py)

```bash
python -m pip install -e '.[unified]'
python tools/artifacts.py fetch multimodal-twelve
fiber-jepa describe --image photo.jpg --wav first.wav --wav second.wav \
  --gallery sentences.txt
```

The output includes both directed scores and their average. A zero-based index identifies the chosen file. The rankings use that same option for the audio and combined rows. Re-run with a different photograph and keep both recordings and the sentence gallery fixed. The command supports more than two recordings, which goes beyond this experiment. An exact partner tie returns a null index and no rankings in this interactive command. The benchmark averages on a tie. No tie occurred in partner choice for the development model in either direction. The command cannot detect a missing correct option.

To verify the development report without any pictures or recordings, use the downloaded scores. To repeat inference, prepare the [caption data](spoken.md), fetch `multimodal` and `multimodal-twelve` and run the evaluator in a fresh tree.

```bash
python tools/artifacts.py fetch multimodal-association-preview
python -m experiments.multimodal.association_report preview
python -m pytest -q tests/test_association.py tests/test_describe.py

# With the original development data and both sets of weights
python -m experiments.multimodal.association_eval \
  models/multimodal/unified_s0.pt models/multimodal/shared12_s0.pt
```

## Results

The primary model found the right written sentence for **57.05%** of Flickr queries with a picture and two recordings. Adding the two scores gave 49.92%. The paired advantage was +7.13 points (95% interval +5.75 to +8.50). The model exceeded the single-input ceiling by 7.05 points (+5.21 to +8.88). The identity of the picture had to matter because both pictures received the same two choices.

There were 499 disjoint picture pairs and 4,990 queries for each target. The gallery contained all 5,000 rows. The fixed `shared12_s0` identified the correct audio partner 73.39% of the time. Both photographs in a trial received a correct written result only 32.46% of the time. Picking the right partner remains an important source of error.

| Inference rule | Two voices → writing | Two written options → voice |
| --- | ---: | ---: |
| Picture only | 0.62% | 0.38% |
| Options only | 42.02% | 41.88% |
| Add scores | 49.92% | 38.92% |
| Concatenate histories | 10.78% | 7.29% |
| Forward selection | 56.59% | 59.30% |
| Reverse selection | 57.13% | 59.30% |
| Observed cosine selection | 56.59% | 58.62% |
| **Reciprocal selection** | **57.05%** | **59.22%** |
| Supply the right partner | 76.27% | 73.45% |
| Supply the wrong partner | 0.00% | 0.00% |

Selection matters more here than the particular choice of score. For the primary query, the reciprocal advantage over observed cosine was 0.46 points (−0.10 to +1.04). Reverse selection scored slightly higher. The data do not establish that both directions of prediction are necessary.

[Every model, rule, partner test and interval](scores/association/continual_flickr.json) · [Development](scores/association/continual_dev.json) · [Download](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-association.zip) · [Checksums](../artifacts/multimodal-association.json)

```bash
python tools/artifacts.py fetch multimodal-association-preview multimodal-association
python -m experiments.multimodal.association_report continual
```
