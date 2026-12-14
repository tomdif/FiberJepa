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
