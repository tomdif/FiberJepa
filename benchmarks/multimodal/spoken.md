# Adding everyday language, sound and photographs

[SpokenCOCO](https://sls.csail.mit.edu/downloads/placesaudio/) gives us a harder test of unification. Most of the first [eleven sources](data.md) involve a short list of words, actions or sensor targets. A person can also describe an ordinary scene in many ways. Can the same model predict which photograph goes with a spoken sentence, find the corresponding recording from text and retain its earlier skills?

This extension uses a separate checkpoint and evaluation. The [eleven-source primary study](protocol.md) remains unchanged. The training data here include human annotations. Retrieval differs from generating a caption, transcribing open-ended speech or following an arbitrary instruction.

## Data

Each [MIT SLS recording](https://arxiv.org/abs/2012.15454) is associated with a caption and an image in [MS COCO](https://arxiv.org/abs/1405.0312). The [preparation code](../../experiments/multimodal/spoken_data.py) checks the independent image and caption IDs and verifies alphanumeric text after removing capitalization and punctuation. It keeps all 617,222 recordings of the 616,767 annotations. The same annotation can have multiple readings.

Use the 5,000 photographs in the provider's validation file as the final caption holdout. Select another 1,024 photographs from its training file by sorting a fixed digest of each image path. This smaller set is the development partition. No photograph ID can occur in two partitions. Multiple sentences, recordings and speakers can describe one photograph.

| Partition | Photographs | Recordings | Speakers | Recordings whose normalized text occurs in training |
| --- | ---: | ---: | ---: | ---: |
| Training | 117,263 | 587,064 | 2,352 | — |
| Internal development | 1,024 | 5,123 | 1,035 | 331 |
| Final holdout | 5,000 | 25,035 | 1,793 | 1,537 |

All speakers in the two evaluation partitions also occur in training. Report transfer to held-out images and recordings. Do not infer generalization to unseen speakers here. Also report text and audio queries restricted to sentences absent from training, with the same complete gallery. That restriction uses lowercase text with consecutive whitespace normalized. It does not identify paraphrases.

### Checks on the converted data

The [preprocessing record](spoken.json) lists the software versions, exact counts, source identities and SHA-256 digest of every converted array. We checked all 617,222 recordings. None consisted entirely of digital silence. The training partition contains about 708 hours of audio.

We hashed the decoded 80 × 80 RGB values of each photo. The training partition contained 15 extra copies at this resolution. We kept them. Neither evaluation partition had an exact pixel match to a training photo or a repeated pixel array within the partition. This procedure does not detect visually similar scenes or near duplicates.

## Input contract

- Resize each photograph to 80 × 80. The input to the shared image stem is a 64 × 64 crop.
- Compute a 64-band spectrum of the entire 16 kHz mono recording. Resize only the time axis to 256 columns. Read four consecutive 64-column blocks with the existing audio stem. Each utterance is complete before querying the model. The blocks encode relative progress, with no absolute duration or speaker ID supplied.
- Read every UTF-8 byte through the same byte encoder used for the short instructions. Split at a word boundary when possible. Longer strings occupy as many consecutive 96-byte observations as necessary. Mask left padding between observations and right padding inside a block. No transcript is supplied in a speech-only query.

The [sentence converters](../../fiber/multimodal/utterance.py) preserve the original one-word and robot sound interfaces. The use of a complete recording differs from the causal 400 ms windows in [SoundAct](data.md).

## Evaluation questions

Encode each held-out item independently. Use a time-zero prediction of the missing modality to search the entire gallery. Report recall at 1, 5 and 10 and compare with direct dot products of the independently encoded inputs. Use all six directions. A spoken or written query for a picture has one correct image ID among 5,000. A photograph can retrieve any of its captions among 25,035. For audio and text require the matching normalized sentence, including identical readings of a repeated sentence. A related description of the same image is insufficient for a transcription match.

Also predict one modality from the other two together. For text and audio queries report a control with conflicting context to test which observation the model uses. For comparisons between systems resample the same photographs with all their descriptions. Use 20,000 draws and percentile intervals. These intervals describe sensitivity to the choice of photograph. Speakers can recur. None of the tasks measures real robot task completion.

## Reproduce the data

From the repository root, starting with an empty `scratch/spoken` directory, allow around 110 GB for the downloads and converted arrays. Install the multimodal preprocessing dependencies. Check the original [data terms and credits](../../THIRD_PARTY.md). The release excludes raw speech, text and images.

```bash
python -m experiments.multimodal.spoken_data --download
python -m pytest -q tests/test_multimodal_utterance.py
```

The two teams' data are available from [MIT](https://sls.csail.mit.edu/downloads/placesaudio/downloads.cgi) and [COCO](https://cocodataset.org/#download). The code checks the SHA-256 of each source before reading it and compares the output to the archived manifest. FFT libraries, image codecs and numerical differences can change the resulting digests.

## Results

**The model is much better at finding the words in a recording than finding the corresponding picture.** The same `shared12_s0` made every prediction below on 5,000 held-out photographs and 25,035 human descriptions. A hit at one means the first retrieved item was acceptable. The model never generates the sentence or the image.

| Query → target | Recall at 1 | At 5 | At 10 |
| --- | ---: | ---: | ---: |
| Voice → photo | 0.80% | 3.47% | 6.08% |
| Photo → voice | 0.82% | 3.90% | 7.06% |
| Writing → photo | 1.41% | 6.02% | 10.30% |
| Photo → writing | 1.23% | 5.54% | 9.58% |
| Voice → writing | 70.98% | 88.74% | 92.33% |
| Writing → voice | 70.96% | 89.08% | 92.73% |

With both a photo and its spoken description available, finding the right written sentence improved from 70.98% to **74.22%**. The paired difference was +3.24 points (95% interval +2.81 to +3.67). Supplying a different photo reduced the result to 62.39%. A picture can help disambiguate the words. Supplying a photograph alongside writing slightly reduced writing-to-recording retrieval by 0.26 points (−0.48 to −0.04). Giving both speech and text when retrieving photographs produced 1.30%, an inconclusive −0.10 points versus text alone.

On the 23,498 queries whose normalized sentences were absent from training, voice-to-photo recall at one was 0.79% and voice-to-text was 71.04%. The gallery retained all familiar items. The [matched training comparisons](teaching.md#held-out-object-probe) show that a third input helping at prediction time can coexist with a cost from including that input in training. See the [retention results](continuation.md#results) for the cost of the captions-only fit.

[Every model and query](scores/spoken/val.csv) · [Paired differences](scores/spoken/val_paired.json) · [Three fits](scores/spoken/val_seeds.csv) · [Rank archive](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-spoken.zip) · [Checksums](../artifacts/multimodal-spoken.json)

```bash
python tools/artifacts.py fetch multimodal-spoken
python -m experiments.multimodal.spoken_report --split val
```
