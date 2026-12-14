# Can caption prediction transfer to a different collection?

This is an external test for the [twelve-source study](continuation.md). **Use the original Flickr8k test list of 1,000 photographs and all five recordings per picture.** The goal is to predict a missing image, utterance or caption using the unchanged representation. The training and development splits of Flickr8k play no role. The test was added while the new models were training. At that point we had the eleven-source results and knew the first-stage model was near chance for speech-to-image retrieval on SpokenCOCO development data. No model had been scored on Flickr8k.

[Original split](https://hockenmaier.cs.illinois.edu/Framing_Image_Description/KCCA.html) · [MIT speech](https://sls.csail.mit.edu/downloads/flickraudio/) · [Credits and data terms](../../THIRD_PARTY.md) · [Earlier zero-shot speech and image experiment](https://www.isca-archive.org/interspeech_2024/zhou24c_interspeech.pdf)

## Fixed comparisons

- Use the same last-step `shared12_s0` as the primary model across all tasks. Compare to the unadapted `unified_s0`, the two other seeds and the three training controls. Use no external teacher, reranker, in-domain calibration, model selection or interpolation. Previously learned image, speech and text processing stay fixed.
- Use the official picture order and caption indices 0 to 4. Match waveforms to captions using MIT's manifest. Use lower-case ASCII words and numbers separated by one space. For an image query accept any associated recording or caption. For a speech-to-text or text-to-speech query require the same normalized sentence, allowing duplicate positives. Search the entire gallery. Measure expected top-1, top-5 and top-10 recall under uniform tie breaking.
- Compare predicted embeddings to direct similarity. Pair the two other inputs, then change one at a time to a mismatched observation. Use the same [rules](spoken.md) as for SpokenCOCO. Report both directions for the **speech and image** test prominently, including losses. Text retrieval is a separate question. Chance recall for speech-to-image top-one is 0.1%.
- Check overlap with the actual SpokenCOCO training pack using Flickr image numbers in COCO annotations, resized bytes, center-cropped bytes, log-mel features and normalized transcript bytes. Keep all original cases. Report the new-transcript subset among queries based on a recording. A different collection does not ensure the speakers are different. There is no reliable common speaker identifier.
- Use paired comparisons with 20,000 resamples of whole pictures, including all associated recordings. Repeat by speaker for audio-only queries. Neither captures both dependencies jointly. These are descriptive intervals at fixed gallery and model weights. The scale, pretraining data, methods and preprocessing in other studies vary. An internal zero-shot result cannot establish a leaderboard ranking.

## References

Micah Hodosh, Peter Young and Julia Hockenmaier (2013). [Framing Image Description as a Ranking Task](https://hockenmaier.cs.illinois.edu/Framing_Image_Description/KCCA.html). Journal of Artificial Intelligence Research 47, 853–899.

David Harwath and James Glass (2015). [Deep Multimodal Semantic Embeddings for Speech and Images](https://people.csail.mit.edu/dharwath/papers/Harwath_ASRU-15.pdf). IEEE ASRU, 237–244.

## Data audit

The [input manifest](flickr.json) has 1,000 distinct images, 5,000 recordings by 176 speakers, and 4,992 distinct normalized captions. Exactly five queries have the same normalized sentence as an example in our SpokenCOCO training set. The other 4,995 form the additional transcript subset. The source includes 99 sentences that need more than one text block.

No test photo matched a training photo by Flickr number, 80 × 80 image bytes or the center 64 × 64 crop. None of the 5,000 audio features matched the training audio byte for byte. The checks cannot detect all edits of the same scene, shared subject matter or related wording. Eight repeated caption entries create genuine duplicate answer candidates.

[Source file digests](flickr_sources.json) · [Conversion](../../experiments/multimodal/flickr_data.py) · [Evaluation](../../experiments/multimodal/flickr.py) · [Score reconstruction](../../experiments/multimodal/flickr_report.py)

To verify the audit, prepare [SpokenCOCO](spoken.md) first. Its training arrays and original COCO annotations are needed only for overlap checks during conversion. The Flickr8k download adds about 5.6 GB. Convert into an empty `scratch/flickr` directory. All raw and processed media remain local.

```bash
python -m experiments.multimodal.flickr_data --download
python -m pytest -q tests/test_multimodal_flickr.py
```
