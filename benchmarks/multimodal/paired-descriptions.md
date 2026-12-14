# What two descriptions have in common

Two people can describe the same photograph differently. “A child walks down the path” and “A girl carries a red backpack” could both be right. Predicting the picture should use what the descriptions share. Matching a recording to the exact words should also preserve what separates them.

This experiment applies the [fiber idea](README.md#what-makes-it-a-fiber-model) to training targets. For two observations with unit embeddings `u` and `v`, use their center `c = (u + v) / 2` and deviation `d = (u − v) / 2`. Fixing the center leaves a set of possible deviations. For unit inputs, `c·d = 0` and squared lengths sum to one. The inputs can be recovered exactly as `c + d` and `c − d`. The split is exact algebra. Whether it improves a model is an empirical question.

**Nothing changes at inference.** There is a single 4,436,016-parameter network. No second description, group label, word list or extra scoring function is required at evaluation. Each input still predicts a single embedding or physical forecast. These are separate development experiments, outside the [joint model comparison](integration.md).

[Coordinate transform](../../fiber/multimodal/training/pairs.py) · [Loss](../../experiments/multimodal/caption_pairs.py) · [Training](../../experiments/multimodal/pair_fit.py) · [Tests](../../tests/test_caption_pairs.py)

## Comparison set before fitting

Start every experiment from the same [twelve-source model](continuation.md). Continue training for 3,120 steps, seed 1101, peak rate 0.0001, with 128 examples from earlier sources and 256 caption recordings in each update. Keep the earlier augmentations and projected gradient procedure. Use the last update. Check the selected recording indices, old source order, input digests, optimizer rates and finite gradient statistics. All fits use the same device type. Extra terms add computation.

| Fit | Photos per batch | Additional visual matching term | Additional speech and writing term |
| --- | ---: | --- | --- |
| `pair_single` | 256 | None | None |
| `pair_paired` | 128 | None | None |
| `pair_weighted` | 128 | Individual embeddings | Individual embeddings |
| `pair_center` | 128 | Pair centers | Individual embeddings |
| `pair_fiber` | 128 | Pair centers | Signed deviations |

In the four paired conditions, draw two distinct sentences from the same photograph. Require unique normalized captions throughout the batch. Keep the photos, caption IDs, crops and audio masks matched across the four conditions. Each photo contributes two augmented views. The first row is the existing training method and sees more distinct photographs per batch. It checks whether the added structure beats ordinary sampling at fixed recording count.

### Losses

Keep the original six directed predictions, three direct comparisons and one rotating mixed context. For matches between images and individual descriptions, distribute the target probability evenly across the two valid alternatives. Average both directions, subtract the constant entropy log(2) and apply the original cosine and spread terms. When predicting speech from writing, or vice versa, the exact utterance still matters. Joint inputs retain an exact target unless the missing sensor is the image.

The last three conditions add half the average loss for the four directions linking pictures to language and one quarter of the mean for the two directions between speech and writing. The weighted control applies the extra weight to individual examples. For the center term, match normalized means of adjacent predicted embeddings with normalized means of the corresponding independently encoded targets. For the deviation term, match normalized differences in both orientations. This makes reversing a pair on both sides a permutation of the same problem. Use a norm floor of 0.05 to limit magnification of small differences. The initial mean and difference split is invertible. This subsequent normalization need not be.

## Decision

The main development comparison is `pair_fiber` against `pair_single` for prediction of a **photo from a spoken caption** (`predict_audio_to_rgb`) across the 1,024-photograph [development gallery](spoken.md). Use 5,123 queries. Also compare with `pair_weighted` to test whether extra emphasis alone explains a gain. Use 20,000 paired photo resamples keeping all recordings of each picture together. Look for a positive change with the lower 95% interval above zero against both controls. Check that speech-to-text recall does not fall by more than one percentage point using the lower bound versus `pair_single`. Report all five fits regardless of the result.

Compare the center and residual separately in adjacent controls. Include all 21 earlier retrieval scores, sentence overlap and rank cutoffs. Do not use the full 5,000-photo evaluation gallery or the external collection to choose a version. This is an exploratory one-seed test. Even a clear gain would need independent repeat training and a transfer evaluation.

```bash
python tools/artifacts.py fetch multimodal-twelve
for mode in single paired weighted center fiber
do
  python -m experiments.multimodal.pair_fit models/multimodal/shared12_s0.pt \
    --name "pair_$mode" --pairing "$mode" \
    --sha256 bbc8b5d0767c3c0a2332c1e308867d9d2943f4d4969cb29eb511178357ff46be \
    --require-code 136c6e6dae792b4dff641f6aaaa367ccc576c2df437f8ff77ac2bb7ebf636f99
  python -m experiments.multimodal.spoken_eval "models/multimodal/pair_$mode.pt" --split dev
done
```

This requires the [training mixture](data.md) and [caption packs](spoken.md). For exact code digests, use the source revision that introduced this plan.
