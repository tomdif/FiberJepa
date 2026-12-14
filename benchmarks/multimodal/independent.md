# Do separate encoders find the same shapes?

Suppose one network only gets photographs. A second learns only by comparing descriptions of the same photograph, without seeing the photograph. Can a change of coordinates bring the two representations together? This is a **diagnostic study** inspired by [the work on alignment between independently trained representations](https://arxiv.org/abs/2610.39302). It uses smaller models, different preprocessing and a different training objective. It does not reproduce that paper's numerical results.

[One shared Fiber-JEPA](README.md) is the intended deployed model. The experiments here isolate how much agreement could emerge without joint training. None of these separate encoders becomes a component of the deployed model.

## Design recorded before training

Use the [SpokenCOCO](spoken.md) source partitions. Compare five runs for each of three seeds, 0, 42 and 3072. Train from scratch on the 117,263 training photographs or their associated descriptions, without any pretrained representations. Use independent initializations, samples and augmentation draws across sensors. Within the same sensor, share initialization, left example, masking draws and budget between the two pairing conditions. Only one sensor's observations enter each loss.

| Input | Within-scene views | Same-observation control |
| --- | --- | --- |
| RGB | Two independently augmented crops of the same photo | Same model in all comparisons |
| Text | Two different caption rows for that photo | Mask the same sentence twice |
| Audio | Two different recordings for that photo | Mask the same recording twice |

Use photo-group membership to form pairs. A distinct row may have identical words. The models have no access to the grouping key, to a speaker ID, or to scores from a different model. Group membership gives weak supervision. All models can experience the same underlying scenes in different orders. They never jointly optimize a pair of modalities.

Use Fiber's small observation [encoder implementation](../../fiber/multimodal/model.py) at width 96, eight slots, two mixer layers and a 32-dimensional final vector before unit normalization. Train the encoder to predict another view with an identity predictor. Minimize the mean squared discrepancy plus a penalty toward zero mean and identity covariance. Report actual effective dimension. A low agreement loss alone can indicate collapse. Use the final update at 8,192 steps with 256 pairs per update, AdamW and peak learning rate 0.0005. Fixed independent seeds. No early stopping, prompt, external text model or hyperparameter choice based on the transfer data.

## Alignment and transfer

1. Average the encoded vectors for all recordings or captions of each picture to form one scene vector. Use one center crop as the image vector. Subtract means fitted on the 1,024 development scenes and normalize each centered vector to unit length. Fit a single orthogonal map by singular value decomposition on these **paired** development scenes. Allow a reflection. Keep it fixed for both evaluations. Also check a determinant-positive rotation, no rotation, a shuffled pairing and single-description queries.
2. Apply the maps on the full 5,000-scene [COCO evaluation gallery](spoken.md) and the 1,000-scene [Flickr8k gallery](flickr.md). The second collection is independent of the maps and models. Report mean matched cosine, retrieval in both directions at ranks 1 and 10, rotation-invariant similarity of the pairwise distances before alignment and error relative to an exact isometry. Compare training seeds within a sensor as an empirical reference. Exact agreement would require a distance correlation and aligned cosine close to one. Above-chance matching alone does not establish it.
3. The primary comparison is matched cosine for text versus photographs on COCO, **different descriptions minus repeated sentence**, using the orthogonal map. Pair scenes across methods, average the three seed-specific differences, and report a 95% interval by 20,000 resamples of scenes. Transfer to Flickr, speech versus photos and text versus speech are secondary. Keep uncertainties conditional on these fits. Report the number of samples, embedding dimensions, alignment anchors and speaker overlap. Include poorly performing runs. Do not treat this as a test of autoregressive text modeling.

The alignment uses pairs and never sees the evaluation matches. The raw geometry score needs no fitted map. Some wordings repeat between partitions. All COCO evaluation speakers appear in the training set. The experiment cannot establish performance on arbitrary modalities or prove convergence at larger scale.

## Results

**Different descriptions improved agreement across sensors. The distances still differ considerably.** The primary text–image gain in mean matched cosine was **+0.0730** (paired 95% interval **+0.0672 to +0.0790**). All three runs improved (+0.0736, +0.0785, +0.0670). Reusing exactly the same development alignment on Flickr8k gave **+0.0411** (+0.0286 to +0.0538). These intervals measure variation from resampling pictures at fixed model weights. They do not include retraining uncertainty.

| First input → second input | COCO different | COCO same | Flickr8k different | Flickr8k same |
| --- | ---: | ---: | ---: | ---: |
| Text → photo | 0.1171 | 0.0441 | 0.0710 | 0.0299 |
| Speech → photo | 0.0809 | 0.0032 | 0.0417 | −0.0059 |
| Text → speech | 0.4918 | 0.0243 | 0.4106 | 0.0276 |

These are matched cosines, bounded by −1 and 1. Exactly matching unit vectors would score 1. The photo model stays fixed within seed. “Different” and “same” refer to how each language model formed its training pairs. Both models change in the third row. Changing **only speech** from repeated recordings to different recordings, keeping text on repeated sentences, already brought the COCO score from 0.0243 to 0.2474. Changing only text gave 0.0248. The two inputs here also share wording, since the recording is a reading of a caption.

### Do the shapes agree before fitting a rotation?

An orthogonal map preserves distances. We computed the correlation of Euclidean distances between every distinct pair of centered, unit-normalized scenes in the two spaces. The normalization uses separate development means. The distance calculation never uses a fitted rotation. A large value means that two pictures far apart in one representation also tend to be far apart in the other. There are 12,497,500 pairs on COCO and 499,500 on Flickr8k. Pairs sharing a picture are dependent.

| Comparison using different descriptions | COCO distance correlation | Flickr8k distance correlation | COCO matched cosine | COCO point RMSE |
| --- | ---: | ---: | ---: | ---: |
| Text and photo | 0.055 | 0.051 | 0.117 | 1.329 |
| Speech and photo | 0.035 | 0.031 | 0.081 | 1.356 |
| Text and speech | 0.396 | 0.517 | 0.492 | 1.007 |
| Two independent photo fits | 0.773 | 0.760 | 0.836 | 0.573 |
| Two independent text fits | 0.903 | 0.950 | 0.916 | 0.409 |
| Two independent speech fits | 0.665 | 0.727 | 0.707 | 0.765 |

For point RMSE we take the square root of twice one minus the mean matched cosine per fit, then average fits. It measures the residual Euclidean distance after alignment. Even independent fits of the **same** sensor show differences. The effective ranks of the raw scene vectors on COCO averaged 31.83, 31.69 and 27.60 of 32 for photos, text and speech. Here effective rank is the exponential of the entropy of normalized covariance eigenvalues. Poor agreement with photos can occur when each representation still has high effective rank.

### Can one representation find a particular scene?

| COCO search, scene means | R@1 → | R@10 → | R@1 ← | R@10 ← |
| --- | ---: | ---: | ---: | ---: |
| Text → photo | 0.15% | 1.21% | 0.08% | 0.82% |
| Speech → photo | 0.11% | 0.87% | 0.10% | 0.75% |
| Text → speech | 1.09% | 7.89% | 1.35% | 9.81% |
| Uniform random | 0.02% | 0.20% | 0.02% | 0.20% |

For each picture there is **one** candidate per sensor. The correct candidate is its other representation. For ties we report the expected hit rate under random ordering of the tied candidates. A ranked list of ten still misses most matches. This differs from [joint training with all individual recordings in the gallery](spoken.md).

| COCO matched cosine | Orthogonal | Proper rotation | No map | Shuffled anchors | First description |
| --- | ---: | ---: | ---: | ---: | ---: |
| Text and photo | 0.1171 | 0.1167 | −0.0088 | 0.0111 | 0.1099 |
| Speech and photo | 0.0809 | 0.0808 | 0.0032 | 0.0027 | 0.0508 |
| Text and speech | 0.4918 | 0.4912 | 0.0118 | 0.0053 | 0.3323 |

Forbidding a reflection made little difference. Matching development scenes correctly mattered. Each model was trained on one sensor, but we **used 1,024 paired scenes** to align them. The final column reuses that same fit on the first observed row for each scene instead of the mean. Pooling descriptions of the same scene helped most for speech. Related findings on a four-command task inside a single shared predictor are [reported separately](geometry.md).

### Model and data accounting

Each file stores a common encoder class with 623,088 parameters. The number of parameters participating in the optimizer's gradient calculation was 409,320 for photos, 373,488 for text and 408,120 for audio. The other input branches are unused. Each run drew 2,097,152 pairs, with repetition across updates. We trained 15 encoders in all. There is no universal claim about optimal training or a comparison with next-token prediction here.

The training, development and evaluation partitions of SpokenCOCO contained 587,064, 5,123 and 25,035 recordings. All 1,793 evaluation speakers also appear in training and 1,537 evaluation rows have a normalized transcript occurring in training. Flickr8k has 5,000 recordings across 176 speaker groups. Five transcript rows also occur in training. We could not establish speaker overlap between collections. See the source checks for [COCO](spoken.json) and [Flickr8k](flickr.json).

## Reproduction

[Summary by pair](scores/independent/summary.csv) · [All 390 conditions](scores/independent/conditions.csv) · [Matrices checked, spectra summaries and intervals](scores/independent/geometry.json) · [Independent training](../../experiments/multimodal/independent_fit.py) · [Frozen identities](frozen/independent.json) · [Scoring](../../experiments/multimodal/independent_align.py) · [Weight and score manifest](../artifacts/multimodal-independent.json)

```bash
python tools/artifacts.py fetch multimodal-independent
python -m experiments.multimodal.independent_report
python -m pytest -q tests/test_independent_views.py
```

This verifies all 15 checkpoint digests and finite weights, re-solves the maps from development cross-products, checks orthogonality and rebuilds the tables and paired bootstrap intervals on CPU. The release stores anonymous matched scores and exact rank counts. Deriving these again from individual observations requires the original datasets. The raw media and private arrays of scene embeddings are excluded.

In an independent working copy with [SpokenCOCO](spoken.md) and [Flickr8k](flickr.md) prepared, use the following commands to retrain and produce new receipts. The published lock identifies exact checkpoint files, including their training records. Keep the existing lock for auditing the original artifacts. Move it out of the new working copy before sealing new fits. Different hardware or software may produce different weights.

```bash
python -m experiments.multimodal.independent_fit rgb
python -m experiments.multimodal.independent_fit text text_same
python -m experiments.multimodal.independent_fit audio audio_same
python -m experiments.multimodal.independent_export --write
python -m experiments.multimodal.independent_export --extract dev val flickr
python -m experiments.multimodal.independent_align
python -m experiments.multimodal.independent_report --write
```
