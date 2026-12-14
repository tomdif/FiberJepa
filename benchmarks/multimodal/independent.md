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
