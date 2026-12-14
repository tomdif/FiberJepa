# A hidden plane for movement

The [compass](compass.md) was easy to recognize in the numerical position readout, hard to reconstruct inside a full-width vector. A per-room plane chosen by the largest variations in motor predictions did poorly. Is useful spatial information hidden among smaller variations? We test **one fixed pair of orthogonal axes per model**, learned in development worlds, reused without change for every new room and sensor. These are probes of trained networks. Finding a plane with training assistance would be a different result from finding a square in the original distances.

## Registered follow-up

Use the first twelve-source checkpoint, the two other training seeds, and the earlier eleven-source parent as in the compass study. Draw 128 new starts using seed 81067131, disjoint from previous timing and direction tests and development. Use two doors, all four words, and all eight programs per scene. Take 128 additional test recordings per direction in the existing speaker-balanced order, after the 256 used for the compass study. Speakers can repeat across evaluations. No words are new. The primary measure is still retrieving the missing written vector from the three other **spoken** effects. No language need be provided while finding the main axes.

For each model, use all eight program forecasts from each of the 128 **development** pictures. Monitor the 192-dimensional final normalized state of the decoder, and its 128-dimensional projected state prediction. There is no numerical state readout in the following three fits. Center the candidates separately per scene before pooling.

1. **Motor PCA** chooses the top two directions of variation among the forecasts.
2. **Endpoint covariance** selects the top two left singular vectors of XᵀY. X contains forecasts. Y contains the frozen encoder keys of the actual simulated endpoints at the same time. No directional labels enter. This uses measured state and linked observations.
3. **Motor derivative** uses the average derivative of a forecast as a straight controller departs from rest along each of the two actuator channels. Estimate it by a symmetric finite difference with fixed magnitude 0.125 along each axis for eight steps. Keep the orthonormal span. This uses the action coordinates and the model. It needs no measured future, instruction or matching of any spoken words to positions.

**Primary comparison.** Motor derivative minus motor PCA for spoken completion into written targets at the final decoder layer. Measure the actual nearest neighbor in two dimensions, keeping arbitrary origins, angles and scales common to both sensors. Check against the two wrong pairings, the unprojected decoder, action selection and the projected state latent. Use a 95% paired interval over 128 starting groups. Show all three training seeds without choosing between them. Report the parent separately.

**Secondary comparison.** Follow the trained network's own numerical head back toward its inputs. For each development program, compute the gradient of each of its first two output coordinates with respect to the decoder, average over programs and scenes, then orthonormalize the two vectors. This is a readout-guided search in the hidden space. Report the projection separately. Exclude the parallel response branch from this gradient. Also report the mean gradient including this branch and random orthogonal axes. These controls are diagnostic and do not redefine the primary result. Include the original predicted positions, whose two dimensions have explicit spatial supervision.

Every projection is applied symmetrically across modalities without fitting a language map. For a useful plane we want the correct arithmetic to beat both wrong completions, remain consistent across training seeds, and help select actions. No absolute threshold for a breakthrough is defined. Results on the same few named directions are insufficient to claim more general grounding.

## Results

[Scores by layer, method, direction and checkpoint](scores/geometry/plane.json) · [Frames and test cases](../artifacts/multimodal-compass.json)

The fixed motor derivative projection recovered 592, 314 and 542 of 1,024 missing words from speech for the three fits. Motor PCA recovered 370, 161 and 263. The earlier parent recovered 278 and 106, respectively. There were 512 additional human recordings and 97 speakers, with two layouts per start.

The average advantage was **+21.29 percentage points** (95% interval +17.77 to +24.77). Removing each speaker's complete sets of starts gave +20.30 to +22.46. In the derivative plane, the two wrong pairings scored 8 and 22 of 3,072. When choosing real programs by projected dot product, the derivative plane had 1,116/1,536 successes versus 532 for PCA. Unmodified numerical outputs gave 1,523/1,536.

| Missing spoken command matched against writing | Across three fits |
| --- | ---: |
| Unprojected 192-dimensional decoder | 0.07% |
| Per-model motor PCA | 25.85% |
| Motor derivative | 47.14% |
| Gradient of numerical head alone | 52.80% |
| Gradient including response | 61.49% |
| Original position prediction | 78.65% |

The derivative projection of the 128-dimensional state key was weak (394/3,072). Useful structure in an earlier layer does not guarantee the final latent retains it in an accessible form. [Interchanging the two axes](interchange.md#results) tests whether the policy uses them.
