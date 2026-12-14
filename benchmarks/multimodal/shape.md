# Do similar commands have the same Euclidean shape?

A shared number of coordinates says little about shared meaning. A stronger question is whether changing one property of a command produces a similar arrangement of points across very different inputs. We specified this test after the [timing study](modifiers.md), before extracting its geometry. It is an internal search for structure.

[A later experiment](tempo.md#the-idea) constructs a timing plane from physical motion, then tests whether a spoken change and a silent demonstration can be added on that plane.

## Fixed questions

Use the unmodified twelve-source encoder. It never saw the timing labels during JEPA fitting. It had received paired spoken and written inputs. Read its final 128-dimensional unit key directly, before the supervised timing readout. Analyze its 192-dimensional memory average separately. Never select a projection by how orderly it looks. Reserve the [84 new requests](normalization.md) for confirmation, including 72 motion requests and 12 declines. Exclude declines from geometry as there is no corresponding motion. Print the earlier 60 motion phrases separately.

- **Shared shape.** The six classes are slow, normal and fast, with or without extra smoothing. Estimate the 15 squared distances between class centers for writing, voice, simulated position history and past motor commands. Use the same frozen network with a single sensor at a time. For the physical channels use the recorded command programs and outcomes for the 512 held-out routes. Supply a fixed 20 actions or 21 positions including the origin. Fill time after arrival with rest. Compare with a control that uses the same number of equally spaced samples along each path, removing total duration. Preserve channel units and state calibration.
- **Primary test.** Correlate the 15 class distances in writing and voice, and in each language channel versus physical positions. Use the Pearson correlation of distances estimated with independent examples, including negative estimates. Permute the correspondence of the six classes in the second channel in all 720 possible ways. The one-sided p-value counts alignments at least as large as the observed one, including the identity. Apply Holm adjustment within the three primary comparisons on the fresh key panel. All other results are descriptive. Six labels provide limited resolution.
- **Does the shape mean pace or smoothness?** Compare with two fixed references. Pace differences use squared differences in nominal duration. Steadiness differences use the indicator of a changed smoothing request. Also report whether changing a single attribute gives parallel directions across other attributes. Compare these with the actual structure in each sensor. Labels reflect our interpretation of the phrases.
- **Can a missing corner be predicted?** For each of the six conditions, hide its examples from a source-to-destination orthogonal fit. Center the other five landmarks in each channel. Estimate the orthogonal map from the associated training directions only. Map the hidden source landmark and identify its nearest destination among all six independent held-out landmarks. A random permutation of correspondences and a fixed translation of the visible attribute differences are comparisons. Do not train a neural alignment model on these six points. Report every corner, including failure.

For language, treat one complete request as the unit, averaging different synthesized voices **after encoding**. For physical sensors use one independent room start, averaging its four queries after encoding. To estimate a squared distance, subtract condition B from condition A per unit, and average dot products across distinct units. Use distinct phrases for the two channels in an additional split-half check. Fitting or averaging over a command requires labels. This is a geometry study and cannot replace blind recognition on individual commands.

This study draws on [representational similarity analysis](https://doi.org/10.3389/neuro.06.004.2008) and the [Platonic representation theorem](https://arxiv.org/abs/2610.39302). Our encoder shares weights and uses paired training. Agreement may come from supervision, identical words across voice and text, duration cues or the construction of the six goals. A six-point resemblance cannot establish a uniquely identifiable or fully interpretable hidden space.

## Results

[Fresh phrasing](scores/geometry/timing_fresh.json) · [Earlier phrasing](scores/geometry/timing_test.json) · [Motion features](../artifacts/multimodal-command-shape.json) · [Scoring code](../../experiments/multimodal/command_shape_report.py)

With identical wording in both sensors, the six spoken and written group centers had similar distances. This failed a stronger check using **different wording**. It also failed to match the physical separation of the movements.

| Frozen unit keys on 72 fresh motion phrases | Correlation of distance estimates |
| --- | ---: |
| Written and synthesized speech | **0.845** |
| Written and position history | −0.022 |
| Speech and position history | −0.088 |
| Action and position history | 0.947 |
| Speech and recording duration | 0.849 |

Only 4 of the 720 possible label correspondences scored as high as the actual text–speech pairing (p = 0.0056, Holm-adjusted 0.0167). The original 60 phrases gave 0.475 (42/720, p = 0.0583). Duration alone correlated about as well with the speech shape as the text did. Removing linear effects of character count, word count and recording length reduced the new text–speech correlation to 0.329 (135/720). This is a descriptive sensitivity check.

Across the 924 equal splits of 12 phrases per class, the mean correlation fell from about 0.65 for the same wording to 0.32 for the other half. Using the older phrases in one modality and fresh phrases in the other gave −0.065 and −0.057. Aligning on five labels and predicting the sixth found the right voice category from writing in two of twelve attempts and the right written category from voice in three. Both language channels found the correct position category twice. Six choices give two expected hits by chance. No evidence here supports reading off a general concept of speed across all sensors.

Positions followed the duration reference (0.978). With duration removed by resampling, their distances followed smoothing (0.980). These are real differences in the generated paths. The durations, smoothing rules, rest padding and category labels are supplied by the experiment. They limit how far a conclusion can extend. The [direction test](compass.md) uses human recordings and a different spatial prediction.
