# Can Fiber complete a compass?

A [timing comparison](shape.md) suggested a speech and writing shape on new requests, with possible shortcuts through phrase length. Here we look for a shared Euclidean structure **in the effects** of four real spoken commands. The opposite of left is right. Up and down should have a similar midpoint. In a square, if we know up, down and left, the missing point equals up + down − left.

## Plan written before measuring the compass

Use the published twelve-source checkpoint, seed 0 first, seeds 42 and 3072 for replication. Include its eleven-source parent. Use the existing [simulated room](voice.md) test set with 256 groups and two door alternatives. The checkpoints have seen the four direction words and text supervision for dominant motion direction. This is an analysis of familiar skills on held-out clips and scenes. The model developer has already seen earlier task results.

- Draw 256 distinct Google Speech Commands test clips per word using the existing speaker-balanced procedure and test simulation seed plus 319. Use all four recordings and written words in the same two pictures, with each start shared across both pictures. The four labels in fixed order are right, left, down and up. Include all eight shuffled motor programs. For each program we have its simulated trace. The original benchmark only scored the two directions normal to the wall. Only those directions count toward action success.
- Compare the frozen 128-dimensional keys of isolated text and audio, the audio-to-text prediction used in the policy, and the state's predicted latent eight steps ahead. For the forecast give the same current camera and position to every query. Intervene with one spoken command, one written command, or an actual motor program. Average the two curves per direction **only for measuring shape**. Also report the 192-dimensional decoder output immediately before its two prediction heads, the two numerical state values, the state encoding of the actual endpoints, and the camera-removed forecast. Preserve distances in the original coordinates.
- Measure the error of closing the parallelogram. Divide the norm of right + left − down − up by the root mean squared length of the two diagonals. Zero is perfect. Compare both wrong ways to pair points. Also check whether the two axes are perpendicular and of comparable length. Inspect distances within each scene and average over scenes. Compare the true and wrong completions against the six-point study's missing-corner intuition.
- **Primary test.** For each direction, construct the missing **speech** vector by addition and subtraction of the three other directions. Retrieve the nearest of the four actual written vectors. Use each room and each recording as paired. The main contrast is accuracy in the predicted state latent versus accuracy in the unmodified input keys. No fitted rotation, feature selection, alignment, or numerical position readout is permitted for this comparison. Report the reverse direction, corresponding cue and decoder stages, opposite-sign controls and the same calculation against forecasts from actions. These completion tasks specify the opposite pairing. They are supervised diagnostics, not blind recognition. Repeated estimates share words and two camera views. Report paired intervals across starts and a sensitivity analysis across speakers.
- **Action test.** For the two original requests at each door, score the actual eight programs by nearest state latent to the speech-conditioned forecast. Report success for a direct recording and a completion from three recordings. Also report the decoder and numerical endpoints, a cue-level completion in the deployed policy, its ordinary dot-product decision and reversed speech. Run the actual recorded endpoint check. No program labels, true endpoints, direction lookup or ideal axes enter the direct selection. A completion knows which commands are opposites. The action comparisons are exploratory.

A positive result would localize the computation in this trained model. These four named effects in a fixed simulation do not establish a general spatial theory, an understanding of open vocabulary or alignment of independently trained networks.

### Follow-up on the hidden space

The first checkpoint missed almost every completion at full width. Before extracting any subspaces, take exactly two principal components of each scene's eight **motor-conditioned** forecast vectors, without speech, written instructions, curve labels, target coordinates or decoded positions. Apply the orthogonal projection to all the hidden vectors in the same layer. Measure the spoken-to-written missing command and direct choice of motor program in those coordinates. Compare with dimensions three and four and with keeping the full vector. Report both the final predicted latent and the preceding decoder state. Also examine axes shared across scenes, fitted on development rooms only. This is exploratory. A plane with a useful compass is allowed to carry very little of the total variation.

## Results

[Full-width and per-scene results](scores/geometry/compass.json) · [Numerical archive](../artifacts/multimodal-compass.json) · [Scoring code](../../experiments/multimodal/compass_report.py)

A command was easy to match to its written version. It was hard to predict from the other three commands. Here are the totals across the same 2,048 comparisons per run, 1,024 human clips from 229 speakers and two views per start. Three fits reuse the same cases. No voting occurs.

| Representation | Direct speech → text / 6,144 | Missing word / 6,144 |
| --- | ---: | ---: |
| Original 128-dimensional key | 6,086 | 0 |
| Predicted state key | 5,984 | 29 |
| Preceding 192-dimensional decoder | 6,068 | 0 |
| Two largest local motor axes in that decoder | 5,626 | 1,290 |
| Numerical position | 5,991 | **4,703** |

The primary contrast improved by just 0.47 percentage points (95% interval +0.26 to +0.72). Leaving out every group touching a given speaker in turn gave +0.37 to +0.49. Even a wrong pairing scored 284 completions on the state key. The weak gain is **not evidence of a working compass** there. One can recognize four categories encoded as unrelated points.

At the numerical output, the first seed completed 1,625/2,048. The next two completed 1,547 and 1,531. Both wrong pairings together were right three times across all three runs. Across the 1,024 executed decisions per fit, the ordinary displacement dot product reached 3,017/3,072 combined. Completing the numerical effect before that decision reached 2,583/3,072. Matching the unedited spoken state key directly to a predicted motor state by distance gave 611/3,072. Nearest movement and largest progress are different decisions. The mixed per-room projections motivated the [fixed development-plane test](plane.md#results).
