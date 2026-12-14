# Can two cameras discover the same commands from different play?

Two robots see different games of Lights Out through different cameras. They share a table coordinate system and can measure where their wrists were when they pressed. Neither sees a diagram of the board. Can one take a photo of its current board, receive a photo from the other robot and recover the **entire shortest plan** between them?

In this controlled test the robots are simulated. Each camera rig observes two opposite views at 128 × 128 pixels. The rigs differ by 90° in azimuth. They see different episodes, with no shared picture or board configuration in training. We also test transfer to a [numerical sensor](lights.md) trained on yet another set of episodes.

## An action gives a coordinate a name

1. **Where did the hand act?** At a switch event, record horizontal wrist position. Cluster those positions separately in each stream using 24 farthest-first seeds and median updates. Match centers across streams by mutual nearest neighbor in the same physical coordinate system. No button identity labels go into the fit.
2. **What changes together?** Select pixels that are sometimes predominantly red and sometimes predominantly blue. Group pixels whose color signs agree on over 90% of their joint observations. Use the 24 largest groups. Each gives a signed vote. A hidden light can have votes from its other camera.
3. **What survives an occlusion?** The frame after one event and the frame immediately before the next event show the same light settings. The hand has usually moved. Add their votes for training, within one episode only. Estimate the sign changes caused by each contact using a majority of the pairs with nonzero votes on both sides.
4. **What is the common representation?** Each rig independently learns a table of signs reversed by each contact. [Invert the table modulo two](distance.md#why-the-check-covers-all-starts-and-goals). This expresses a whole board in **one bit per action**. The order of the visual groups cancels. The action axes can be matched using wrist coordinates alone. For binary vectors in this space, squared Euclidean distance counts the presses needed to move between them.
5. **What can the model remember?** At inference, process the frames strictly in order. Predict the change in sign of each stored vote for the detected event, then add votes from the latest observation. This lets visible changes correct earlier estimates. A missing event or a mistaken transition can also corrupt memory.

### Information supplied

We assume 24 lights with two colors, 24 distinct press locations, rigid cameras and reversible, commuting, linearly independent effects. The shared color convention treats red as positive and blue as negative. A color difference below 50 in absolute value abstains. A tied final vote defaults to red. The two sides share an aligned wrist frame and **known event boundaries**. The data extractor uses logged changes to find those boundaries. The optical fit does not receive the light states, press IDs, camera matrices, spatial masks, grid, neighbor list or goal. We use logged simulator state to render the original poses and as an answer key for scoring.

This is a structured predictive model. The action basis follows from explicit assumptions and fitted effects. We do not claim unassisted alignment between arbitrary modalities, or that a neural JEPA learned a unique coordinate system.

## Training and development

Use the [OGBench 4 × 6 play archive](https://rail.eecs.berkeley.edu/datasets/ogbench/puzzle-4x6-play-v0.npz). Re-render the logged snapshots before and after each observed change. Do not synthesize a clean view of hidden buttons. Disable shadows, reflections and antialiasing. Use a 40° field of view, 0.88 m distance, 50° depression and fixed center (425, 0, 90) mm. Rig A has azimuths 17° and 197°. Rig B has azimuths 107° and 287°.

| Stream | Episodes, zero based | Events | Pixels retained | Largest contact error against the state fit |
| --- | --- | ---: | ---: | ---: |
| Numerical reference | 0–15 | 463 | — | — |
| A | 320–351 | 927 | 1,554 | 2.43 mm |
| B | 352–383 | 935 | 1,715 | 2.98 mm |
| A development | 384–387 | 116 | — | — |
| B development | 388–391 | 116 | — | — |

All 2,094 optical training and development changes survived the cross-stream duplicate check. Learned locations matched between rigs to within 2.17 mm. With action order aligned, both fitted tables matched the entire numerical effect table up to column order. Without joining the two observations of an unchanged board, the direct estimates differed at two entries on A and one on B.

On the 232 development snapshots per rig, independent images gave 198 exact boards on A and 202 on B. Carrying and updating evidence gave 232 each. Using only the first picture in each episode and the inferred presses also gave 232 on A, but 198 on B. These episodes informed the experiment. They do not enter the test.

## Protocol before the new comparison

Use the complete episodes 400–527. Give even episodes to A and the next odd episode to B. Use **all** transitions and keep repeated configurations in the analysis. Count any overlaps with prior training or optical development configurations. For the cross-camera test, join the first press of the two episodes, then their second presses and so on until one runs out. No test image from the other rig enters a sensor's own predictor.

**Primary measure** is the gain in exact shortest press sets for Carry over Single across the 64 episode pairs, after a press on each side. Score the full set against the independent simulator rule, including the empty answer. A correct first action alone is insufficient. Report the difference in percentage points, giving each pair the same weight. Use 20,000 paired bootstrap draws of whole episode pairs with a two-sided 95% percentile interval. Give pooled counts as well.

| Estimator | Observations used in the current episode |
| --- | --- |
| Carry | Update the sign of historical evidence through the inferred action, then add the current image |
| Single | Only the latest image |
| Pair | Use just the before and after images for the current press and its inferred effect |
| First | Propagate the very first picture forward using wrist events, with no later camera corrections |
| Last | Retain the last nonzero vote per light, ignoring interventions |
| Wrong | Same as Carry with a cyclically shifted event identity |
| Stale | Sum all observations, ignoring interventions |

Also test each sensor against independently specified numerical goals. Count correct absolute boards, wrist classification errors, action sets, shortest lengths and optimal first moves. Include a deliberately mismatched contact order. Compare Carry against First and Pair as secondary tests. A gain against Single need not mean new evidence improves over dead reckoning. All of these are offline tests. The procedures do not advance the physics or try to press a target button.

[Optical fit](../../fiberjepa/switch_vision.py) · [Causal update](../../fiberjepa/event_history.py) · [Training checksums and alignment](sensors_fit.json) · [Held-out lock](sensors.json) · [Renderer](../../experiments/packing/event_frames.py) · [Test streams](../../experiments/packing/event_capture.py)
## Follow-up experiments

On [512 more games](precontact.md#results-on-512-more-games), securing evidence before the first press helped. A further [1,024 games](ambiguity.md#results-on-1024-further-games) tested color ambiguity and how often a policy can start before the entire plan is known. We also test the [arm in closed loop](press.md).

## Results

**1,820 of 1,835 complete solutions were correct** from one rig's board to the other. Carry improved over a single snapshot in all 64 pairs of held-out games. Giving each pair equal weight, the gain was **39.14 percentage points** [36.99, 41.25]. The solution must take one entire board to the other with the minimum number of presses. Many wrong solutions would still start with a useful first move.

| Evidence after each press | Exact sets | Mean across pairs | Optimal first action | Correct length | Perfect pairs of games |
| --- | ---: | ---: | ---: | ---: | ---: |
| Carry | 1,820 | 99.18% | 1,832 | 1,825 | 51 |
| Current event pair | 1,561 | 85.06% | 1,746 | 1,618 | 0 |
| First picture, then wrist alone | 1,485 | 80.92% | 1,740 | 1,561 | 46 |
| Single picture | 1,102 | 60.04% | 1,533 | 1,219 | 0 |
| Last visible value | 677 | 36.89% | 1,336 | 875 | 0 |
| Accumulate with no update | 2 | 0.11% | 911 | 218 | 0 |
| Carry with incorrect actions | 0 | 0% | 892 | 226 | 0 |

An observation is a synchronized pair of pictures on each side. Relative to using only the current event pair, history added 14.13 points [12.81, 15.41]. Relative to propagating only the first picture, continued observation added 18.26 [10.84, 26.35]. With the correct action histories but the wrong correspondence between rigs, **0/1,835** complete answers were correct. This task rewards matching the **effect of an action** across sensors.

All 1,845 contacts on A and 1,862 on B were assigned correctly. None of the evaluated configurations matched the training or development comparison set. With a numerical goal, A returned 1,827 correct sets out of the same 1,835 cases and B returned 1,828. On the full unpaired streams the post-contact board was exact 1,837/1,845 times on A and 1,855/1,862 times on B. A simple sign update sufficed once enough evidence arrived. There is no comparison to another neural JEPA on this new test.

### Fifteen wrong solutions

All 15 errors occurred on the **first two events** of an episode, 13 on the first and two on the second. Across the two sensors these errors involved 17 mistaken light values. Nine were ties with no net vote. A sign error before inversion can change many coordinates after it. The 15 errors together produced 161 extra or missing presses in the proposed sets. They were retained in every table. [Detailed errors](sensors_misses.json) · [Diagnostic code](../../experiments/packing/event_errors.py)

[All 12,845 decisions](sensors_results.csv) · [All streams, intervals and comparisons](sensors_results.json) · [Sensor files and votes](../artifacts/packing-sensors.json) · [Rebuild the test](../../docs/packing.md#cross-camera-switches)
