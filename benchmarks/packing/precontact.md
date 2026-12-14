# How much does the first view matter?

In the [first cross-camera test](sensors.md#fifteen-wrong-solutions), all 15 wrong plans came immediately after the hand began playing. A hidden light can make a good action model look wrong. We now allow observations before the first reach.

The two sensors, fitted action mappings, color convention and 24-bit plan test stay fixed. Only the evidence available to each sensor changes. As before, the model receives all event times and horizontal wrist locations at those events. There is no command execution in this experiment.

| Policy | Observations per side | Exact sets on the previous 1,835 | Pairs without error |
| --- | --- | ---: | ---: |
| Single | Most recent after-image | 1,102 | 0 |
| First | Image immediately before the first press, then wrist alone | 1,485 | 46 |
| Carry | Before and after each event, transported by the action effect | 1,820 | 51 |
| Initial | **Only the first frame of the whole episode**, then wrist alone | 1,835 | 64 |
| Add | Carry plus the first frame of the episode | 1,830 | 60 |
| Scan | Carry plus four frames before the first press | 1,833 | 62 |

Initial gave the best results here. It can also propagate an initial error for the entire episode. Adding correlated observations from an occluded view can worsen an initially correct estimate. These are diagnostics on known cases. The initial snapshot is not guaranteed to show all 24 buttons.

## Fresh comparison

Use all play episodes 528 through 1,039 inclusive. Rig A receives even episodes and B the next odd episode. The fit used separate play for both cameras. Compare the sets after each corresponding press until the shorter episode ends. Include repeated boards and count any matches to training or development. Use the same macro average, 20,000 paired episode-pair bootstrap samples and 95% interval as before. Do not select cases according to the measurements.

Before a press, Scan uses the reset frame and up to three additional frames evenly spaced across the interval from reset to the frame immediately before the first press, excluding that last frame. Use a frame only once. Predictions begin after the event. This needs a short buffer of earlier observations and the event timestamp. Initial uses reset only, with no correction from later pictures.

**Primary** is Scan minus Carry in exact minimum press sets. Also report Add and Initial against Carry, and Scan against Add. The fresh sample has 256 independent pairs of games for resampling. Even a perfect score would be conditional on known event boundaries, shared wrist geometry, commuting binary switches and the simulator's camera distribution.

[Source](../../experiments/packing/precontact.py) · [Protocol hashes](precontact.json) · [Previous errors](precontact_original.csv) · [Earlier paired results](precontact_original.json)
## Results on 512 more games

**7,344 of 7,347 exact plans** with four early frames and contact observations. Scan improved on Carry by 0.53 points [0.37, 0.70] after averaging within pairs of games. It improved 37 pairs and hurt none. Scan gave a correct first action on all 7,347 comparisons. The proposed set differed by 12 presses in each of the three exceptions. These figures describe an offline inference task.

| Evidence | Entire plan | Mean across pairs | Pairs without error, of 256 |
| --- | ---: | ---: | ---: |
| Scan | 7,344 | 99.96% | 253 |
| Add | 7,335 | 99.84% | 246 |
| Carry | 7,305 | 99.43% | 217 |
| Initial | 6,943 | 94.49% | 235 |
| First | 6,316 | 85.96% | 197 |
| Single | 4,512 | 61.41% | 0 |

**The perfect one-picture score did not repeat.** With Initial, an error could persist for the whole game. Its 235 perfect pairs conceal 404 failures. It trailed Carry by 4.94 points [2.62, 7.57]. One extra reset observation added 0.41 points [0.27, 0.56] to Carry. Four early observations improved another 0.12 [0.04, 0.22] over one. All 14,865 contacts were classified correctly. Four endpoint observations on A and five on B repeated training or development configurations. We retained all nine.

## Replication

Fetch `packing-sensors`, `packing-lights` and [`packing-precontact`](../artifacts/packing-precontact.json). Run `python -m experiments.packing.precontact report`. For regeneration, first follow the [pixel instructions](../../docs/packing.md#cross-camera-switches), then run `python -m experiments.packing.precontact render` before the report. Omitted frames are excluded by row index. The comparison includes the exact chronological index of every error.

[All measurements](precontact_fresh.json) · [All errors](precontact_fresh.csv) · [The three missed plans and an uncertainty test](ambiguity.md)
