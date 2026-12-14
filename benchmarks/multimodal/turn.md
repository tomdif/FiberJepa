# Can a hidden compass actually turn?

In the [first overlap study](overlap.md), an opposite written instruction steered a spoken query by replacing two coordinates in a shared decoder. That test gave the model the opposite command. Here we test a harder operation. Can we take a spoken instruction, turn a hidden vector a quarter turn and send the agent through the correct door **without supplying the new goal**?

## Protocol recorded before evaluation

Use 256 newly drawn TwoRoom starts, two door alternatives and the same eight programs as in the original [voice task](voice.md). Rule out every earlier start from the speech, timing and plane studies. Replay the simulator twice and verify every trajectory. Keep all 512 scenes and both eligible final goals per scene. Use all four directions per start, with 1,024 distinct human recordings from the Speech Commands development speakers, 256 per word. These speakers are disjoint from training and the earlier test clips. Our other development analyses have used this split. This is confirmation of a mechanism on new room and speaker combinations within familiar tasks.

Use all three twelve-source seeds and the original eleven-source parent. No further parameter training. Keep the exact [overlap axes](frozen/overlap.json). Do not select an axis after seeing the outcomes. The spoken word is the input. A signed rotation is the requested edit. The goal after rotation is available only to the evaluator. The positive quarter turn in image coordinates takes right to down, down to left, left to up, and up to right.

1. **Main intervention.** In the two-dimensional motor and text overlap plane, subtract the fixed origin given by the centroid of the four development text centers. Rotate by +90° or −90°. Restore the origin. Leave the remaining 190 coordinates unchanged. Resolve the orientation sign from the ordered x and y motor differences on development images projected into the plane. No written direction labels, readout weights or speaker examples enter the sign decision. Neither the target word nor its embedding enters the intervention. Send the result through the unchanged numerical decoder, then use the normal policy to choose among the eight real programs.
2. **Primary result.** Report executed success over 2,048 trials for both quarter turns combined. The prespecified contrast is the motor and text overlap versus the mean over 64 random two-planes inside the same three-dimensional word span. Orient each equally using only its motor responses. Show each seed and the mean across the same three runs. Pair every condition by starting point and use 20,000 bootstrap resamples of starts. Report individual directions and both door choices, reversed rotation, failure to apply the edit and the half turn. The unedited controller using the actual target speech, the known final text, and directly rotating the two physical outputs are comparisons.
3. **Replication of interchange.** Give the opposite and quarter-turn target in writing as a separate control. Test swapping the two coordinates as well as swapping their orthogonal complement. Test both the same scene and a fixed development center per word. Measure whether changing the door still changes which curve is chosen when crossing it. A swapped text target is extra information.
4. **Scope.** Repeat in the plane found from the full position gradient restricted to the written span. Use the sign of the position gradient in this case. Compare this with the motor plane alone and the other random controls. As a secondary control use the mean of four typed effects computed in the current scene as a common origin. Compare rotations in both orientations. The fixed-origin estimate is primary.

This is a spatial intervention on four directions taught by weak motion labels. It checks whether the same pair of coordinates can be used as a geometric control interface across different inputs and contexts. It does not test unconstrained instructions, robot safety or general physical understanding.

## Results

[Scores and counts](scores/geometry/turn.json) · [Plans, paths, forecasts and coordinates](../artifacts/multimodal-turn.json) · [Reconstruction](../../experiments/multimodal/turn_report.py) · [Follow-up on the third coordinate](parity.md#results)

There were 233 distinct speakers and 1,024 recordings. The four input words, both room layouts and both signed quarter turns at each of 256 starts yielded 2,048 decisions per checkpoint. The rows use the same eight real simulator traces per layout. A policy only chooses which one to execute.

| Quarter-turn rule | Seed 0 | Seed 42 | Seed 3072 | Three-run mean |
| --- | ---: | ---: | ---: | ---: |
| Turn two motor and text coordinates | 1,084 | 1,297 | 1,430 | 62.03% |
| Replace those coordinates with a written target | 1,266 | 1,379 | 1,491 | 67.32% |
| Replace the complementary 190 coordinates instead | 684 | 842 | 754 | 37.11% |
| Rotate the predicted displacement | 1,982 | 1,892 | 1,940 | 94.63% |
| Ask using a recording of the target word | 2,000 | 1,994 | 1,984 | 97.30% |
| No edit to the original request | 37 | 89 | 46 | 2.80% |

The two-coordinate turn beat the **mean** random plane (46.80%) by 15.23 percentage points, with a paired 95% interval of +14.04 to +16.42. Individual random planes reached 63.72%, 67.19% and 70.85% for the respective seeds, exceeding the chosen plane in each case. The chosen plane therefore has useful information, but the experiment does not establish a unique best pair of axes. Turning the motor-only plane scored 10.07%, using the restricted readout gradient 65.97% and reversing the direction of the main turn 6.56%.

The failure is concentrated in **exchanging axes**. Supplying a typed target and copying its two coordinates gave 3,040 of 3,072 half turns but just 4,136 of 6,144 quarter turns. A half turn takes right to left. Both directions are horizontal. Right to down changes that property too. This distinction motivated a [follow-up](parity.md), using the same recordings for discovery and then [additional recordings for confirmation](compass-transfer.md).

```bash
python -m experiments.multimodal.turn_report
```

The command verifies the published result against the archives in the [reproduction guide](geometry.md#reproduction).
