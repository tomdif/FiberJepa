# A clock shared by speech, writing, video and wrist motion

Can one example change the way a robot executes a different movement? Suppose someone says “go faster” and shows a smooth reach at ordinary speed. The robot needs the pace from their voice and the style from their demonstration. We test whether adding two small vectors can carry both instructions into a new reach.

[Registration](frozen/tempo.json) · [Timing coordinates](../../fiberjepa/tempo.py) · [Temporal filter](../../fiberjepa/rate.py) · [Language queries](../../fiberjepa/request.py) · [Scoring rule](../../experiments/multimodal/tempo_scoring.py)

## The idea

A change in position, in a wrist embedding, and in a camera embedding can point in completely different directions. Each still has a **length**. Measure that length between each pair of neighboring observations. Divide by the total length so each reach has one unit of movement. Two pieces of information survive.

1. The average time at which movement happens, weighted by those fractions, measures pace.
2. The spread of those times divided by their average measures how much motion concentrates in the middle of a reach. An arm that gradually starts and stops tends to have a narrower spread.

These quantities ignore the coordinate origin, any rigid rotation of the embedding and one constant scale factor. They depend on the sensor, sampling interval, start and stop. A moving background, camera cuts or repeated movements can break this construction. We record motion in full and keep the sampling rate fixed.

For example, in the teaching data, an ordinary reach moved on average at tick 8.22 with relative spread 0.566. A smooth reach at the same nominal pace gave 8.21 and 0.466. The slow and fast plain reaches gave 10.22 and 6.23. So the two natural changes are nearly perpendicular after rescaling. The code fits two directions from **measured wrist positions**. Half the difference between fast and slow defines a pace step. The difference between smooth and plain at normal speed defines a smoothing step. Zero is the normal, plain center.

The four measured centers supply six proposals. Add the normal-speed smoothing step to each extreme plain pace to predict the two missing corners. The nearest proposal in this plane selects a timing profile. The geometry is deliberately constructed and supervised. This test cannot show that every coordinate in the original representation is interpretable. [Earlier tests of the frozen space](shape.md#results) address a different question.

## What learns

Start from the same frozen [5,244,250-parameter motor system](motor.md) for all streams. The camera supplies 64 × 64 RGB frames. The movement sensor supplies only three measured wrist coordinates. Each is embedded separately, one frame at a time. Both use the same temporal filter, which takes only the normalized change sequence. Fit its **5,121 parameters** on 256 reaches by predicting the fractions of actual wrist travel in each interval and their cumulative sums. There are no timing labels in this loss. The four groups are known when constructing the directions. At test time a video is scored without paired wrist data.

A shared **178,090-parameter** readout uses the motor model's text and audio features. Three queries look for pace, smoothness and requests outside the timing interface. A distribution over the three plain pace proposals gives a weighted position. The estimated chance of smoothing determines how much of the measured smoothing direction to add. Refusals bypass the movement selector. The full pair of readouts plus the frozen system has **5,427,461 parameters**. These readouts are additional supervised components. The profiles, geometric goal and feedback procedure are specified by the experiment.

- **Complete** teaches both fields on every accepted example. **Separate** teaches pace on plain examples and smoothing at normal pace. Both teach refusal on all examples. This asks if limiting supervision to cases where a field varies helps with a missing combination.
- Train each recipe again using only speech, only writing, only local patches, or only pooled memory. Each replica sees the same draws of underlying phrases and takes 1,600 optimizer steps. The speech-only training uses another rendering for the second member of a pair. The writing-only version repeats the same sentence. The local and memory controls replace the other input with zeros before calibration and training.
- For movement compare the Euclidean length of changes in local features (**Detail**), shared memory slots (**Joint**), and raw observations (**Simple**). Train a separate filter for each of these three comparisons. Each filter is shared between wrist and video. Also include video alone, pixels alone and shuffled wrist targets. Use the same number of updates, 1,000. Test each correction against its uncorrected input.
- Use the last weights for seeds 0, 42 and 3072. No majority vote. Average the three scores, holding each fitted seed fixed in paired comparisons.

## Which examples are missing

Teaching and development contain slow, normal and fast plain motion, plus smooth motion at normal speed. **No slow smooth or fast smooth examples enter the new losses, directions or development selection.** We know these combinations exist. An initial engineering check ran all six schedules along one reach, outside every split, to check that the wrist could follow them. Earlier [TwoRoom research](modifiers.md) included all six commands on a different controller. No models from those language experiments enter this test.

| Partition | Motion | Language |
| --- | --- | --- |
| Teach | 64 four-cube starts × 4 profiles | 1,800 written requests, four eSpeak NG voices |
| Check | 16 more starts × 4 profiles | 80 requests, four other voices |
| New | 128 new starts × 6 profiles | 672 new requests, four more voices |
| Turn | 128 eight-cube starts × 6 profiles, camera rotated and raised | Same 672 requests |
| Previous | No new movements | 70 earlier test requests for context |

The new [phrase families](../../experiments/multimodal/tempo_phrases.py) give 24 sets of three pace requests. Each has four frames, two with smoothing cues at the beginning and two at the end. Plain and smooth counterparts have equal word counts. Each family also has a refusal in each frame. No full normalized phrase or synthetic voice ID appears in teaching. Shared words and templates are intentional. Phrases such as “half speed” are scored as coarse pace categories. This is synthetic English and does not test human speech or exact numerical instructions.

## What the arm actually does

This is a custom test of the simulated OGBench arm, independent of the official cube score. The robot reaches through free space above the table. Each displacement is 115–155 mm with random direction and inclination. Before the reach, position the wrist for 32 commands. Supply one straight goal path with a constant or a parabolic speed profile and 20, 16 or 12 active ticks. Track the points using the shared motor predictor and arm feedback at 20 Hz. Keep the target fixed for the remaining ticks, yielding **29 observations for every profile**. The camera has a fixed pose throughout each recording and receives no goal overlays. The extra background objects and camera change together on Turn.

The six alternative programs are actually executed on identical initial states. The combining experiment uses their recorded outcomes as a lookup for the chosen profile. This is valid for those discrete decisions because the two inputs can affect only the profile index. Reusing an execution across requests adds no independent physical trials. Replay every action, wrist history and image. Also regenerate every action from scratch on one in eight starts. Report end error and RMS change in executed velocity, with rest at both ends. Smoothing is a proxy for steadiness. Peak speed can increase.

## Decision fixed before evaluation

**Primary comparison.** Give Complete a plain slow or fast spoken command. Present a separate silent video of an ordinary or smooth reach at normal speed on Turn. Use the Detail estimate for that video. Add the two continuous positions, subtracting the measured ordinary reference once. Choose the nearest of six proposals. Count success only if the combination is exact, the instruction is accepted and the simulated wrist ends within 5 mm of the separate New goal at the same index. Subtract success with the **same speech and video** and the **same local image features**, omitting only the learned change correction. Development motivated this choice.

Use all 128 pairs of independent starts crossed with all 24 phrase families. Within each cell average four frames, four voices, two paces, both demonstrated styles and three fitted seeds. Resample starts and families independently, retaining all paired results within a cell. Report a 95% percentile interval from 20,000 draws. This interval does not quantify uncertainty over new training seeds, arbitrary speakers or different tasks.

**Secondary comparisons.** Remove the video, reverse which style is shown, replace it with wrist evidence, substitute raw inputs and assign one field to each sensor explicitly. Score direct spoken and written requests, including their refusals, with emphasis on Separate versus Complete for the two missing combinations. Score movement recognition independently of language, including the same new camera with and without correction. These additional comparisons are descriptive.

The phrase layout and the choice of which stream supplies which part of the instruction are given. A deployment would have to discover those roles, segment a continuous demonstration, handle uncertainty and recognize when the command should be rejected.

## Development results

The [training archive](../artifacts/multimodal-tempo.json) includes all 48 fitted readouts, optimizer traces, 256 teaching and 64 development recordings, the text and speech features and the exact synthetic waveform hashes. Add [the shared motor system](../artifacts/multimodal-motor.json) for the frozen weights.

On 64 development recordings, the hand-designed timing moments on the measured wrist coordinates reached 64 correct choices. On video, uncorrected distances between memory slots gave 40, local features 49 and pixels 42. Joint gave 54, 58 and 57 correct choices in seed order, compared with 17, 20 and 21 using shuffled wrist targets. Detail gave 63, 63 and 62. Simple gave 64, 64 and 63. Detail was selected on this small development split. Every learned filter had access to measured wrist travel during training.

On the 80 development requests, averaged over the three fits, Complete reached 67.08% on speech and 67.08% on writing. Speech-only training reached 63.44% on speech and writing-only training reached 72.08% on writing. Separate reached 57.19% on speech and 61.67% on writing. This split includes only the four taught motion categories plus refusals.

## Held-out results

The registered correction improved the combined result from **28.87% to 40.33%**. The paired difference was **+11.46 percentage points** [8.27, 14.87]. This comparison isolates the extra temporal filter on previously unseen requests and reaches. Timing from raw pixels with the same size of learned filter scored 40.36%. There is no evidence here of a lead over that simpler input.

The model got its pace from a spoken request, observed a silent demonstration filmed from the new viewpoint, then selected how to execute a different reach. The demonstrations all used normal speed. Only the execution required combining smoothness with a new pace. In the table below, the first two rows are the primary comparison. Every row uses the same 128 paired starts and 24 phrase families.

| Pace and style evidence | Exact combination and endpoint |
| --- | ---: |
| Voice plus corrected video patches | **40.33%** |
| Same inputs, no correction | 28.87% |
| No demonstration | 20.64% |
| Opposite style demonstrated | 0.88% |
| Desired style supplied exactly | 40.47% |
| Both fields stated in a single utterance | 28.62% |
| Read pace only from speech and style only from video | 41.28% |
| Use corrected pooled video features | 35.48% |
| Use corrected wrist features | 40.13% |
| Use measured wrist positions | 40.43% |
| Use raw pixel changes | 32.29% |
| Correct pixel changes and coordinates with one filter | 40.29% |
| Correct pixel changes with a dedicated filter | 40.36% |

- The gain over dropping the demonstration was 19.70 points [14.64, 24.71]. Swapping smooth and ordinary demonstration inputs almost eliminated correct choices. The two input streams contribute different information by construction.
- The difference from the dedicated pixel correction was −0.02 points [−0.09, 0.04]. Exact style input gained only 0.14 points over the primary system. The spoken message and the rule combining its prediction with a demonstration remain important constraints.
- Giving each sensor one explicit responsibility improved on addition by 0.94 points [0.48, 1.47]. With Separate in place of Complete, assigning fields explicitly reached 48.48%. Replacing the spoken request by writing with the original addition rule reached 50.12%.
- With the original camera providing the demonstration and the new scene receiving the movement, Complete plus Detail achieved 39.72%, compared with 25.93% without correction.

[Per-condition results](scores/tempo/compositions.csv) · [3,072 scene and phrase-family cells](scores/tempo/cells.csv) · [Intervals and all conditions](scores/tempo/summary.json)

## Can language describe both attributes?

Each column for all requests includes the 96 declines. The two missing combinations cover 192 of the 672 phrases. Counts in this table average the three fits and the four speech renderings or one written version. Single-input rows report only the channel used during fitting. Separate and Complete each have their own single-input controls.

| Supervision and input | Speech, all | Speech, missing | Writing, all | Writing, missing |
| --- | ---: | ---: | ---: | ---: |
| Complete | 45.73% | 17.58% | 50.99% | 19.79% |
| Complete, same channel alone | 43.79% | 14.80% | 52.23% | 23.26% |
| Complete, local patches alone | 43.66% | 12.67% | 46.03% | 10.07% |
| Complete, memory alone | 23.07% | 0.69% | 20.98% | 0.69% |
| Separate | 44.12% | **41.06%** | 54.07% | **47.22%** |
| Separate, same channel alone | 45.54% | 44.53% | 53.42% | 55.21% |
| Separate, local patches alone | 46.74% | 38.50% | 52.28% | 46.01% |
| Separate, memory alone | 23.15% | 18.66% | 20.83% | 15.10% |

Teaching the fields separately helped on the withheld combinations by **23.48 points** [19.01, 28.17] for speech and **27.43 points** [21.35, 33.85] for writing. It reduced average spoken performance over all requests. Single-channel training scored higher than the shared readout on both withheld columns for Separate.

Does adding writing help speech? Across all requests, Complete improved by 1.95 points [0.63, 3.25] while Separate lost 1.41 [−2.72, −0.11]. Adding speech changed writing by −1.24 [−3.32, 0.89] for Complete and +0.64 [−1.93, 3.27] for Separate. These are differences in readout training. Both rely on the same multimodal pretraining.

**The refusal behavior is unreliable.** Complete declined 48.70% of spoken requests outside the interface and Separate declined 49.13%. These controls are experimental. They cannot be trusted to stop a physical robot.

[Counts by exact rendering, code and fit](scores/tempo/language.csv) · [All seven categories including previous phrases](scores/tempo/summary.json)

## What movement alone reveals

For each split, 128 starts give 768 executions. Of these, 256 per split are the two missing combinations. These columns count exact recognition of one of six styles from an entire observed movement. Every signal uses the same two directions fitted to measured wrist travel. A style is chosen with no spoken or written cue.

| Measurement | New, all | New, missing | Turn, all | Turn, missing |
| --- | ---: | ---: | ---: | ---: |
| Direct wrist coordinates | 100% | 100% | 100% | 100% |
| Corrected shared wrist memory | 99.52% | 98.57% | 99.31% | 97.92% |
| Corrected local wrist features | 95.23% | 85.68% | 95.57% | 86.72% |
| Video memory | 50.13% | 23.44% | 55.99% | 30.08% |
| Video memory, corrected | 71.79% | 41.80% | 80.69% | 57.68% |
| Video memory, shuffled teacher | 19.18% | 0.78% | 18.92% | 1.30% |
| Local video features | 60.29% | 26.17% | 69.53% | 39.84% |
| Local video features, corrected | 81.29% | 45.31% | 85.24% | 55.73% |
| Pixels and coordinates, shared correction on pixels | 91.97% | 77.08% | 94.10% | 82.42% |
| Pixels with dedicated correction | 97.40% | 92.58% | 98.26% | 94.79% |

For local video features the correction improved missing combinations on Turn by 15.89 points [10.94, 20.83]. Errors concentrate at high speed. For fast smooth in New, 342 of 384 decisions across three fits chose fast plain, and 42 were correct. On Turn the corresponding counts were 314 and 70. These are repeated decisions on 128 physical trajectories per split. On the same fast smooth recordings the wrist positions support perfect recognition. Distortion of the timing estimate depends on sensor and rate.

All 1,536 new reaches finished within 1.36 mm of the supplied target. In all 768 matched comparisons, smoothing reduced RMS change of executed velocity and **increased peak speed**. A steadier reach at equal duration can have a faster middle. All 92,160 held-out simulator commands, including positioning, and 44,544 RGB frames passed replay. Recomputing the controller on 192 held-out reaches matched every command.

[All reaches](scores/tempo/reaches.csv) · [Motion confusion tables](scores/tempo/recognition.csv) · [Held-out traces and predictions](../artifacts/multimodal-tempo-test.json)

## Reproduce the comparison

Use the unified Python environment and the [packing dependencies](../../docs/packing.md). Download the motor model, the fitted readouts and the held-out archive. No rendering or speech synthesis is needed for the first two audits.

```bash
python tools/artifacts.py fetch multimodal-motor multimodal-tempo multimodal-tempo-test
python -m experiments.multimodal.tempo_lock
python -m experiments.multimodal.tempo_report
python -m experiments.multimodal.tempo_forecasts check paired previous check_movement new turn
```

The report checks the registration and action receipts, then regenerates the tables from submitted predictions. The forecasts command repeats readout inference on cached features and compares every output within a small floating-point tolerance. To run the frozen encoder on the recordings again, run both sensor commands below. The last command uses the [same eSpeak NG installation](modifiers.md) and regenerates each request and its features. Exact feature digests can depend on platform. The release features used CPU PyTorch 2.8 on Apple silicon.

```bash
python -m experiments.multimodal.tempo_sensors teach check new turn
python -m experiments.multimodal.tempo_detail teach check new turn
python -m experiments.multimodal.tempo_words teach check paired previous
```

For a full physics audit use the simulator versions in [the protocol](../../experiments/packing/protocol.py) with the EGL renderer. Run `python -m experiments.multimodal.tempo_capture replay teach check new turn --workers 4`. Use `capture` in a separate directory without existing reach files to generate actions. Keep the teaching and development material in place for the two test partitions. New fits belong in a separate research checkout without the original registration and output files. After generating and replaying teaching and development examples, run the two sensor commands with `teach check`, generate `tempo_words teach check`, then fit `tempo_rate` on CPU and `tempo_request --device cuda` with `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Create a new registration with `tempo_lock --seal` before generating any held-out data. A refit can give different weights and has a separate identity.
