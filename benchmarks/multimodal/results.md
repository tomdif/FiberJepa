# What did one shared predictor learn?

**One 4,436,016-parameter checkpoint chose the right path for 1,006 of 1,024 spoken decisions, recognized 10,294 of 11,005 isolated words, and used microphone history to improve arm-motion forecasts in 30 of 32 recordings.** It struggled to recognize new instructions among familiar alternatives. Specialist linear fits won several physical forecasting tasks and the phone activity test.

[Changing a direction inside the predictor](geometry.md) · [Run this checkpoint](README.md#run-the-released-checkpoint) · [Registered questions](protocol.md) · [Frozen weights and training traces](frozen/shared.json) · [All primary scores](scores/unified_s0.json) · [Three seeds and control](scores/shared.csv) · [Ranges](scores/shared_seeds.json) · [Paired comparisons](scores/paired) · [Data](data.md)

Every primary number on this page uses the final `unified_s0`. Comparison rows identify the other fits. The model uses shared weights, stream-specific input layers and calibration supplied by the measurement source. Training uses labeled pairs and physical targets as well as latent prediction. No benchmark name, per-task checkpoint, task classifier, ensemble or adaptation enters inference. These are internal tests on held-out recordings and simulated interventions. Some tasks use public data with our own inputs, splits or evaluation rules. None measures deployment on a robot.

## Does the choice actually depend on all three inputs?

[Download the interactive replay](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-listen.html) · [How to inspect a decision and verify the file](voice.md#replay-every-decision)

Each group pairs two real recordings of opposite directions with two versions of a simulated room. The door moves. The eight available motor programs stay fixed. For a successful crossing the chosen curve must change with the camera image, even though both curves have the same command total. We score the simulated final position. The four direction words also occur in training. The [design](voice.md) describes the additional simulation practice and the construction of the language cues.

| Input or model | All decisions / 1,024 | Crossings / 512 | Both crossings / 256 | All four decisions / 256 |
| --- | ---: | ---: | ---: | ---: |
| **Spoken cue, image and ordered commands** | **1,006** | **507** | **253** | **246** |
| Written direction | 1,024 | 512 | 256 | 256 |
| Hide image | 747 | 251 | 0 | 0 |
| Show the other door | 499 | 0 | 0 | 0 |
| Remove spoken cue | 512 | 512 | 256 | 0 |
| Use the opposite recording | 7 | 6 | 1 | 0 |
| Remove nonconstant command coefficients | 740 | 241 | 0 | 0 |
| Decode a word before selecting a path | 996 | 505 | 252 | 241 |
| Separately train with command means only | 746 | 248 | 0 | 0 |

The no-speech control always sought a crossing. Counting crossings alone would give it a perfect score. Requiring both directions reveals the failure. The 512 utterances came from 216 speakers. The primary model chose the right word from 35 on 480 clips. Of the 18 wrong decisions, 14 occurred on clips where that separate recognition test failed. Correct word classification was neither necessary nor sufficient for a successful move.

Compared with the matched mean-only fit, keeping command order added **25.39 percentage points**. The 95% paired interval was +24.51 to +26.27 across room groups or +22.99 to +27.75 across speakers. After restricting to the first instance of each of the 233 distinct starting points absent from development, the primary model solved **920/932**, the mean-only model **681/932**. The full sample and sensitivity set use the same fits. These comparisons test the value of keeping information about the path. They cannot distinguish different encodings that retain the whole path.

The [comparison with other ordered inputs](order.md) is complete. Ordinary chronological commands gave 1,005 correct spoken decisions. Adding signed area gave 1,011. The primary had better CRIA translation accuracy than the two chronological versions, while chronological input with area won on cart ordering at the original friction.

## What happens with an image goal?

In a [follow-up with the same architecture](practice.md#what-happened), adding goals at several distances reduced closed-loop success under the registered rule, from **167 to 143 of 256** starts. Using the learned action proposal directly gave 212 with the same new weights. Repeating its mean gave 207. These comparisons used only current and goal images, a fresh view every four commands and a limit of 50. They concern a separate continuation of the eleven-source model.

In [a registered replication on fresh episodes](reach.md#replication-results), the direct proposal solved **778/1,024** by command 50, compared with 647 after rehearsal alone and 245 with the wrong goal. The repeated mean solved 768. Training with short goals helped earlier in each attempt.

## Does order matter outside the room?

The [sliding experiment](data.md#observation-rules) has no image input. Two control sequences have the same sum, multiset and final command. The moving pad returns to the same position. Friction can leave the cart in different places. The model predicts which command order moves it farther. A tied ordering earns half credit.

| Physical split | Pairs | Correct order | Mean-only fit | Difference in points, 95% paired interval | Cart position RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test | 4,096 | 74.40% | 50.00% | +24.40 [23.07, 25.73] | 10.72 mm |
| New surfaces | 4,096 | 70.76% | 50.00% | +20.76 [19.36, 22.14] | 15.04 mm |

The result still leaves substantial error on both splits. The 50% control lacks the information needed for this comparison by construction.

## Which sounds help predict motion?

On SoundAct the same weights predict an arm position 1.6 seconds ahead. For the main sound comparison we used all 3,150 valid windows. First average inside each of the 32 held-out demonstrations. Then give each demonstration equal weight. Smaller errors are better.

| Context | Mean position error | Recordings with lower error under full context |
| --- | ---: | ---: |
| **Full context** | **3.58 cm** | |
| Mute both microphones | 4.44 cm | 30 |
| Keep the energy spectrum only | 4.51 cm | 30 |
| Other recording from the same task | 5.02 cm | 27 |
| Shift audio in the same recording | 6.36 cm | 32 |
| Reverse the microphones | 5.75 cm | 32 |
| Remove the camera | 3.70 cm | 17 |
| Arm measurements only | 5.07 cm | 32 |
| Repeat the current position | 7.98 cm | 32 |
| Continue at the measured velocity | 6.69 cm | 32 |

Muting increased error by **0.86 cm** [0.75, 0.96]. The shifted signal can include future sound and serves only as a mismatch check. On the nearly stationary first five origins, repeating the current position was better at **0.28 cm** versus **1.05 cm**. These recordings do not establish that a microphone will help on a different machine.

An [optional consistency check](agreement.md#results) uses the same predictor to compare the camera, microphones and arm measurements. On shifted sound, rejecting suspect audio reduced error from 6.36 to 4.67 cm. Intact sound changed from 3.58 to 3.59 cm. This check adds 5,633 fitted parameters. Its high false-alarm rate on DROID limits its use across sensors. A [larger shared readout](relations.md#results) improved the nine-source mean from 67.51% to 84.23%, yet scored just 34.03% on additional clips from DROID scenes outside training.

## Where do simpler motion predictors win?

All rows use the same eight-sample horizon in each source's own clock. Translation error is the mean Euclidean distance in centimeters. This table uses four prespecified origins per episode, so its SoundAct estimate differs from the all-window result. Separate ridge fits use training measurements for each source and horizon. On DROID and SoundAct no future command is supplied. CRIA includes both a known program of logged setpoints and a passive version which withholds them.

| Source | Episodes | Fiber | Separate regression | Hold the last position |
| --- | ---: | ---: | ---: | ---: |
| DROID | 356 | 6.55 | **6.22** | 8.45 |
| SoundAct | 32 | **3.70** | 5.34 | 8.67 |
| CRIA, known program | 260 | 0.688 | **0.374** | 0.924 |
| CRIA, passive | 260 | 0.916 | **0.418** | 0.924 |
| CRIA, five new tasks, known program | 782 | 0.752 | **0.405** | 0.933 |
| CRIA, five new tasks, passive | 782 | 0.947 | **0.442** | 0.933 |

Simply copying the requested setpoint gave 4.10 cm on the original CRIA test. Removing measured force changed the full model's error from 0.688 to 0.682 cm. The interval for full minus hidden was −0.006 to +0.019 cm. Measured force did not demonstrate a benefit here. Normalized eight-step force and torque error rose from 0.440 to 0.623 on the new tasks. A [separate readout study](refinement.md) reduced the eleven-source CRIA error to **0.416 cm** and the per-episode SoundAct error to **2.95 cm**. The underlying encoder was frozen.

### Other physical targets

The following errors use each source's own training scale. Smaller is better within a row. On PushT the numerical target is the pusher, which has particularly simple dynamics. These measures say nothing about a controller reaching a goal. The [five-skill visual experiment](../shared/silhouettes/results.md) uses different checkpoints.

| Eight-step state RMSE | Fiber | Regression | Hold |
| --- | ---: | ---: | ---: |
| PushT | 0.097 | **0.0013** | 0.972 |
| TwoRoom | **0.094** | 0.118 | 0.405 |
| Reacher | **0.117** | 0.286 | 0.867 |
| Cube | **0.429** | 0.467 | 0.881 |
| LIBERO | **0.099** | 0.136 | 0.342 |
| DROID | 0.372 | **0.362** | 0.443 |
| Sliding pad | **0.371** | 0.547 | 1.333 |
| SoundAct | **0.409** | 0.586 | 0.847 |
| CRIA | 0.085 | **0.047** | 0.124 |

### Can the predicted embedding identify the target?

We independently encode candidate observations and rank them by similarity to the predicted embedding. On SoundAct the model identified the correct future state in **96.1%** of 32-episode galleries versus 67.2% for copying the latest state embedding. Among four times inside one episode the scores were **83.6%** and 53.1%. On DROID those same within-episode scores were only **45.6%** and 33.2%. On CRIA both were high at **90.3%** and 89.4%. Recognizing a recording can be easier than predicting motion.

The [full report](scores/unified_s0.json) separates direct matching, prediction, time-within-recording retrieval, missing sensors, inverse goals and future inputs used only as targets. Look under `results → test → panel → <source> → embedding`. The prediction panels also include errors at 1, 4 and 8 samples, ranks and per-class or per-task breakdowns.

## Language and motion transfer

| Question | Primary result | Comparison |
| --- | ---: | --- |
| Which isolated word, out of 35? | 93.54% | 10,294 / 11,005 clips from 250 test speakers |
| Which familiar LIBERO description, out of 32? | 95.47% | 611 / 640 windows |
| Which new description, out of 8? | 40.22% | 518 / 1,288 windows |
| Same new tasks, with all 40 descriptions | **1.86%** | 24 / 1,288 windows |
| Phone activity, 18 choices | 17.25% | 26.62% for a separate feature classifier |
| Watch activity, 18 choices | 16.42% | 24.63% for the same phone-trained classifier |
| [Different phone study](external.md), 5 shared activities | 79.38% | 88.26% for the classifier |

The LIBERO results measure description retrieval from recorded observations. They do not measure executing an instruction. Enlarging the list exposed a strong bias toward familiar language. Some of the new descriptions received no correct choice at all. The watch was unseen in training. All phone and watch estimates give each of the same nine held-out people equal weight. We use CPU predictions for that comparison. Two of 644 phone windows changed activity choice between devices for the primary fit.

At 50, 200 and 400 ms, normalized phone motion errors were 0.742, 1.050 and 0.931. The phone autoregression gave 0.762, 1.049 and 0.933. On the watch, Fiber gave 0.934, 1.292 and 1.333 versus 0.971, 1.245 and 1.332. Matching an activity name and predicting the next measurements are different tests.

## How reproducible are the results?

Three separate Small models completed 26,624 updates each. All losses, measured gradient norms and final weights were finite. The global norm limit of 1 was active at every step. The median pre-clipping norm was 3.91, 4.03 and 3.95. The 99th percentile of sampled parameter changes relative to the weight norm stayed below 0.096% for all three. The [training records](training/README.md) connect these measurements to time, memory and the representation at the end of training. The [clipping controls](limits.md) completed without numerical failure even with the bound inactive. Removing clipping reduced sliding error and increased arm error with commands available.

| Metric | Seed 0 | Seed 42 | Seed 3072 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Spoken path, % | 98.24 | 98.54 | 98.24 | 98.34 |
| Speech Commands, % | 93.54 | 93.28 | 93.24 | 93.35 |
| Cart order, % | 74.40 | 73.67 | 74.50 | 74.19 |
| New descriptions out of 40, % | 1.86 | 5.82 | 2.72 | 3.47 |
| Phone activity, % | 17.25 | 18.46 | 16.59 | 17.44 |
| SoundAct, cm per episode | 3.58 | 3.60 | 3.49 | 3.56 |
| CRIA with commands, cm | 0.688 | 0.691 | 0.713 | 0.697 |

Centering the eight-step state prediction embeddings and computing the exponential entropy of their variance spectrum gave effective ranks from 8.59 to 16.14 across the primary test panels. Each vector has 128 coordinates. The network uses multiple directions with a concentrated spectrum. Neither rank nor numerical stability guarantees transfer.

### Does adding a source damage older skills?

The [ten-source Small checkpoint](scores/joint_small.json) preceded the addition of phone data. The eleven-source model gained **13.23 points** [7.36, 19.31] in phone recognition. Its spoken path change was −0.59 points [−1.46, +0.20]. Its SoundAct error increased by 0.167 cm [0.031, 0.313]. Each model saw 1,024 cycles, with different total steps, data order and storage. This comparison concerns the whole training change. See the [paired results](scores/paired/unified_s0_vs_joint_small.json).

### What does model size change?

On ten sources Small improved on Micro in speech and sound-conditioned motion. Base improved on Small for CRIA with a known program but lost ground on passive CRIA. These models received the same number of updates. Learning rate and hardware vary. The [second size study](scale.md) matches the eleven-source exposure and seed on one A100.

| Ten-source fit | Parameters | Speech | Spoken path | Cart order | SoundAct, cm | CRIA, cm | Passive CRIA, cm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Micro | 1,035,048 | 90.30% | 94.82% | 73.99% | 4.37 | 0.758 | 1.163 |
| Small | 4,436,016 | 93.68% | 98.83% | 74.38% | 3.42 | 0.702 | 0.892 |
| Base | 17,086,608 | 93.94% | 98.54% | 74.38% | 3.34 | 0.637 | 0.991 |
| Small with command means | 4,436,016 | 93.38% | 73.44% | 50.00% | 3.54 | 0.713 | 0.906 |

The [time-series follow-up](temporal.md) improves activity recognition across the three training seeds on WISDM phones, WISDM watches and the separate MotionSense population. The dedicated feature classifier still has the higher mean accuracy. The scores above remain those of the original models. The [observation path experiment](paths.md#results) also summarized sensor histories, but its primary comparison was inconclusive.

The [shared sensor readout](dynamics.md) kept the earlier retrieval scores intact. It improved short-horizon watch forecasting on all nine held-out participants. Its eight-step phone error was higher than that of its immediate parent.

In a [development study on a thirteenth source](bridge.md), the first joint fit found the recorded instruction for 367 of 1,314 real-arm demonstrations among 786 choices. The same fit found 42 of 711 demonstrations with new sentences. A second objective improved state forecasting without resolving the effect of the instruction itself.

On [unseen sensors](outside.md), the original model was poor. The revised model beat repeating the current measurement on all three collections at eight steps. Regression trained on the early history still performed better. Adding the new predictions to that regression yielded a small further gain.

## What happens without contrastive negatives?

The [sphere experiment](sphere.md#results) replaced paired contrast with a distributional penalty. All runs finished. Word recognition fell by roughly 20 percentage points and effective rank also fell. A [separate memory test](gallery-memory.md) kept every paired comparison while reducing activation storage.

## Will a larger model help?

The [four-size study](scale.md#results) held the training examples and seed fixed. Increasing the network from 4.44M to 56.33M parameters improved isolated word recognition by 1.08 points and reduced SoundAct arm error by 2.19 mm. Accuracy fell by 20.81 points when selecting among eight new LIBERO descriptions. All four runs finished. [Peak training allocation, parameter changes and inference time](scale.md#stability-and-cost) are reported together.

## Verify the evidence

[Ten-source scores](scores/size.csv) · [Eleven-source scores](scores/shared.csv) · [All comparisons](scores/paired) · [Ten-source archive](../artifacts/multimodal-size.json) · [Eleven-source archive](../artifacts/multimodal-shared.json) · [Controls](../artifacts/multimodal-controls.json) · [Timing protocol](timing.md)

Use the same repository revision as the reports. The first three earlier archives provide the demo, the development regression outputs and the WISDM linear fit. The following commands download the trained weights, training logs, simulated test geometry, per-window predictions and comparison records. They require no source video or audio.

```bash
python tools/artifacts.py fetch multimodal multimodal-development multimodal-interventions
python tools/artifacts.py fetch multimodal-controls multimodal-size multimodal-shared
python -m experiments.multimodal.tables size
python -m experiments.multimodal.tables shared
```

The [analysis](../../experiments/multimodal/tables.py) verifies model and data digests, schedules, per-step training traces, room construction, labels and outcome accounting. [Paired intervals](../../experiments/multimodal/contrasts.py) resample the same people, room groups, speakers, episodes or intervention pairs 20,000 times. Intervals are descriptive and unadjusted for multiple comparisons. Repeated fits share the evaluation data. Results are conditional on these recordings, fits and generators. The [study plan](protocol.md) distinguishes initial development, confirmatory questions and added controls.
