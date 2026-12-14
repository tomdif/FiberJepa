# One model for physical and language prediction

**One checkpoint improved on all three registered comparisons at seed 0.** Extra goal practice added 101 successful image goals out of 1,024. On unseen Bridge descriptions, spoken retrieval rose by 5.02 points from a very low base. The correct spoken cue improved forecasts over a swapped one by 1.09%, with weaker evidence on repeat fits. Older human-caption skills declined. The [model card](thirteen.md) links to the weights.

[Three primary comparisons](scores/joint/primary.json) · [Image goals](#can-the-same-weights-reach-the-image) · [Robot descriptions](#robot-descriptions) · [Motion forecasts](#does-hearing-the-right-sentence-change-the-forecast) · [Retention](#what-survived-joint-training) · [Costs](#what-did-the-new-training-cost) · [Reproduce the tables](#reproduce-the-tables)

The next sections preserve the original plan. See the [version before training](https://github.com/tomdif/FiberJepa/blob/baae4d3/benchmarks/multimodal/integration.md).

## What will count as progress?

Use three primary questions. The first two check what joint training adds. The third asks whether the model actually uses the meaning of an instruction. Report all three even if they disagree.

1. Can a robot recording retrieve its spoken description? Compare `fiber13_s0` with `fiber13_written` on [Bridge](narration.md). The primary rank-one comparison uses both new synthetic voices, every eligible test clip with a description absent from training, and the full test gallery with familiar distractors. Also report all recordings, written retrieval and [DROID](droid-words.md) transfer.
2. Can it reach an image goal? Compare the direct proposal in `fiber13_s0` with `fiber13_nogoal` by 50 commands on the 1,024 reserved [joint starts](reach.md). Use slot differences only where practiced. Also test mismatched goals, repeated mean commands and the no-goal control with the same slot input.
3. Does the correct spoken description reduce standardized absolute state error eight samples ahead on **unseen** Bridge instructions? Require the primary model to improve on both the no-cue and swapped-cue conditions. Do not infer a useful command signal from a loss under wrong cues alone.

Use 20,000 paired bootstrap draws of recording sessions for the first and third questions and stratified episode draws within simulator for the second. Use two-sided 95% intervals for each named comparison. These are separate questions with no combined significance claim. Report counts, point estimates and uncertainty. Include repeats for the main fit. Keep previous benchmark partitions for continuity. Those data informed the architecture. The reserved joint starts and Bridge test scores have not guided model selection.

Publish the same checkpoint's original [eleven-source results](protocol.md), [human caption retrieval](spoken.md), [Flickr](flickr.md), [Grabo](grabo.md), [external motion](external.md) and [unfamiliar sensors](outside.md). Use one set of frozen weights, no classifier selection by task and no fine-tuning at evaluation. Identify support examples or train-only calibration where used. Report parameter count, memory, latency, gradient and update diagnostics, individual losses, and costs on older skills. Do not reduce unrelated errors and successes to a single leaderboard score.

## Network

The input and prediction API is unchanged. Camera, spectrogram, UTF-8 and numeric front ends feed 12 shared memory slots. A target type and time specify the question. The existing ordered projection represents any supplied command sequence up to the requested time. The same decoder predicts latent targets and physical changes. There is no source or task ID.

- Keep both the [temporal encoder](temporal.md) and [path summaries](paths.md). On phone development data the original, endpoints, area and temporal fits recognized 26.74%, 25.37%, 28.47% and 31.36% of windows, respectively. They were separate fits. This combination is an experiment. The temporal and path residuals start at zero when inserted in the trained parent.
- Practice [goals at multiple distances](reach.md) using the original inverse query and differences between goal and current slots. Predictions of an action and predictions conditional on an action share the same weights.
- Train the network with the [spoken and written condition](narration.md#development-results). Only the training and measurement procedures know where a sample came from. The synthetic speech is a reading of a description. No person issued those commands to a robot.
- Add the frozen-backbone [conditioned readout](refinement.md) and [adaptive numeric forecast](dynamics.md) after the joint stage. The corrections apply to eligible state and contact forecasts without a goal cue. They leave the latent prediction and inverse action path intact. Thus the comparison of spoken and passive forecasts also reflects whether the corrections apply. Report the same comparisons on the joint model before correction.

| Final stage | Parameters in the primary checkpoint | What changes |
| --- | ---: | --- |
| Twelve sources | 4,436,016 | The previous [caption continuation](continuation.md) |
| Joint training | 4,772,904 | Shared temporal and path summaries, updated encoder and predictor |
| Conditioned readout | 4,878,456 | One shared correction to numeric outputs |
| **Released candidate** | **4,998,714** | Shared dynamic prior and learned mixing weights |

This is one saved network. It includes modality-specific input transforms and a numeric decoding path. The optional [sensor-consistency check](relations.md) belongs to a different parent and is excluded.

[Tested interruption and restart](recovery.md) · [Starting checkpoint](continuation.md)

## Fixed fits

| Final name | Seed | Robot descriptions | Additional image goals | Temporal and path additions |
| --- | ---: | --- | --- | --- |
| `fiber13_s0` | 0 | Speech and writing | Yes | Yes |
| `fiber13_s42` | 42 | Speech and writing | Yes | Yes |
| `fiber13_s3072` | 3,072 | Speech and writing | Yes | Yes |
| `fiber13_base` | 0 | Speech and writing | Yes | No |
| `fiber13_replay` | 0 | No Bridge clips | Yes | Yes |
| `fiber13_nogoal` | 0 | Speech and writing | No | Yes |
| `fiber13_written` | 0 | Writing only | Yes | Yes |

Start from the last `shared12_s` checkpoint for each seed. Use every final update, with no early stopping or best-step search. The label `fiber13_replay` identifies the matched comparison. It uses twelve training sources, with Bridge calibration supplied at evaluation and no Bridge samples for fitting. Each joint stage is named `integrated_` followed by the same suffix as the final model.

Run 15,600 AdamW updates at peak rate 0.00015 with BF16 forward passes and FP32 parameters. Each update uses 128 examples from earlier sources. Alternate 256 human-caption examples with 128 goal examples where enabled. Add 64 Bridge clips on each update where enabled. The same seed gives matching sampling schedules for each active objective. Extra supervision adds work. Comparisons with a missing objective hold the numbers of the other examples fixed.

Merge gradients in that order, project an opposing incoming gradient away from the accumulated one and clip the combined gradient. Record the cosine before projection and the norm before clipping. A measured conflict does not imply that the optimizer would damage a skill. Recheck every schedule, parent digest, calibration and final parameter count.

Use the fixed conditioned correction after joint training. Take 32,768 training windows per original numeric source and train for 12,288 steps. Also keep its local-only control. For adaptive mixing take 16,384 examples per source and 6,144 updates. Include synthetic traces and passive training prefixes from Bridge where that source is part of the fit. Keep the earlier synthetic dynamics prior fixed.

[Joint training](../../experiments/multimodal/integrate.py) · [Clip supervision](../../experiments/multimodal/bridge_objective.py) · [Goal practice](../../experiments/multimodal/goal_learning.py) · [Correction](../../experiments/multimodal/refine.py) · [Adaptive mixing](../../experiments/multimodal/adapt_fit.py)

```bash
python -m experiments.multimodal.integrate models/multimodal/shared12_s0.pt \
  --name integrated_s0 --sha256 "$PARENT_SHA" --steps 15600 --seed 0 \
  --lr 0.00015 --mode plain --paths area --temporal --goals slots \
  --pairing spoken_future
python -m experiments.multimodal.refine models/multimodal/integrated_s0.pt \
  --name correction13_s0
python -m experiments.multimodal.adapt_fit models/multimodal/correction13_s0_latent.pt \
  --name fiber13_s0 --sha256 "$CORRECTION_SHA" --statistics "$PRIOR_SHA"
```

## Scoring the joint study

[Analysis driver](../../experiments/multimodal/integration_report.py) · [Protocol checks](../../tests/test_integration_report.py) · [Initial plan](https://github.com/tomdif/FiberJepa/blob/baae4d3/benchmarks/multimodal/integration.md)

The study uses the same direct inverse query on all four simulated systems. Use slot differences for fits that practiced them. Model and control choices were set before scoring. The primary comparison includes the effect of the training objective **and** use of the learned slot differences. Querying both systems both ways measures the sensitivity to that choice.

| Joint cohort | Primary direct input | Additional controls |
| --- | --- | --- |
| `fiber13_s0` | Goal embedding and slot differences | Embedding alone, repeated mean command, swapped goal, cycle, hold |
| `fiber13_nogoal` | Goal embedding | Also supply the slot differences |
| Repeats, `base`, `written`, `replay` | Goal embedding and slot differences | Direct only |
| Twelve-source parent | Goal embedding | Direct only |

This adds up to 14 policies on each of 1,024 reserved simulator starts. Replay every recorded action in the simulator. Use the recorded first success by 50 commands for the primary comparison. Treat shorter horizons and individual systems as secondary. The two no-goal queries can help separate the benefit of practice from that of receiving more information.

Use all seven final fits, the initial caption model and the uncorrected `integrated_s0` for the [Bridge and DROID language panels](narration.md). Each system sees the same query and gallery membership. The two synthetic voices for each query stay together in the resampling. For the primary motion test a negative change favors speech. Keep a comparison with the wrong description and another with no description. In DROID, distinguish the entire gallery from clips without **any** correct caption seen in Bridge training.

Additional checks include [single-input object recognition](teaching.md), [joint and separate calls](batching.md#every-subset-in-one-call), [competing voices](association.md), [other speakers](grabo.md), [unfamiliar sensors](outside.md) and retention of earlier skills. These are separate checks and do not alter the three primary criteria.

## Robot descriptions

**A robot demonstration retrieved its spoken description 5.12% of the time on new wording**, versus 0.10% with the matched writing-only fit. The gain was **5.02 percentage points** [3.75, 6.44]. Both fits saw the same descriptions as text during training. The spoken fit also learned from synthetic readings. On the separate written task that additional practice improved top-one retrieval by **2.07 points** [0.33, 3.92].

These are recordings from BridgeData. Of 1,769 test demonstrations, 967 in 60 sessions had descriptions absent from training. All 1,155 distinct descriptions stay in the gallery. We average credits from two withheld synthetic voices. The whole recording is visible in this task. The next section uses only a prefix.

| Training | Spoken, all | Spoken, familiar | Spoken, new | Written, all | Written, new |
| --- | ---: | ---: | ---: | ---: | ---: |
| Twelve-source parent | 0.03% | 0.00% | 0.05% | 0.11% | 0.10% |
| Add writing only | 0.71% | 1.43% | 0.10% | 23.69% | 3.72% |
| **Joint, seed 0** | **22.98%** | 44.51% | **5.12%** | 25.16% | 5.79% |
| Joint, seed 42 | 24.76% | 49.19% | 4.50% | 26.00% | 4.86% |
| Joint, seed 3072 | 25.21% | 47.69% | 6.57% | 25.61% | 5.38% |

**Transfer to a new robot and camera setup was weak.** On [DROID](droid-words.md) the main fit ranked a matching spoken sentence first on just 1.06% of 284 clips with 752 candidates. Uniform choice gives 0.37% with the available labels. Written retrieval was 0.35%. Excluding clips with any Bridge training sentence left 271 clips at 1.11% spoken and 0.37% written. The model could match 45.21% of DROID's synthetic readings to their text. Recognizing a sentence and linking it to the correct recording are different skills.

[Bridge speech](scores/joint/narration/bridge_test.csv) · [Paired intervals](scores/joint/narration/bridge_test.json) · [Written and reversed clips](scores/joint/written/test.csv) · [DROID speech](scores/joint/narration/droid_test.csv) · [DROID view controls](scores/joint/droid/test.csv)

## Does hearing the right sentence change the forecast?

**Yes under the registered comparison, with an important qualification.** Take the 967 new-description clips. Hide the last eight samples (1.6 seconds) of every observed sensor. Predict the final arm and gripper state. The metric is mean absolute error in training standard deviations. Both synthetic voices contribute equally.

| Model | No cue | Correct speech | Swapped speech | Correct minus swapped, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| **Joint, seed 0** | 0.305554 | **0.283846** | 0.286969 | −0.005846 to −0.000745 |
| Joint, seed 42 | 0.300347 | 0.278469 | 0.279177 | −0.002617 to +0.001151 |
| Joint, seed 3072 | 0.301769 | 0.286127 | 0.286594 | −0.002601 to +0.001565 |
| Seed 0 before numeric correction | **0.281352** | 0.283846 | 0.286969 | −0.005846 to −0.000745 |
| No Bridge speech training | 0.303807 | 0.285036 | 0.287292 | −0.004107 to −0.000312 |

For the registered main fit the reductions were 0.021708 [0.016760, 0.027049] relative to silence and 0.003123 [0.000745, 0.005846] relative to the wrong sentence. These are 7.10% and 1.09% reductions. The two repeat fits also improved on silence, while their intervals for replacing the wrong sentence include zero.

The correction layers only change predictions without a goal. They **hurt** the passive forecast on these clips. Before correction, the change relative to silence from supplying a spoken cue was +0.002494 [−0.000062, +0.005064]. Even swapped speech can appear helpful when supplying any cue bypasses a weaker output path. A [separately fitted diagnostic](cue-probe.md#held-out-results) found a much smaller 0.20% effect against its own passive forecast. These are observational forecasts of demonstrations. No human issued commands to a robot in this experiment.

## What survived joint training?

Use the same final weights across every row in the last column. Previous studies used these partitions and informed the design. They measure retention and regressions. The [test specification](protocol.md) and the [earlier results](results.md) define units and sampling. Counts of decisions can include the same speaker or scene more than once.

| Test | Eleven sources | Twelve sources | Thirteen sources |
| --- | ---: | ---: | ---: |
| Spoken path selection, 1,024 decisions | 1,006 | 1,006 | **1,011** |
| Isolated speech, 11,005 recordings | 10,294 | 10,458 | 10,481 |
| LIBERO, 640 familiar windows | 611 | 608 | 613 |
| LIBERO, 1,288 unfamiliar windows, full gallery | 24 | 35 | 41 |
| SoundAct translation, sound present / muted, cm | 3.58 / 4.44 | 3.23 / 3.96 | **2.82 / 3.50** |
| CRIA translation, mm | 6.88 | 6.33 | 4.06 |
| DROID translation, cm | 6.55 | 6.43 | 6.26 |
| Matched motor order on the sliding task | 74.40% | 74.79% | 74.72% |
| WISDM phone activity | 17.25% | 17.25% | 20.17% |

* **A useful second sensor.** With synchronized stereo sound the model reduced wrist position error in **all 32 SoundAct recordings**. The mean reduction was 6.85 mm [5.99, 7.72]. Substituting the wrong recording gave 4.02 cm, shifting sound in time 5.66 cm and exchanging the microphones 5.18 cm. Removing vision gave 2.99 cm. These are recorded sounds of the physical event, distinct from the synthetic readings in Bridge.
* **An order-sensitive decision.** Using just the average command dropped spoken path selection from 1,011 to 744. Removing the camera gave 754 and the wrong camera gave 502. Omitting speech gave 510 and supplying the opposite instruction gave five. Typed commands solved every decision. This is a four-word simulation with eight candidate paths. No instruction-generation system is involved.
* **Other fits can fail differently.** The two repeat fits recognized only eight and one of the 1,288 unfamiliar LIBERO examples in the full gallery. All three had over 95% on familiar demonstrations. The primary fit's 41 is an especially poor predictor of stability across training seeds.

[Main records](scores/fiber13_s0.json) · [Every control](scores/integration.csv) · [Across seeds](scores/integration_seeds.json) · [Paired with the parent](scores/paired/fiber13_s0_vs_shared12_s0.json)

## What did the new training cost?

On ordinary **human** captions the new model lost ground. Matching a spoken sentence to written alternatives fell by 7.98 points [−8.52, −7.44] on SpokenCOCO and 6.70 [−7.92, −5.50] on Flickr8k. On SpokenCOCO the matched rehearsal control without robot descriptions retained 71.24%. Robot descriptions as writing alone gave 63.44%. The loss of exact wording already occurs without synthetic speech.

| Top-one retrieval | SpokenCOCO parent | Joint | Flickr8k parent | Joint |
| --- | ---: | ---: | ---: | ---: |
| Speech → text | 70.98% | 63.00% | 74.24% | 67.54% |
| Speech and photo → text | 74.22% | 64.55% | 76.26% | 68.58% |
| Text → speech | 70.96% | 63.53% | 73.64% | 67.24% |
| Speech → photo | 0.80% | 0.75% | 1.30% | 1.10% |
| Text → photo | 1.41% | 1.40% | 2.30% | 1.62% |

The galleries contain 25,035 caption recordings for 5,000 photographs and 5,000 recordings for 1,000 photographs, respectively. A photo made wording easier to recover, but speech did little to identify the right photograph. On an independent [object probe](teaching.md#held-out-object-probe) using fitted linear readouts of frozen memory, the joint photo score was 27.79% mean average precision versus 28.59% for the twelve-source parent.

[SpokenCOCO](scores/joint/captions/val.csv) · [Paired intervals](scores/joint/captions/val.json) · [Flickr8k](scores/joint/captions/flickr.csv) · [Flickr8k intervals](scores/joint/captions/flickr.json) · [Two competing voices](scores/association/integration_flickr.json) · [Object probes](scores/objects/integration.csv)

## Other sensors and speakers

[Commands and supports](scores/joint/navigation/commands.csv) · [MotionSense](scores/external_integration.json) · [Fourteen sensor series](scores/joint/sensors/forecast.csv)

* For [Grabo](grabo.md), Dutch command identification among 24 options scored 13.54% with Dutch templates. A linear readout fitted to predicted text from five other speakers' labeled recordings scored 44.10%. On unseen combinations of command attributes it gave 20.83% with all 24 alternatives. The English speaker scored 10.07% with English templates. These are identities, without robot execution.
* On [MotionSense](external.md), the model identified activities at 79.24% with five choices and 54.41% with 18. A linear classifier trained on WISDM gave 88.26% and 69.34%. This panel covers 24 participants.
* With [unfamiliar instruments](outside.md), the frozen eight-step normalized errors for home, power and air were 0.362, 0.913 and 0.789. They improved on repeating the last reading (0.382, 1.065 and 0.906). Fitting linear prediction on the early part of each series did better at 0.347, 0.826 and 0.733. All forecasts used early observations for scaling.

## Training diagnostics

The three complete joint runs had 15,600 finite updates each. For the primary fit, incoming goals opposed the preceding gradient on 2,949 of 7,800 goal updates, captions on 3,068 of 7,800 and demonstration clips on 5,502 of 15,600. We projected the incoming gradient in these cases. The measured final gradient norm was at most 1.000001 after clipping. Across the three fits the 99th percentile of sampled update size divided by parameter norm was at most 0.041%. The [frozen training registry](frozen/integration.json) includes the objective summaries and model hashes for **all 28 stages**. Finite training does not ensure consistent transfer.

* [One checkpoint, 19 MB archive](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-thirteen.zip) · [Model and training log checksums](../artifacts/multimodal-thirteen.json)
* [Earlier stages, repeat fits and controls](../artifacts/multimodal-integration.json) · [Original eleven-source measurements](../artifacts/multimodal-joint-tests.json)
* [Robot descriptions and forecasts](../artifacts/multimodal-joint-language.json) · [Human caption outcomes](../artifacts/multimodal-joint-captions.json) · [Other devices and speakers](../artifacts/multimodal-joint-transfer.json)

## Can the same weights reach the image?

**758 of 1,024** goals were reached within 50 commands (74.02%). The matched comparison without extra goal practice reached 657 (64.16%). The gain was **9.86 percentage points** [7.13, 12.60]. There were 163 new successes and 62 lost successes. A repeat with each of two independent training seeds gave 749 and 747. Every one of the 14,336 command streams reproduced its first hit or timeout in an independent simulator replay.

The four simulators each contribute 256 episodes held back in the [earlier registration](reach.md#what-gets-held-out). A goal is an image 25 recorded commands into the future. At each call the controller receives the latest picture, target picture and number of actuator channels. It executes four commands before looking again. The simulator alone sees the grading coordinates.

| Fit and rule | PushT | TwoRoom | Reacher | Cube | By 8 | By 15 | By 25 | By 50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Joint, direct** | 61 | 255 | 212 | 230 | 228 | 383 | 627 | **758** |
| Same, compact cue only | 51 | 243 | 186 | 199 | 263 | 473 | 619 | 679 |
| Same, repeat mean | 64 | 254 | 214 | 230 | 210 | 355 | 622 | 762 |
| Same, wrong goal | 10 | 105 | 12 | 115 | 169 | 213 | 236 | 242 |
| Same, combined search | 51 | 248 | 154 | 217 | 297 | 480 | 604 | 670 |
| Zero actions | 1 | 23 | 4 | 122 | 143 | 143 | 146 | 150 |
| No extra goals, direct | 55 | 236 | 186 | 180 | 309 | 521 | 619 | **657** |
| No extra goals, add slots at test | 24 | 171 | 27 | 178 | 188 | 249 | 328 | 400 |
| Joint, seed 42 | 70 | 252 | 212 | 215 | 220 | 382 | 627 | 749 |
| Joint, seed 3072 | 70 | 253 | 202 | 222 | 218 | 373 | 609 | 747 |
| Without temporal and path additions | 63 | 255 | 203 | 226 | 226 | 379 | 625 | 747 |
| Without Bridge practice | 64 | 254 | 201 | 229 | 225 | 382 | 638 | 748 |
| Bridge writing only | 72 | 255 | 204 | 223 | 223 | 383 | 638 | 754 |
| Twelve-source parent | 49 | 240 | 174 | 177 | 297 | 510 | 610 | 640 |

**What changed?** With the same goal-trained network, supplying differences between current and goal memory slots added 7.71 points [5.27, 10.16]. Presenting an unrelated picture lost 50.39 [47.56, 53.22]. Supplying slot differences without practicing them yielded only 400 successes. The primary contrast changes both training and how the goal enters the query.

**What did the path contribute?** Repeating the proposal's mean gave four more successes than the detailed proposal. The difference for detailed minus mean was −0.39 points [−2.05, 1.27]. The data support the goal query, with no clear advantage for detailed timing here. By command 15 the no-goal-training control was ahead by 138 cases. Counting failures as 50 gives 24.35 commands for the joint fit and 24.47 for the comparison. PushT remains hard and almost half of Cube starts already pass with zero actions.

[All paired estimates](goals/reach_joint.json) · [Every command and verification receipt](../artifacts/multimodal-joint-action.json) · [Primary outcomes tied to one file digest](scores/joint/primary.json)

## Reproduce the tables

The first command below downloads only the action logs. The action report checks all 112 files against the code and the original start and weight registries without loading a simulator. The remaining bundles also support the caption, transfer, robot language and older prediction comparisons. They include the earlier controls and are much larger. The [input data](data.md) are needed separately to train again. The weights alone suffice for [local inference](json.md).

```bash
python tools/artifacts.py fetch multimodal-joint-action
python -m experiments.multimodal.integration_report action
python tools/artifacts.py fetch \
  multimodal multimodal-shared multimodal-scale multimodal-controls \
  multimodal-twelve multimodal-continual multimodal-spoken multimodal-flickr \
  multimodal-objects multimodal-caption-scale multimodal-development multimodal-interventions \
  multimodal-adaptive multimodal-grabo multimodal-outside multimodal-external \
  multimodal-droid-words multimodal-association multimodal-association-preview multimodal-thirteen \
  multimodal-integration multimodal-joint-tests multimodal-joint-language multimodal-joint-captions \
  multimodal-joint-transfer
python -m experiments.multimodal.tables integration
python -m experiments.multimodal.integration_report all
```
