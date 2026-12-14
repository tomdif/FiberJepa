# Can an instruction change how a move is made?

[Study plan](#design) · [Separation of responsibilities](#what-this-can-establish) · [Previous voice experiment](voice.md) · [Starting weights](continuation.md)

“Go slower” and “hurry up” should change the pace of a move without sending the robot to a different place. “Be steady, but not too slow” should make the motion smoother at a useful pace. We test these requests on a simulated point agent crossing a room. This is a new experiment, separate from the thirteen-source comparison.

[Reserved results](#reserved-results) · [Use a voice recording or an agent](#try-the-editable-interface)

[Follow-up on a 3D simulated arm](tempo.md#held-out-results) · Combine a pace by voice with the style of a different reach on video.

## Design

Start from the published `shared12_s0`, a frozen 4,436,016-parameter model. Keep it fixed for vision, language, speech and motion prediction. Fit a small supervised readout for the modifier. Disclose its training phrases, architecture, inputs and size. At evaluation, read the goal from a separate, fixed written direction. Supply one modifier either as UTF-8 text or as a complete synthesized utterance. The voice path receives the waveform alone. A separate language model can propose a structured edit as an additional comparison.

1. **Where to move.** Supply the initial camera frame, measured position and written goal. Use the [eight previous curves](voice.md#fixed-task-construction) and the same prediction rule. Each curve has a direction and a bend. The model scores the eight predicted displacements against its predicted intent. The chosen curve is fixed before the modifier arrives.
2. **How to move.** Interpret the modifier through two explicit fields, pace and steadiness. Pace can be slow, normal or fast. Steadiness requests extra smoothing. A fourth pace outcome declines to make a plan. Use one common vocabulary for voice, text, a structured edit from an agent and a manual intervention. A rejected request produces no motor sequence. No continuous language vector, model confidence or alternative route enters the timing code.
3. **How to measure it.** Run the actual commands in the same TwoRoom dynamics at an unchanged simulation tick. Use 20, 16 or 12 steps for slow, normal or fast. Each schedule covers the same nominal 40 pixels with the same signed 10-pixel sideways excursion and return. The ordinary profile uses constant forward velocity, with side motion in the first and last quarters. The smooth profile minimizes squared changes of forward velocity with rest at either end. Do the same for the two lateral pulses, holding lateral velocity at zero in the middle. No simulator state beyond the original observed position enters planning.

Define “steady” here as reducing the RMS change of the **executed** velocity. Include the transition from rest and the stop. Compare profiles at equal duration. Also measure total path length, average speed, peak speed, final error and distance from the unmodified endpoint. The endpoint must be strictly within eight pixels of the target. Unchanged command sums need not give unchanged physical endpoints in the presence of a wall.

## Before evaluating

Use disjoint training, development and test expressions. Reserve the three requests at the top of this page for testing. The [phrase list](../../experiments/multimodal/modifier_phrases.py) has 840 training requests, 28 for development and 70 for evaluation, each balanced over six movements and one decline class. Use four, two and four eSpeak NG voices respectively. We use 1.52.0. Before rendering, we replaced two unsupported locale abbreviations with the listed Scottish and Received Pronunciation voice IDs. Reuse words across partitions, withhold complete phrases and use new test voices. Report counts by phrase and rendering, explicit declines, mistakes and a confusion matrix. Training phrases teach a limited vocabulary. Handwritten equivalents are a test of generalization within English directives. Treat the test as internal, including the three motivating examples which informed the design.

- Fix the phrase list and terminology before fitting. Use development data to check the implementation and select the readout. Record the fixed code and weights before test scoring. Use the last fitted parameters under the selected recipe. Compare with text, an unmodified plan, a direct edit and mismatched speech. Include an independent, constrained text-only language model comparison. No external model participates in the main speech path.
- Generate 32 development and 128 new evaluation starts balanced by wall orientation and side, each with two doors and two requested directions. Exclude all starting points from the earlier voice development and test groups. Training interventions used subpixel starts. Use the native simulator. Keep all four queries of each group together. Include the wrong camera control. Score them even when the initial route misses.
- Primary language measure is exact agreement on the requested pair of fields or decline, averaged within each phrase over voices and then across phrases with equal weight. Also report pace, smoothing and joint successful execution, requiring both the right fields and target success for movement instructions. Resample whole expressions within request class and whole groups within orientation and side, with 20,000 draws. Report two-sided 95% percentile intervals. Replaying the same plan for many sentences gives no additional independent evidence about geometry.
- For a direct intervention on each field, verify duration, whether the command integral is preserved, target success and RMS changes in velocity for every configuration. Compare with no smoothing at the same pace. Record how many cases preserve the goal under all six edits. Check that the same field values from different routes into the interface always produce the same command sequence for a fixed initial plan.

## What this can establish

The test separates three things that can easily be confused. Identifying a new way of asking for an edit is learned. Predicting which curve will reach the destination is learned. The timing law is **designed**, so a correct response to a manual field change only verifies that mechanism. A hard intermediate decision lets us inspect and intervene on exactly what reaches that mechanism. It says little about the meaning of arbitrary hidden coordinates. It offers no evidence of whole-network interpretability, open-vocabulary speech recognition, safe operation or transfer to a physical robot.

The editable interface is related to [concept bottleneck models](https://proceedings.mlr.press/v119/koh20a.html). We use discrete decisions to limit the information passed to the next stage. Continuous readouts can [carry extra information](https://arxiv.org/abs/2504.14094). Learning from [comparative language about robot trajectories](https://arxiv.org/abs/2410.06401) is also established work.

## Development choices and additional training controls

We chose `balanced`, seed 431, on the two development voices before opening test scores. The earlier [phrase plan](https://github.com/tomdif/FiberJepa/blob/d9360ca/benchmarks/multimodal/modifiers.md) specified 840 training phrases. During development, we found that its requests to smooth a movement averaged four words longer than ordinary movements. We added a separate [training set](../../experiments/multimodal/modifier_balance.py) of 1,680 synthetic directives, including 720 pairs matched in word count, plus 240 declines. Exclude normalized matches to **all** previously listed phrases. Many of the new commands sound formulaic. This change also expanded the vocabulary. It leaves the development and test cases fixed.

| Training phrases | Input to readout | Extra pairing loss | Speech / 56 | Writing / 28 |
| --- | --- | ---: | ---: | ---: |
| Original | Mean memory and key | No | 29 | 17 |
| Original | Also local features | No | 33 | 19 |
| Original | Also local features | Yes | 33 | 19 |
| **Length matched** | **Also local features** | **No** | **47** | **25** |
| Length matched | Also local features | Yes | 45 | 24 |
| Both sets | Also local features | Yes | 43 | 26 |

The selected [readout](../../fiberjepa/modifier.py) adds 145,030 trainable parameters. It retains both the memory and a summary of local audio or text tokens before attention. A single shared classifier receives one input at a time. We train on 48 expressions per update, one written version and one randomly chosen rendering per expression. Optimize the sum of cross-entropies for pace and steadiness, masking steadiness on declines. The optional pairing term adds 0.4 times the mean cosine distance between representations before the final layer. Use AdamW for 1,050 updates, cosine decay from 0.002 to 0.0001 and gradient clipping at 1.

**Additional question fixed after these six development results.** Can training with both types of input help either in isolation? Use the selected recipe and seeds 431, 744 and 1193. Compare against a speech-only version replacing every written request with a different voice of the same request. Compare against a text-only version replacing the voice with a second copy of the written request. Resample dropout independently. Fit normalization using only permitted inputs. Match the sentence schedule, update count and batch size. Use the same two-field measurement at test. Average the within-seed differences in exact decisions. Resample phrases within class, keeping all four voices and all training seeds together. These contrasts concern the **small readout**, with a shared backbone already trained on both sensors. See the [separate experiment on the entire encoder](teaching.md).

The optional language model comparison uses a fixed seven-choice prompt. The local Qwen2.5 0.5B scored 6/28 on written development requests. We also include a larger Qwen3 4B model using the same prompt and output constraint. Neither language model is trained here or sent the image, audio or destination. These are local uses of two specific configurations, with no claim about the general ability of either model.

## Reserved results

**The planner preserved the destination across all six edits. Speech was the limiting step.** The selected readout got the entire request right on **144 of 280** synthesized recordings, 51.43% [42.86%, 60.00%]. It had scored 83.93% on development. All four voices gave the correct answer on 18 of 70 test phrases. Many prompts share vocabulary. We cannot extrapolate to natural human speech.

[Plan before fitting](https://github.com/tomdif/FiberJepa/blob/d9360ca/benchmarks/multimodal/modifiers.md) · [Selection and code before evaluation](https://github.com/tomdif/FiberJepa/tree/10feb81) · [Checksums](frozen/modifiers.json) · [All test decisions](scores/modifiers/test.json) · [Development data](scores/modifiers/dev.json) · [14 readouts and simulator ledgers](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-modifiers.zip) · [Inventory](../artifacts/multimodal-modifiers.json)

### How well did it understand?

| Method | Correct recordings / 280 | Correct text / 70 |
| --- | ---: | ---: |
| **Selected readout on frozen Fiber** | **144** | **43** |
| Original prompts, memory and key | 105 | 35 |
| Original prompts, local features included | 146 | 44 |
| Original prompts, with pairing term | 137 | 38 |
| Length matched, with pairing term | 146 | 42 |
| Both sets, with pairing term | 173 | 45 |
| Recording shifted by one request class | 34 | — |
| Unmodified movement at normal pace | 40 | — |
| Qwen2.5 0.5B timing tool | — | 16 |
| Qwen3 4B timing tool, four-bit | — | 66 |

We kept `balanced` as primary. The best observed spoken result used **both** phrase sets, with a loss encouraging each voice and its written request to have similar internal codes. It got 173/280. Choosing it with these answers in hand would overstate our ability to select a model in advance.

The selected model got pace or decline right on 61.07% of recordings [52.14%, 69.64%]. It got steadiness right on 75.00% [66.67%, 82.92%] of 240 movement requests, counting refusals as wrong. Both the requested timing and successful travel were achieved for 125/240 movement recordings, 52.08% [42.92%, 61.25%]. It accepted **21/40** requests that should have prompted a decline and declined 27/240 valid movements. The classifier cannot serve as a stop mechanism.

| Example | Meaning fixed for this study | Speech, four new voices | Fiber text | Qwen3 text |
| --- | --- | --- | --- | --- |
| Go slower | Slow | Three slow, one decline | Slow | Slow |
| Hurry up | Fast | Four fast | Fast and steady | Fast |
| Be steady, but not too slow | Normal and steady | Three slow and steady, one correct | Slow and steady | Slow and steady |

Every error on the last phrase kept the smoothing request but changed its pace. The intended lower bound on speed is ambiguous outside this test. We chose a single interpretation before scoring. A user could reasonably prefer a clarification.

### Does joint training improve either input alone?

We paired the same training expressions and compared three seeds, using the new 1,680-expression set. Report means of accuracies, with no averaging of model predictions. Intervals pair the same 70 test phrases across alternatives and seed runs. This small experiment concerns a supervised extension only.

| Test input | Joint training | Matched single-input training | Change in percentage points [95% interval] |
| --- | ---: | ---: | ---: |
| Speech | 51.79% | 57.86% | −6.07 [−9.64, −2.62] |
| Writing | 57.62% | 58.57% | −0.95 [−6.67, +4.76] |

The speech loss repeated in all three runs. The joint fit can use either sensor. With 96 inputs per batch, it trades one of two voices for the written request. That changes the diversity of its speech input. The comparison leaves open whether the loss came from that change or from the joint training itself.

### Can we edit how the move is executed?

For each of 128 starts we used both door positions and two opposite goals, giving 512 route selections. Rows below use manual edits so that recognition errors do not affect the motion comparison. Every entry is the mean of measurements from executed positions. A tick is the simulator's time step.

| Pace | Steady | Ticks | Path length, px | Speed, px/tick | Peak speed, px/tick | RMS velocity change, px/tick² | Reached / 512 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Slow | No | 20 | 48.28 | 2.41 | 2.83 | 1.069 | 512 |
| Slow | Yes | 20 | 51.19 | 2.56 | 2.93 | 0.802 | 512 |
| Normal | No | 16 | 48.28 | 3.02 | 3.54 | 1.485 | 512 |
| Normal | Yes | 16 | 51.01 | 3.19 | 3.64 | 1.186 | 512 |
| Fast | No | 12 | 48.28 | 4.02 | 4.71 | 2.265 | 512 |
| Fast | Yes | 12 | 50.75 | 4.23 | 4.67 | 1.937 | 512 |

The smooth program reduced RMS velocity change by **25.0%, 20.1% and 14.5%** at slow, normal and fast pace. Every route improved at each speed. The path grew longer and peak speed sometimes rose. Smoothness and a speed limit are separate constraints. With the other door's camera image only 256 of 512 moves reached the requested endpoint at every setting. We replayed all commands through the native simulator and recovered the same trajectories.

The [timing rule](../../fiberjepa/steering.py) uses the minimum of the sum of squared velocity differences on each active segment with fixed displacement and rest before and after. The stationary condition is a constant second difference. For a segment of n ticks, the velocity at tick j is proportional to j(n + 1 − j), scaled to have the desired sum. This gives an inspectable solution in the chosen family. Other constraints, robots or contact dynamics could require a different schedule.

## Try the editable interface

```bash
python -m pip install -e '.[unified]'
python tools/artifacts.py fetch multimodal-twelve multimodal-modifiers
fiber-jepa steer --goal left --request "go slower"
fiber-jepa steer --goal left --edit '{"pace":"normal","steady":true}'
# Supply an actual mono 16-bit PCM file sampled at 16 kHz
fiber-jepa steer --goal left --wav request.wav
```

The command prints the route, eight model scores, chosen fields and proposed commands. It does not execute anything. Use `--room 0` through `--room 31` and `--door 0` or `--door 1` to change the development fixture. For your own TwoRoom inputs supply an already resized 64 × 64 image with `--image` and a measured position with `--xy X Y`. The reserved test results above use separate worlds. Distinct inputs that arrive at the same two fields produce identical timing commands for the same chosen route.

For an external planner, supply exactly `pace` and `steady`. Pace is one of `slow`, `normal`, `fast` or `decline`. Steady is a boolean and must be false for a decline. Unknown fields, including a target, path or motor command, are rejected. A valid decline returns no commands. The agent interface is a restricted choice among seven outcomes. The two local language models each read the same prompt, score the next token among letters A through G and map the winner to the two fields. This is a single tool call with a bounded output. Neither model controls the route or observes the scene.

### Reproduce

The [analysis](../../experiments/multimodal/modifier_report.py) checks the predictor and readout identities, training logs, evaluation phrase hashes, stored logits, camera swaps and motion ledgers. It recomputes the scores and intervals on CPU. The downloaded files contain no original audio, language model weights or robot interface.

```bash
python -m experiments.multimodal.modifier_lock
python -m experiments.multimodal.modifier_report
python -m pytest -q tests/test_modifiers.py
```

To repeat synthesis, inference or simulation, install eSpeak NG 1.52.0 and the [evaluation requirements](../../requirements/evaluation.txt). Use a working copy of the archives. The optional repeat command checks all 14 training traces and final weights exactly. It succeeded on our CPU with PyTorch 2.8.0. Other systems may give different bits. On development and test, all 98 written decisions and 336 speech decisions also matched when scored individually, including after rounding resampled waveforms to signed 16-bit PCM.

```bash
python -m experiments.multimodal.modifier_data train balance dev test
python -m experiments.multimodal.modifier_fit dev --repeat
python -m experiments.multimodal.modifier_fit test
python -m experiments.multimodal.modifier_room dev --replay
python -m experiments.multimodal.modifier_room test --replay
```

The two optional model integrations use [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) via [Transformers](../../experiments/multimodal/modifier_agent.py) and [Qwen3 4B Instruct 2507](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) via [MLX LM](../../experiments/multimodal/modifier_mlx.py). The scripts require locally cached weights at the listed revisions. Run `python -m experiments.multimodal.modifier_agent test --device mps` or `python -m experiments.multimodal.modifier_mlx test` on Apple silicon. Each also supports `request --request "go slower"` to print a JSON edit. The MLX model can take a local snapshot via `--directory`. Forward a validated result with `fiber-jepa steer --goal left --edit "$EDIT"`.

## What explains the speech loss?

[Exploratory controls](../../experiments/multimodal/modifier_exposure.py) · [Differences and intervals](scores/modifiers/exposure.json) · [Nine extra fits](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-modifier-exposure.zip) · [Manifest](../artifacts/multimodal-modifier-exposure.json)

After looking at the test results, we repeated the same schedules with three other training mixtures. This is a diagnosis on the same phrases. Each row keeps the sentence draws and optimizer steps fixed. A repeated recording uses a separate dropout mask. The normalization fit uses only channels available during training.

| What each training request contributes | Speech test | Writing test |
| --- | ---: | ---: |
| One voice twice | 55.48% | 21.90% |
| Two voices | 57.86% | 22.86% |
| One voice and the text | 51.79% | 57.62% |
| Two voices and a repeat of the second | 56.07% | 22.38% |
| Two voices and the text | 53.10% | 56.19% |

Switching from a repeated voice to a second voice gained 2.38 points [0.00, 4.88]. Replacing the repetition with text lost 3.69 points [−6.90, −0.48]. Together these account for the observed 6.07-point gap. Adding writing while retaining both voices also reduced speech accuracy by 4.76 points [−7.74, −1.79], but increased the batch size. At matched three-input batch size, replacing the extra repeat with text gave −2.98 points on speech [−6.43, +0.48] and +33.81 on writing [+23.81, +44.29]. This leaves uncertainty about the size of the speech cost. The extra voices explain only part of the original point difference.

```bash
python tools/artifacts.py fetch multimodal-modifier-exposure
python -m experiments.multimodal.modifier_exposure
# Refit in a scratch copy after preparing the features above
python -m experiments.multimodal.modifier_exposure --fit --write
```
