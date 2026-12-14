# Can a spoken goal correct a motion forecast?

A [development model](narration.md#development-results) recognized the description of a demonstration but did worse at predicting the final arm state when it heard an unfamiliar description. We asked whether maintaining a separate prediction with no speech would help.

**This is a supervised diagnostic.** The extra weights learn from 40,702 training demonstrations with their measured end states. Neither the published model nor the three [primary comparisons](integration.md) use these readouts. We chose the strength and design on development data after trying linear fits, concatenation, different instruction representations and multiple training lengths. Different training seeds on the same recordings measure repeatability of optimization. Only the reserved recording sessions can check transfer.

## Design

Predict the seven standardized arm coordinates eight samples (1.6 seconds) after the last visible reading in [Bridge](bridge.md). Remove the suffix from every sensor first. The cameras, recent positions and missing-value flags feed the passive path. A separate network multiplies a description embedding by a summary of the available history. It predicts a correction to the residual error. The gradient of this second loss stops at the passive path. The goal has no path into the calibration or the passive output. Setting its weight to zero gives the same prediction for every description.

| Inputs available to the passive readout | Initial estimate | Additional information |
| --- | --- | --- |
| `history` | Last position | Differences to the last seven positions and the eight measurement flags |
| `forecast` | Fiber’s prediction | The same history and the change forecast by Fiber |
| `full` | Fiber’s prediction | All the above, the mean of the memory slots, and the predicted state and image embeddings |

We fill unavailable lag differences with zero. All three fits have the same shapes and numbers of parameters. We zero the unused inputs. The history control has access to the frozen goal representation only when a cue is enabled. None of the fits use a future action plan. In every condition use the train-only mean and scale.

For the base loss use mean absolute error. For the residual use smooth L1 with a transition at 0.04. On each training example draw one of five representations uniformly, consisting of writing, either of two synthesized readings, or either reading passed through Fiber’s text prediction. For evaluation use the two other synthetic voices. Average their **errors**, keeping them together in resampling. Use the original [wrong-description controls](bridge.md#scoring), choosing a distinct instruction from the same session where possible. This evaluates descriptions of demonstrations. It does not measure response to live commands.

[Training and scorer](../../experiments/multimodal/cue_probe.py) · [Checks](../../tests/test_cue_probe.py) · [Analysis](../../experiments/multimodal/cue_report.py)

## Test fixed before reading the held-out sessions

- Run the procedure on `ground_spoken_future` and `fiber13_s0`. The latter is the main check. Freeze the last readouts after 96 epochs at seeds 817, 341 and 1709. No checkpoint selection, averaging of weights or search on test. Use seed 817 for the primary estimate and report both repeats.
- On the **967 test recordings with new sentences**, require the full readout with direct speech at weight **0.25** to reduce mean absolute error compared with the same readout both without a cue and with a swapped cue. Use 20,000 paired session resamples and a two-sided 95% interval for each difference. Count an improvement only when the upper end is below zero on both. A small difference can meet this criterion without being practically useful.
- Separately compare full, forecast and history with the speech weight set to zero. This isolates the value of the frozen features and catches improvements available from a supervised history fit alone. Report the original passive prediction too.
- Report familiar and all clips, writing, predicted text, and the 0.5 and 1.0 weights as secondary checks. Report every fit. Keep the main [joint study](integration.md) intact even if this diagnostic does better.

## Reproduction

Prepare the [robot clips](bridge.md) and [voice banks](narration.md#audio-protocol). The local intermediate files contain private features. The released numeric outputs exclude camera frames, recordings, embeddings, sentences and raw positions. To train, use an empty scratch and weight directory with the two backbones available.

```bash
for model in ground_spoken_future fiber13_s0
do
  for part in train dev
  do
    python -m experiments.multimodal.cue_probe "$model" extract --split "$part"
  done
  python -m experiments.multimodal.cue_probe "$model" fit --split train
  python -m experiments.multimodal.cue_probe "$model" score --split dev
done
```

`cue_report --freeze` checks the committed weights. To register an independent rerun, use a fresh working copy without the existing `benchmarks/multimodal/frozen/cue_probe.json` and run `python -m experiments.multimodal.cue_report --freeze --write`. Then repeat extraction and scoring for `test`. The scoring program checks a frozen registry for both the backbone experiment and this readout. The analysis verifies the episode fingerprint, session membership, scores and model hashes, and checks that interpolation produces convex absolute errors.

## Development results

**The useful extra input was the forecast.** We replayed the development experiment with the public code using the fixed `ground_spoken_future` parent. In all three fits, a supervised model of recent positions alone did worse than the original forecast on new sentences. Giving that readout the forecast and teaching it the residual improved error. Exposing additional internal features did not clearly improve on this simpler combination.

These are 711 demonstrations in 41 sessions whose instructions were absent from training. Each row has its own 302,343-parameter readout. Smaller values indicate less absolute error in training standard deviations. Speech conditions use the 0.25 correction.

| Seed | History only | History + forecast | Full, no speech | Full, correct speech | Full, wrong speech |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 817 | 0.340791 | 0.295314 | 0.295879 | 0.295278 | 0.296087 |
| 341 | 0.339531 | 0.295583 | 0.293287 | 0.292689 | 0.293809 |
| 1709 | 0.339801 | 0.295506 | 0.291171 | 0.290604 | 0.291354 |

The original forecast alone scored **0.330402**. At seed 817, the full passive readout changed that by −0.03452 [−0.04539, −0.02355]. Compared with using history and forecast, its change was +0.00056 [−0.00660, +0.00830]. The interval also included zero for both repeat seeds.

The incremental change from hearing the correct speech was **−0.000601** [−0.001041, −0.000186] against silence and −0.000809 [−0.001534, −0.000146] against a swapped command. The estimated relative improvement over silence was 0.2%. The full-strength correction scored 0.296608 and made the point estimate worse than silence in all three runs. This was a development search. The intervals do not account for choosing the architecture or strength. The simpler forecast readout with speech scored 0.293776 in the first run. The separate test of the full readout remains as specified.

[Every development result](scores/cue_probe/ground_spoken_future_dev.csv) · [Paired intervals](scores/cue_probe/ground_spoken_future_dev.json) · [Weights and numeric errors](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-cue-preview.zip) · [Hashes](../artifacts/multimodal-cue-preview.json)

```bash
python tools/artifacts.py fetch multimodal-cue-preview
python -m experiments.multimodal.cue_report --preview
```

## Held-out results

**The primary supervised diagnostic passed its two comparisons.** On the 967 demonstrations with unfamiliar descriptions from 60 test sessions, hearing the two correct synthetic readings reduced error by **0.000547** [0.000138, 0.000972] compared with hearing nothing and by **0.000964** [0.000463, 0.001480] compared with the wrong readings. That is a **0.20%** reduction relative to silence. The readout adds 302,343 trained parameters. It is separate from [the main network](integration.md).

| Readout seed | History, passive | History with forecast, passive | Full, passive | Full, correct speech | Full, swapped speech |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **817** | 0.313799 | 0.271500 | 0.270896 | 0.270350 | 0.271314 |
| 341 | 0.312858 | 0.272318 | 0.269549 | 0.269323 | 0.269958 |
| 1709 | 0.312203 | 0.273478 | 0.271272 | 0.270981 | 0.271690 |

All values are mean absolute errors in training standard deviations 1.6 seconds ahead. The two repeats also favored correct speech over the swapped cue. Their improvements over silence had intervals that included zero, 0.000226 [−0.000189, 0.000672] and 0.000291 [−0.000061, 0.000672]. Increasing the speech coefficient from 0.25 to 1 in the primary run worsened error to 0.272076. On the earlier parent, the primary readout's advantage over silence was 0.000199 [−0.000182, 0.000601], and its advantage over a swapped description was 0.000065 [−0.000360, 0.000521].

The biggest gain came **before adding speech**. The frozen joint network scored 0.305554 without a goal. The full passive readout improved that by 0.034658 [0.029649, 0.039717]. The gain over a history-only fit was 0.042902 [0.032659, 0.053511]. Adding internal features on top of history and the network's motion forecast had an uncertain benefit of 0.000603 [−0.002993, 0.003924]. The result supports a small extra spoken signal in the specified readout. It does not demonstrate live voice control or a large, repeatable effect of adding speech.

[Registration](frozen/cue_probe.json) · [Joint model test](scores/cue_probe/fiber13_s0_test.csv) · [Paired intervals](scores/cue_probe/fiber13_s0_test.json) · [Earlier parent](scores/cue_probe/ground_spoken_future_test.csv) · [Earlier intervals](scores/cue_probe/ground_spoken_future_test.json) · [Development](scores/cue_probe/fiber13_s0_dev.csv) · [Download weights and ledgers](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-cue.zip) · [File checksums](../artifacts/multimodal-cue.json)

```bash
python tools/artifacts.py fetch multimodal-cue-preview multimodal-cue
python -m experiments.multimodal.cue_report --freeze
python -m experiments.multimodal.cue_report
```
