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
