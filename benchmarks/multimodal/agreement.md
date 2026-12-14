# Can the predictor tell which input disagrees?

A camera can be live while a microphone replays the wrong clip. Masking missing values does little when every packet is present. Can the same predictor spot a contradiction across sensors and identify where it came from?

**Primary comparison** is the change in balanced identification accuracy across nine sources when using cross-modal predictions in addition to direct embedding similarities. Compare with a readout of equal size that has only the direct similarities. The model is the frozen eleven-source [Small checkpoint](model-card.md), including its original training on all nine sources. Earlier [microphone mismatches](results.md#which-sounds-help-predict-motion) motivated this follow-up. This study specifies a new scoring rule on familiar evaluation collections. Training of the readouts began before this document was published.

[Shared readout](../../fiberjepa/agreement.py) · [Pair selection](../../experiments/multimodal/agreement_data.py) · [Fitting](../../experiments/multimodal/agreement_fit.py) · [Weight checks](../../experiments/multimodal/agreement_lock.py) · [Microphone decisions](../../experiments/multimodal/agreement_audio.py) · [Score verification](../../experiments/multimodal/agreement_report.py)

## A prediction from each sensor

Encode each visible stream on its own. Ask the predictor what it expects for each of the seven possible streams now, without commands or goal cues. For every ordered pair of sensors collect twelve cosine similarities.

- Compare their direct embeddings.
- Compare each sensor's prediction of its partner with that partner's observed embedding, in both directions.
- Compare each sensor's prediction of itself to its own embedding.
- For each of the seven target types compare what the two sensors predict for that type.

This uses the entire history for each stream. The underlying network knows the sensor and time. The new 5,633-parameter readout receives only similarities and presence masks. Apply the same two-layer comparison to every pair. For each sensor take the mean and maximum over other visible sensors. Compare these features to their average across sensors. The last two layers estimate one score per candidate. Subtract the logarithm of the number of visible sensors and include a zero logit for “consistent”. This accounts for the number of ways to issue an alert. The check requires three or more visible inputs and makes a separate prediction for each batch member.

There are three fits. `predictive` uses all twelve similarities. `direct` receives twelve copies of just the first similarity and uses identical fitting examples and initialization. `transfer` uses all features and leaves out DROID and SoundAct when fitting the readout. The original predictor already saw those training sources. This control tests transfer of the new check only.

## What changes in each test?

Use PushT, TwoRoom, Reacher, Cube, LIBERO, DROID, the sliding-pad experiment, SoundAct and CRIA. Use each source's published partitions and calibration. Include the paired instruction on LIBERO. Use no future measurements. The reported ground truth is which input the experiment replaced. Two episodes sometimes share similar readings or even an identical measurement. Thus a recorded substitution can be visually or physically indistinguishable.

1. Select disjoint pairs of episodes within a source. Exclude an unpaired remainder. Use at most 2,048 pairs. In the sliding experiment keep only one path per original pair. On LIBERO require the partners to have different instructions.
2. In training use twelve origins per episode and in evaluation use four. Match progress with the same random fraction within each time segment for both partners. Use one origin per trajectory in the sliding experiment. In a further, harder SoundAct comparison, form all pairs within the same task.
3. For each original row, keep a clean example and replace each whole input in turn with its partner's observation. Retain its own observation times and masks within the replaced stream. The actual model has no access to the donor identity, comparison case or any other test example.
4. Fit each readout for 3,600 AdamW steps, cycling sources. Each batch contains 64 clean and 64 altered examples. Choose the altered stream uniformly. The peak learning rate is 0.002 and the global gradient norm cap is 1. The frozen encoder and forecaster receive no gradient.

Half the primary score is credit for identifying intact rows. Half is credit for naming the correct switched sensor on altered rows, averaged over streams. Ties receive equal fractional credit. Always saying “consistent” scores 50%. Also report the rate of flagging any problem, the chance of locating it when told there is one, each individual sensor and each source separately.

Average the nine source-level scores equally. Use 20,000 paired bootstrap draws of episode pairs within each source. Keep all time points, both donor directions and every variant of a case together. Score the extra same-task SoundAct subset separately. All uncertainty here concerns the sampled examples with fixed trained weights.

## What happens to forecasts?

Reuse the [original SoundAct windows and per-window errors](../../experiments/multimodal/synchrony.py). Accept or ignore the audio input by a fixed rule. If the microphone is assigned at least 0.5 probability of being the switched stream, take the forecast from the same model with microphones masked. This is a diagnostic in which the camera and state are trusted. It does not change the default predictor.

Measure intact audio, a different recording of the same task, a time shift within the same recording, and reversed microphone channels. The time shift can include future information and is only a mismatch stress test. Report errors separately for each case and for equal mixtures of intact and altered inputs. Average first within a recording, then across recordings. A check can detect unrelated scenes yet miss a timing or wiring error. A confidence score trained against artificial pairings is not a calibrated estimate of hardware reliability.

## Reproduce

See [source preparation](data.md). Run training and registration in a separate working tree with no existing files at the output paths. Check the fitted weights before evaluating the test partition.

```bash
python tools/artifacts.py fetch multimodal
python -m experiments.multimodal.agreement_fit --split train
python -m experiments.multimodal.agreement_lock --write
for part in dev test
do
  python -m experiments.multimodal.agreement_fit --split "$part"
  python -m experiments.multimodal.agreement_audio --split "$part"
done
python -m experiments.multimodal.agreement_report --write
python -m pytest -q tests/test_agreement.py
```

The final report also requires the original `unified_s0` synchrony ledgers from `multimodal-shared`. The release contains numeric outcomes and readout weights. It excludes raw observations and extracted sensor embeddings.
