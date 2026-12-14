# Eleven-source evaluation plan

This plan was recorded after [development](interventions.md) and before running a model on the multimodal test and additional holdout partitions. Some training jobs were already running. We knew the source data, split counts, task definitions, simulator and earlier results from other Fiber projects. This is an internal prospective comparison, not an independently hidden benchmark.

[Recipe, input hashes and partitions](protocol.json) · [Checks](../../experiments/multimodal/protocol.py) · [Primary trainer](https://github.com/tomdif/FiberJepa/tree/64c8d45) · [Data](data.md) · [Development background](development.md)

## What is being tested

Can one set of weights forecast and identify observations across several sensor types, decide between different paths, and add human motion without erasing its performance on the other sources?

**Use the final step of `unified_s0` for all primary numbers and examples.** No per-task checkpoint, residual fit, adaptation, validation selection, test tuning, voting, retries or ensembles. Retain train-only calibration and the fixed input conventions in the data registry. Evaluate every test partition for which the corresponding fit has inputs. Use the same phone statistics for the untrained wearable controls. A query may specify what sensor and time to predict. Model inputs exclude the benchmark and task identifier.

| Study | Fits | Exposure |
| --- | --- | --- |
| Replication | `unified_s0`, `unified_s42`, `unified_s3072` | Eleven sources. Report all three seeds, their mean and range. |
| Information | `unified_net0` | Match the seed 0 schedule, keep only the mean command per queried prefix. |
| Representation | `unified_raw0`, `unified_cos0`, `unified_area0` | Identical schedule with chronological commands, cosine coefficients only, or chronological commands plus signed area. |
| Size | `joint_micro`, `joint_small`, `joint_base` | Ten sources before adding phone motion. Same exposure counts. Smaller learning rate for Base. |
| Earlier control | `joint_net` | Mean-only Small trained on the same ten sources. |

The additional TwoRoom interventions count toward training for every row. They are part of that source. Each model receives 1,024 complete cycles, batch size 128, mixed BF16 training, AdamW and global norm limit 1. The eleven-source cycle adds two batches of phone motion to the earlier 24 batches. The random sequence, hardware, optimizer trajectory and storage mode can change across rows. The comparison with ten sources estimates the effect of the whole training change. It cannot isolate the phone examples alone.

In the order study, all representations have the same projection shapes. A chronological baseline retains up to eight individual commands divided by the square root of the requested horizon. The cosine basis is invertible on these horizons and has the same energy. A fair test of the choice of basis compares to the chronological baseline with the **same** area features. A gain versus the mean alone demonstrates a use for information that was removed. It cannot establish superiority over other sequence models.

## Report even if the model loses

- **Language.** Report 35-way speech recognition and LIBERO description retrieval among the 32 familiar instructions. For the eight held-out LIBERO tasks report both a list restricted to those eight descriptions and the open 40-description list. Preserve the task and speaker breakdown where available. These are closed candidate lists, with no free-form generation.
- **Path choice.** Report the [voice study](voice.md) at 256 four-decision groups with 512 different utterances, eight possible programs and an eight-command horizon. Compare both crossings, all four decisions, every input removal and swap, and the alternative trained controls. The random geometry generator can repeat starts. It produces 240 distinct test starts and 254 distinct two-door layouts. Seven test starts and one layout also occur in development. Keep the original sample and also score the first group for each of the **233** unique starts absent from development. Their indices are fixed in [the plan](protocol.json). The simulator and task design remain familiar.
- **Contact.** Use all 4,096 intervention pairs in each sliding split. Score final cart position error and relative order with half credit for ties. On CRIA report eight-sample translation and wrist force/torque errors on held-out episodes and five unseen tasks. Separate the known program from passive forecasting. Include [setpoint copying and passive regression](../../experiments/multimodal/contact_controls.py), the conditional regression, holding still and ablating measured force.
- **Recorded motion.** Report translation error at eight samples for DROID and SoundAct. Compare to separate linear fits and holding still. For SoundAct use the prespecified four-origin panel and a separate equal-episode analysis over every valid origin. Compare muting, energy only, reversed channels, other recording, time shift, missing camera, telemetry only and simple motion controls. Preserve the early, often stationary, segment.
- **Human motion.** Test phone and watch on the same nine held-out people. Weight participants equally for activity accuracy and mean squared error before taking the square root. Report all 18 activities, 50, 200 and 400 ms forecasts, reduced inputs and both [linear controls](../../experiments/multimodal/inertial_eval.py). This is sensor placement transfer with phone calibration. Training contains no watch observations.
- **Other tasks and latent prediction.** Include all eight-step state errors and the one- and four-step results in the machine-readable tables. Use the [retrieval tests](../../experiments/multimodal/recall.py) with 32 episodes, and separately four times within an episode or two matched interventions. Include direct embedding and last-observation controls where defined. Distinguish inverse goals from forecasting.
- **Stability and cost.** Report finite completion, pre-clipping norm and clipping fraction, sampled relative weight changes where available and embedding effective rank. Give parameter counts, actual device timing and memory with the hardware, precision, batch and workload named. No assumption that making a model larger will improve a score.

For paired comparisons resample speakers, rooms, episodes, sliding pairs or participants 20,000 times. Report the 2.5th and 97.5th percentiles. For the voice task give both speaker and room sensitivity. Average all-window SoundAct errors inside each demonstration first, then resample demonstrations within each task. Distinct training seeds see the same evaluation cases. Do not multiply the sample size by three. These are descriptive, unadjusted intervals for many comparisons. With nine people or only a few task families, conclusions about generalization are limited. Do not average unrelated metrics into a single leaderboard number.

## Integrity

The [protocol command](../../experiments/multimodal/protocol.py) checks the evaluator files, data manifests and selected configurations. Checkpoint and optimizer trace hashes are recorded separately before final scoring. `reference_source` gives the exact code used by the three primary seeds and the mean-only reference. The other representations require extra command transforms. Any evaluation repair or additional study after the lock must be identified separately.

```bash
python -m experiments.multimodal.protocol
python -m experiments.multimodal.protocol --fits unified_s0 unified_s42 unified_s3072 unified_net0
```
