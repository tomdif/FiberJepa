# Can the predictor tell which stream changed?

The [original check](agreement.md) often flagged correctly synchronized camera and arm measurements. On DROID it accepted only 30.2% of intact cases. If different sensor pairs carry different information, applying the same rule to every pair may hide useful evidence. For example, two fixed cameras can agree about the background even when neither shows the current position of the gripper.

**Primary question.** On an additional pool of DROID clips, does `relations11_history` beat the previous `agree11_predictive` in balanced accuracy? Both read the same frozen [eleven-source predictor](results.md). This is a sensor-consistency experiment using controlled replacements. It cannot establish safety, diagnose a failed sensor or tell which measurement to trust on a robot.

## A shared check

For each stream alone, use the encoder and all seven present-time prediction queries. Each directed pair keeps the original twelve similarities. Add a learned description of each endpoint to distinguish sensor roles. Combine the two descriptions, their absolute difference and product with the similarities. Average and max-pool over the other visible streams, then compare each stream with the whole set. Share every weight across sources and both directions. No source, task, episode, donor or absolute scene ID enters the check. The only explicit identities are the seven input types already used by the predictor.

| Fit | Extra inputs beyond the original pair similarities |
| --- | --- |
| `roles` | Sensor types |
| `latent` | Types and the two observed latent vectors |
| `history` | As above plus short numeric traces and their differences |
| `transfer` | Same as history, omitting DROID and SoundAct from readout fitting |

For a numeric input keep the last three sample positions, the valid channels and adjacent differences with strictly increasing times. Use the original training calibration. Zero-pad shorter inputs and mask invalid differences. Clip values and differences to ±8 standardized units. All other streams receive zeros in these fields. Keep all layers the same size, including the zeroed inputs in the controls. The shared predictor still saw training examples from all eleven sources in the transfer condition.

Train each readout for 5,400 AdamW steps, batch 128, with peak rate 0.001, weight decay 0.01 and a gradient norm limit of 1. Use half intact input sets and half with one whole stream switched between paired episodes. Minimize cross-entropy over the intact and possible switched classes plus 0.2 times binary cross-entropy on directed links whose endpoints now come from different episodes. Use the [same training pairs](agreement.md#what-changes-in-each-test) and seed as before. The previous readout is smaller and used 3,600 updates. Only comparisons among the four new fits keep capacity, schedule and loss fixed. This check is optional and cannot change a forecast by itself.

[Architecture](../../fiberjepa/relations.py) · [Fit](../../experiments/multimodal/relation_fit.py) · [Training audit](../../experiments/multimodal/relation_lock.py) · [Evaluation audit](../../experiments/multimodal/relation_report.py) · [Tests](../../tests/test_relations.py)

## Additional camera and motion clips

Before fitting, keep the original archive, split seed, extraction code and rejection criteria. Select positions 384 through 1,535 of the shuffled list for development, 1,920 through 3,071 for test, zero-based and inclusive. Exclude all original candidates and check for repeated recording UUIDs among usable clips. Keep two external views and the measured arm state. The second view uses the generic second-camera slot. These two cameras can show the same room. They are not independent experiments.

[Numeric index](droid_more.json) · [Builder and exclusions](../../experiments/multimodal/droid_more.py) · [Original partitions](data/droid/index.json)

| Split | Candidates | Usable clips | Distinct scenes | Clips from scenes absent in training | Pairs scored |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 1,152 | 1,017 | 613 | 176 | 508 |
| Test | 1,152 | 1,029 | 604 | 161 | 514 |

Define a scene by the lab and scene identifiers. Retain numeric groupings only. On each split discard one unpaired episode by the original seeded rule. Select four matched origins per episode, try replacements in both directions and switch each of the three inputs in turn. Score the intact case with weight 1/2 and give each of the three replacements weight 1/6. A replacement requires naming the correct input. Share credit across tied maxima. Always accepting scores 50%.

Report the primary difference on all 514 test pairs. Also report how often the check accepts intact inputs, finds the correct stream, or flags any change. Split by whether the **recipient's** scene was present in the original predictor's DROID training set. The donor can come from either group. Use 20,000 paired bootstrap draws over whole episode pairs, retaining all query times, both directions where included, and all controls together. Repeated rooms can still induce dependence between pairs.

Recheck the original nine sources and the within-task SoundAct subset, using exactly the earlier swaps. Give the nine sources equal weight and resample pairs within source. These previously examined partitions are diagnostic. All intervals concern examples for fixed weights.

## Reproduce

Use the [source preparation instructions](data.md), including the original DROID index and the same local episode archive. Keep the generated frames, original metadata and sensor embeddings local. Work in a separate tree for a new fit. The registration command verifies training data, update traces, weight hashes and the additional episode index.

```bash
python tools/artifacts.py fetch multimodal multimodal-agreement
python -m experiments.multimodal.droid_more
python -m experiments.multimodal.relation_fit --split train
python -m experiments.multimodal.relation_lock --write
python -m experiments.multimodal.relation_fit --split dev
python -m experiments.multimodal.relation_fit --split test
python -m experiments.multimodal.relation_report --write
python -m pytest -q tests/test_relations.py tests/test_predictor.py
```
