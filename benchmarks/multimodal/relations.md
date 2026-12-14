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

## Results

[Follow-up with a calibrated threshold, unseen scenes and time shifts](reference.md#results)

The registered check gained **2.86 percentage points** [1.93, 3.79] on the new DROID test. The absolute score was only **51.18%**. Although the model kept more intact readings, it also became worse at naming the changed one. A positive difference here leaves the system too unreliable to filter its own inputs.

[Plan before test](https://github.com/tomdif/FiberJepa/tree/da40623/benchmarks/multimodal/relations.md) · [Weight and training hashes](frozen/relations11.json) · [Test results by sensor and scene](scores/relations/test.json) · [Development](scores/relations/dev.json) · [All comparisons](scores/relations/scores.csv)

| Check on 1,028 additional recordings | Balanced | Accept intact | Locate switched | Locate if told a switch occurred | Balanced, new scene |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous | 48.31% | 34.97% | 61.66% | 66.26% | 30.05% |
| Roles | 51.06% | 41.71% | 60.41% | 65.72% | 33.88% |
| Latent | 51.73% | 44.31% | 59.15% | 65.59% | 34.89% |
| **History** | **51.18%** | **43.94%** | **58.41%** | **64.71%** | **34.03%** |
| Transfer | 33.43% | 9.07% | 57.79% | 58.37% | 24.28% |

The roles-only change, which includes the larger network and revised training, accounts for most of the gain on this camera test. The history fit scored +0.12 points [−0.53, +0.77] against roles and −0.56 [−1.35, +0.24] against latent. All four new readouts have 35,362 parameters. The original had 5,633. All use the same 4,436,016-parameter predictor.

The history fit reached 54.36% in scenes seen in training. On 161 recipients from 137 other scenes, it kept just 22.98% of intact rows and scored 34.03% overall. The improvement over the original on this subset was +3.99 points [1.84, 6.27], from a low starting point. A camera change and a new environment remain difficult to distinguish. Even on the whole test, detection depended strongly on which sensor was replaced. The history readout found 80.23% of first-camera swaps, 45.55% of second-camera swaps and 49.44% of state swaps.

### Rechecking earlier sources

The larger improvements came on familiar sources that include multiple numeric inputs. The nine-source mean increased by 16.72 points [16.10, 17.31]. DROID remained the weakest case and SoundAct got worse. The transfer fit omits those two sources during **readout training**. Its strong mean is largely driven by the other seven. The gap between the original and the new DROID test shows why an average can be misleading.

| Source | Previous | Roles | Latent | History | Transfer |
| --- | ---: | ---: | ---: | ---: | ---: |
| PushT | 64.65 | 66.60 | 88.15 | 94.60 | 94.79 |
| TwoRoom | 64.32 | 66.73 | 69.40 | 92.12 | 92.71 |
| Reacher | 66.02 | 66.47 | 78.65 | 95.90 | 97.07 |
| Cube | 61.91 | 62.11 | 61.67 | 66.80 | 70.07 |
| LIBERO | 86.59 | 86.95 | 90.12 | 91.22 | 92.61 |
| DROID, original | 46.41 | 48.74 | 50.27 | 48.48 | 32.77 |
| Sliding pad | 49.83 | 55.05 | 81.94 | 91.65 | 93.04 |
| SoundAct | 93.62 | 89.06 | 90.23 | 91.41 | 89.58 |
| CRIA | 74.24 | 76.29 | 84.64 | 85.89 | 86.62 |
| **Mean, percent** | **67.51** | **68.67** | **77.23** | **84.23** | **83.25** |

[Download all four readouts and numeric ledgers](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-relations.zip) · [File checksums](../artifacts/multimodal-relations.json)

```bash
python tools/artifacts.py fetch multimodal multimodal-agreement multimodal-relations
python -m experiments.multimodal.relation_report
```

The [prediction API](predictor.md) accepts the optional check. Its scores concern artificial swaps with the training class balance. They are unsuitable as physical error probabilities. Attach it explicitly to the original eleven-source checkpoint.

```python
from fiberjepa import Predictor

model = Predictor.from_checkpoint(
    "models/multimodal/unified_s0.pt",
    sha256="6af3e37e2c3aebc1c820ad62e8059b364dfa0ecdcd6911a87bef3e77e8ca4187",
)
model.load_agreement(
    "models/multimodal/relations11_history.pt",
    sha256="097b0bfb597f3a82f7843bba0cba09d1383946f34003c4abb7d0aa9bb73944fa",
)
# For an existing context with at least three visible signals, call model.agreement(history).
```
