# Choosing a path from Drive-JEPA’s 32 proposals

**The main Fiber rule scored 96.00, compared with 95.91 for Drive-JEPA’s native choice and 96.63 for the simple D-JEPA fusion model.** The development preference for a path near other highly rated paths did not carry over. Removing that preference and the switching threshold together improved the Field model on every test log, for all three fits.

[Protocol](protocol.md) · [Development](development.json) · [Parameters and hashes](registration.json) · [Sealed choices](choices.json) · [All scores and intervals](scores.json) · [Paired log totals](log-totals.json) · [Implementation](../../../experiments/road/)

## Why this matters for a robot

Imagine the robot can try one of 32 paths. Path A has a high forecast score. A small detour from A could be harmless or disastrous. We tried to teach the model to recognize that difference by predicting how nearby alternatives had performed during training. The question here is whether this helps **select a path**. We cannot change the 32 possibilities, generate new paths, or see any score from the simulator before deciding.

The inputs come from the [D-JEPA v1.5 driving release](https://huggingface.co/datasets/Shuaijun/D-JEPA-Dataset/tree/05f2a0922f6d48345c6b870ff45d39cecd9aa400). It uses a log-disjoint adaptation subset of NAVSIM v1 navtest, with 250 development and 200 test scenes. A point is one unit of continuous PDMS on a 0–100 scale. This is a replay of stored proposal scores. It gives no assessment of operating a real vehicle. The population, scorer access and calibration differ from the full benchmarks.

## Test scores

Higher is better. A random candidate averaged 83.32 in expectation. Choosing with access to the simulator outcomes would average 99.94. The three columns use distinct training seeds. The fixed reference scores are shared. No method can choose its seed per scene.

| Method | First fit, 420883 | 42 | 3072 |
| --- | ---: | ---: | ---: |
| Drive-JEPA native maximum | 95.907 | — | — |
| D-JEPA fusion | 96.629 | — | — |
| D-JEPA independent MLP | 92.450 | — | — |
| D-JEPA relation | 92.452 | — | — |
| D-JEPA boundary only | 95.962 | — | — |
| D-JEPA relative with risk | 95.629 | — | — |
| Geometry alone, with switching threshold | 95.938 | — | — |
| Direct score correction | 96.009 | 95.984 | 95.986 |
| Point, encode the candidate’s outcome | 96.009 | 95.979 | 96.000 |
| **Field, encode nearby outcomes** | **96.001** | **95.979** | **96.006** |
| Direct without penalty or switching threshold | 96.673 | 96.366 | 96.822 |
| Point without penalty or switching threshold | 96.436 | 96.379 | 95.955 |
| Field without penalty or switching threshold | 96.893 | 96.397 | 96.425 |
| Field at epoch 12 only | 96.009 | 95.984 | 96.011 |

The [five trained D-JEPA references](../../../experiments/road/reference.py) use the released CPU recipes and label-free scorer. Fiber consumes the native scores and trajectory coordinates, without the proposal query or six factor channels. The 17,164-parameter network predicts a correction. The Field objective also predicts a twelve-dimensional summary of nearby proposals' scores. Only the training targets require recorded outcomes. The first three Fiber corrections average the same three epochs within one training run. The total training costs and parameter counts differ across systems.

## Paired comparisons

The unit for resampling is the **source log**. There are only five, with 8, 12, 84, 61 and 35 scenes. The intervals below use all 3,125 ways of resampling five whole logs with replacement. The results are descriptive. We compare the first Field fit against each reference and show how often its score was higher and lower. Two different selections can have the same grade.

| Field minus | Higher / lower | Difference | Descriptive 95% interval |
| --- | ---: | ---: | ---: |
| Native | 8 / 15 | +0.094 | −0.173 to +0.252 |
| Relation | 30 / 80 | +3.549 | −1.097 to +18.369 |
| Relative with risk | 7 / 23 | +0.372 | −0.221 to +2.709 |
| Fusion | 8 / 32 | −0.629 | −0.776 to −0.175 |
| Geometry alone | 9 / 0 | +0.063 | +0.045 to +0.095 |
| Direct | 2 / 2 | −0.009 | −0.027 to +0.032 |
| Point | 0 / 1 | −0.008 | −0.017 to 0.000 |

The mean comparison with Relation is unusually sensitive to the twelve-scene log. Field led by 50.43 points on that log. Omitting it reduces the overall difference to 0.56 points. Against native, leaving one log out gives differences from −0.06 to +0.16. Fusion led Field on all five logs.

## The surprising reversal

The geometry rule penalizes trajectories that stray far from other high-scoring proposals. In development this rule alone scored 94.95 versus native 93.81. Adding Field took it to 95.04, while the Field correction on its own scored 93.60. On test, the version without the geometry penalty or switching threshold was better by 0.89, 0.42 and 0.42 points across the three fits. Both ingredients changed, so this comparison cannot identify the separate effect of the penalty.

For the first fit this simpler version changed 78 of the native decisions, improving 47 scores and reducing none. The other fits improved 34 and 40 and reduced one and zero respectively. All three improved the mean on each log. The gains over direct training under the same conditions were +0.22, +0.03 and −0.40 points. The objective predicting other candidates has **no consistent advantage over direct training**. Promoting the strongest first-fit control after seeing the scores would overstate the evidence.

## Verify or rerun

The [registration](https://github.com/tomdif/FiberJepa/commit/76294a2) and [choice receipt](https://github.com/tomdif/FiberJepa/commit/7d617aa) preceded test prediction and local outcome access, respectively. The two independent builds matched on the twelve model files, choices and scores. Shuffling candidates changed none of 4,800 decisions checked for the Fiber and geometry rules, including the geometry rule repeated across fits. The compact audit needs no external assets.

```bash
python -m experiments.road.report
python -m pytest tests/test_road.py -q
```

For the exact replay use the [PushT environment](../README.md#repeat-the-fits-and-scoring) and the pinned D-JEPA checkout at `research/decision/D-JEPA`. Only the additional v1.5 dataset is needed for the driving experiment. Use a fresh `results/road` folder. Review the original dataset and resource terms first. We distribute our Python code and anonymous aggregates. Obtain the upstream materials separately and refit locally.

```bash
set -e
dest=research/decision
dataset=https://huggingface.co/datasets/Shuaijun/D-JEPA-Dataset/resolve/05f2a0922f6d48345c6b870ff45d39cecd9aa400
curl -fL "$dataset/D-JEPA-supervision-v1.5.zip" -o "$dest/D-JEPA-supervision-v1.5.zip"
python -m experiments.road.reference
python -m experiments.road.fitting develop
python -m experiments.road.fitting fit
python -m experiments.road.study replay
python -m experiments.road.report --read-labels
```

Recorded with Python 3.12.13, PyTorch 2.8.0, NumPy 2.2.6 and one CPU thread on Apple M3 Max. Other linear algebra builds can change the fitted weights. Exact replay rejects a parameter mismatch before test evaluation. Read [the protocol](protocol.md) for the method selection and the meaning of each control.
