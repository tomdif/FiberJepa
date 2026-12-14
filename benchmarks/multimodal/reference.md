# Can a short reference recording reduce false alarms?

**Primary comparison.** On previously unused DROID scenes, compare the [history consistency check](relations.md) with the same check after observing synchronized samples from 192 other scenes. Measure balanced accuracy on paired swaps between scenes. Report the difference in percentage points with a 95% paired bootstrap interval. Also compare with always accepting (50%). A stream replacement counts only if the model names the right stream. Reducing false alarms alone can make the result worse.

## What changes

Keep `unified_s0` and `relations11_history` frozen. Compute the log ratio of the highest suspect score to the intact score. The original decision alerts above zero. Given n assumed clean examples, sort this value and take one-based rank ceil(0.9 × (n + 1)), with a lower bound of zero. Use this **one cutoff** for both cameras, the arm state and all three evaluation conditions. Above it, name the largest suspect. On an exact tie keep the first label in canonical order, with intact first. Report intact acceptance, correct identification overall and per sensor, and the chance of flagging any change.

The previous DROID study exposed the false alarm problem. I explored the 90% rule on those development recordings. Both earlier development and test scenes are excluded from this comparison. Synchronized observations are assumed clean. The cutoff is conditional on these examples. Neither the future false alarm rate nor hardware reliability is guaranteed. This option only reports a label. It never discards a reading or modifies the predictive weights.

## How to separate observations

Use the [new index](droid_scenes.json) and [extraction rules](../../experiments/multimodal/droid_scenes.py). A scene is a lab and scene identifier. Different IDs might describe the same physical room. Discard the first 6,144 candidates in the earlier seeded order and exclude all their readable scene IDs and recording UUIDs. Skip missing metadata and duplicate recordings. Shuffle remaining scene groups with seed 385419. Within each group take the first two complete 48-frame clips where available. No model score enters these choices.

Of 804 remaining groups, 759 yielded at least one clip. Take one synchronized observation from the first recording of each of the first 192 usable groups for calibration. Choose one of 38 valid origins uniformly per recording, with seed 385420. The other 567 groups contribute 1,003 clips to the evaluation pool.

| Condition | Pairs | Selection |
| --- | ---: | --- |
| **Between scenes** | 283 | First clip per test scene, using the [original DROID pairing](../../experiments/multimodal/agreement_data.py) and dropping one unpaired scene |
| Same scene | 436 | Two different recordings of the same scene, wherever available |
| Time shift | 567 | First recording per scene, replacing one input with its value 19 samples away in the same clip |

For between-scene swaps, draw one origin in each quarter of the valid window as in the earlier test. Use the same rule for same-scene swaps with seed 385421. For time shifts draw four origins stratified in the first half, with seed 385422, and pair with the corresponding later origins. Test both directions and all three individual replacements. Time shifts can be invisible if the scene is static. The conditions share recordings and are reported separately.

Balance the intact and switched halves equally and the three sensors equally within the switched half. Resample complete pairs 20,000 times holding calibration fixed. The first condition is primary. The other two measure difficulty without the change of scenery. Separately, recheck the nine previously evaluated sources, using one intact observation per available development episode in each source to set the same rule. Those older comparisons are exploratory.

## Results

**Calibration reduced false alarms but did very little to identify a bad measurement.** Between scenes, the balanced score rose by 19.73 points [17.76, 21.69]. The calibrated check beat always accepting by only 4.84 points [3.53, 6.11]. Within scenes it did worse than accepting all readings. This check is unsuitable for automatically removing measurements from a model input.

[Fixed plan](https://github.com/tomdif/FiberJepa/blob/c1ef2eb/benchmarks/multimodal/reference.md) · [Scores, per-sensor counts and intervals](scores/reference.json) · [Prediction ledgers](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-reference.zip) · [Checksums](../artifacts/multimodal-reference.json) · [Evaluator](../../experiments/multimodal/reference_eval.py) · [Reconstruction](../../experiments/multimodal/reference_report.py)

| Test | Rule | Intact accepted | Any change flagged | Correct sensor identified | Balanced |
| --- | --- | ---: | ---: | ---: | ---: |
| Between scenes | Original | 22.97% | 93.57% | 47.25% | 35.11% |
| Between scenes | Reference | 92.71% | 30.96% | 16.96% | **54.84%** |
| Same scene | Original | 23.51% | 77.63% | 27.62% | 25.56% |
| Same scene | Reference | 93.09% | 7.20% | 2.71% | **47.90%** |
| Time shift | Original | 23.26% | 77.04% | 25.90% | 24.58% |
| Time shift | Reference | 93.14% | 7.11% | 2.43% | **47.79%** |

The fitted log ratio cutoff was 12.867. Between scenes, the calibrated check correctly named 36.9% of first-camera substitutions, 13.6% of second-camera substitutions and just 0.4% of arm substitutions. That gap and the same-scene result suggest a reliance on appearance. A shifted recording can contain little visible movement, so this comparison alone does not identify the cause. No ties occurred. Rounding stratified times to frames can repeat a few origins near the boundaries. This left 2,256, 3,484 and 4,498 distinct origins respectively. Resampling keeps those rows together.

On the previous nine sources the mean moved from 84.23% to 85.90%, a gain of 1.67 points [1.26, 2.12]. For each source use the first available intact development row per episode. Only DROID and SoundAct had positive cutoffs. Scores there rose from 48.48% to 60.81% and 91.41% to 94.14%, respectively. Earlier data informed the rule.

### Reproduce or use the optional check

```bash
python tools/artifacts.py fetch multimodal multimodal-agreement multimodal-relations multimodal-reference
python -m experiments.multimodal.reference_report
python -m pytest -q tests/test_reference.py
```

To repeat extraction and scoring, prepare the [original DROID archive](data.md), then run `python -m experiments.multimodal.droid_scenes` and `python -m experiments.multimodal.reference_eval` in a separate checkout with the predictor and readout. To try the decision rule, [attach the matching readout](relations.md#rechecking-earlier-sources) and provide your own verified examples. The application must ensure that model, sensor channels and conditions match. Only the sensor names and their order can be checked from the scores.

```python
from fiberjepa.reference import AgreementReference

# Each context is a batch of synchronized sensor observations.
rule = AgreementReference.fit(model.agreement(healthy_history))
labels = model.agreement(new_history)
indices = rule.decide(labels)
print([labels.labels[i] for i in indices.tolist()])
```
