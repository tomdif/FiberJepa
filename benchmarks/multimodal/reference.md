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
