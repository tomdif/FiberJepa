# What matters about the command path?

**Keeping command order mattered much more than the choice of coordinates.** All four ordered encodings solved between 1,005 and 1,011 of the same 1,024 simulated spoken decisions. Keeping only the mean solved 746. The earlier mean-only comparison removed information that every ordered version could use.

[Original question](protocol.md) · [Frozen runs](frozen/ordered.json) · [Complete results](scores/ordered.csv) · [Earlier fits](scores/shared.csv) · [Matched comparisons](scores/paired) · [Download weights and ledgers](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-ordered.zip) · [Archive inventory](../artifacts/multimodal-ordered.json)

## What stayed fixed

Use the eleven-source model on the same RTX PRO 6000, seed 0, 4,436,016 parameters, training windows, masks, optimizer, learning rate and 26,624 updates. Each fit sees the commands up to its own prediction horizon. Every training horizon fits within eight command slots. Use the same measured sensor history and model size for the [command projection](../../fiber/multimodal/actions.py) and [numeric response](../../fiber/multimodal/response.py). The same final checkpoint from each run serves every evaluation. These fits are independent training runs with matching initialization.

A time-ordered sequence divided by the square root of its length and the full cosine representation carry the same total energy on these horizons. The cosine basis splits out the mean. Both carry enough information to reconstruct the sequence. Signed area is a deterministic feature of relative order between pairs of command coordinates. Making that feature explicit can affect learning even though it adds no new observations. Disabling an input leaves its weights present but inactive.

## Fixed test and transfer

Rates are top-one accuracy or correct ordering. The cart and CRIA columns are errors after eight samples, in millimeters. Lower error is better. The spoken choice uses four utterance and room combinations per group. The higher-friction cart test changes the contact law. The new CRIA tasks use the original setpoint convention.

| Commands provided | Spoken decisions | Cart order | Cart error | Order, more friction | Error, more friction | CRIA | CRIA, new tasks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean only | 746 | 50.00% | 15.34 | 50.00% | 20.75 | 6.91 | 8.00 |
| Chronological | 1,005 | 73.96% | 10.67 | 69.84% | 15.02 | 7.40 | 8.09 |
| Chronological and area | 1,011 | 75.38% | 10.58 | 71.30% | 15.10 | 7.38 | 8.08 |
| Cosine | 1,008 | 74.01% | 10.76 | 70.18% | 15.25 | 6.88 | 7.93 |
| **Cosine and area, primary** | **1,006** | **74.40%** | **10.72** | **70.76%** | **15.04** | **6.88** | **7.52** |

### Compare the two bases with area held fixed

The [chronological and area fit minus the primary](scores/paired/unified_area0_vs_unified_s0.json) gave the following paired differences.

- Spoken choices rose by 0.49 percentage points [−0.39, 1.46] across room groups. The corresponding interval across speakers was [−0.39, 1.45]. Five room groups improved and three declined.
- Correct cart ordering rose by 0.98 points [0.27, 1.68] at the original friction. Position RMSE fell by 0.132 mm [0.055, 0.207]. At higher friction the ordering difference was +0.54 points [−0.20, 1.27].
- CRIA position error increased by 0.50 mm [0.33, 0.68] on the main test and 0.55 mm [0.43, 0.68] on the new tasks. With area absent, [the cosine fit](scores/paired/unified_cos0_vs_unified_raw0.json) also had lower main CRIA error than chronological input by 0.52 mm [0.36, 0.68].

### What does an explicit area contribute?

With [chronological commands](scores/paired/unified_area0_vs_unified_raw0.json), adding area improved cart ordering by 1.42 points [0.37, 2.49] on the ordinary split and 1.46 [0.34, 2.59] under more friction. With [cosine coordinates](scores/paired/unified_cos0_vs_unified_s0.json), the same comparisons in the direction of adding area gave +0.39 [−0.63, 1.39] and +0.59 [−0.51, 1.66]. An explicit area feature did not give a consistent advantage across all tasks.

Each comparison uses one matched training seed. The intervals resample evaluation groups, leaving training variation outside the interval. These are descriptive 95% intervals across many related metrics. The [primary](results.md) stays fixed. Further evidence would require repeats of the alternatives on new tasks. Results from this study say nothing about the separate [sensor path extension](paths.md).

## Reproduce

Use the [eleven-source recipe](README.md#training-on-eleven-sources) from [7c313fc](https://github.com/tomdif/FiberJepa/tree/7c313fc), which matches the [source digests](frozen/ordered.json), changing `--name` and `--coordinates` to `unified_raw0 raw`, `unified_cos0 cosine` or `unified_area0 raw_area` respectively. The original `unified_s0` uses `fiber`. For a check from the published predictions, fetch the [primary evidence](results.md#verify-the-evidence) first, then run the following.

```bash
python tools/artifacts.py fetch multimodal-ordered
python -m experiments.multimodal.freeze ordered
python -m experiments.multimodal.tables ordered
```
