# Did stability depend on the gradient limit?

We observed that **all 26,624 updates** in each of the first two eleven-source runs had a pre-clipping norm greater than 1. The observed median was 3.91 for seed 0 and 4.03 for seed 42. This raised the question of whether clipping was necessary. A large gradient norm on its own does not imply a large parameter change with AdamW.

## Comparison fixed before fitting

This additional study was chosen after the first two development results, before running these controls or scoring the multimodal test partitions. Keep the [original recipe](protocol.md) and its primary selection. Repeat `unified_s0` on the same GPU with the same training source revision, parameter initialization, learning rate, 26,624 steps, batch size, sampling and optimizer. Change only the global gradient norm threshold. Retain finite-value checks and the complete traces for any successful fit.

| Fit | Maximum norm | Question |
| --- | ---: | --- |
| `unified_s0` | 1 | Original training recipe |
| `limit8_s0` | 8 | What changes if we clip only larger gradients? |
| `limitfree_s0` | 1e30 | Does training remain finite if the bound never activates? |

The last run still measures the norm on every step. Check whether the bound actually activated before describing the outcome as unclipped. An invalid loss or norm stops the fit. Report an interruption and its step instead of changing the rate or retrying a failed recipe. A completed run still needs predictive evaluation.

Compare relative optimizer changes on the prespecified sample of steps, pre-clipping norms, clipped fraction, training losses, effective ranks and all predictive panels including speaker, camera and wearable controls. Compare the three seed-zero runs directly. This test does not determine an optimal clipping value, replicate across seeds or cover every wider model.

## Results

**This seed completed all 26,624 updates without clipping.** The largest norm was 40.33, far below the inactive bound. Numerically, the three recipes behaved similarly in the size of their actual weight changes. The quality of their predictions differed.

[All outcomes](scores/limits.csv) · [Training records](training/limits.csv) · [Checkpoint identities](frozen/limits.json) · [Threshold 8 versus 1](scores/paired/limit8_s0_vs_unified_s0.json) · [No clipping versus 1](scores/paired/limitfree_s0_vs_unified_s0.json) · [Both weights and individual trials](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-limits.zip) · [Checksums](../artifacts/multimodal-limits.json)

| Limit | Clipped steps | Norm median / maximum | 99th percentile relative weight change | Final 256 mean loss | Effective rank, word / arm |
| --- | ---: | ---: | ---: | ---: | ---: |
| [1](training/unified_s0.txt) | 26,624 | 3.91 / 51.02 | 0.0951% | 1.211 | 14.34 / 15.59 |
| [8](training/limit8_s0.txt) | 1,969 | 3.76 / 59.04 | 0.0923% | 1.228 | 13.39 / 15.08 |
| [Inactive](training/limitfree_s0.txt) | 0 | 3.77 / 40.33 | 0.0883% | 1.244 | 13.45 / 14.82 |

All losses, measured norms and final weights were finite. There were 418 measurements of relative parameter change per fit. The [training guide](training/README.md) defines the rank of the predicted word and CRIA state embeddings and the scope of the memory measurement. Peak tensor allocations were 1.859 GiB for each run.

| Limit | Spoken decisions / 1,024 | Words / 11,005 | Sliding error | CRIA arm error | SoundAct arm error | New LIBERO, 8 / 40 options |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,006 | 10,294 | 10.72 mm | 6.88 mm | 35.83 mm | 40.22% / 1.86% |
| 8 | 1,007 | 10,313 | 10.55 mm | 7.49 mm | 37.17 mm | 38.59% / 7.61% |
| Inactive | 1,010 | 10,299 | 10.47 mm | 7.52 mm | 37.79 mm | 42.62% / 8.54% |

Removing clipping lowered cart error by 0.25 mm [0.18, 0.32]. It increased CRIA error by 0.64 mm [0.48, 0.80] with commands available, and increased SoundAct error by 1.96 mm [0.22, 3.60] with equal weight per recording. CRIA error without commands decreased from 9.16 to 8.49 mm. All these forecasts look eight samples ahead.

The four additional spoken successes amount to +0.39 percentage points [−0.29, +1.17] by group. The more noticeable change on unfamiliar LIBERO scenes came when the gallery also contained the 32 familiar descriptions. The inactive limit raised retrieval from 24 to 110 correct out of 1,288, a difference of +6.68 points [+4.74, +8.70] by demonstration. Among just the eight new descriptions, the difference was +2.41 points [−3.65, +8.39]. This is weak open-gallery retrieval under either recipe. Another seed or a new set of tasks could behave differently.

Intervals are unadjusted paired 95% intervals over evaluation units. The model choice stays fixed. This single comparison shows that finite training at Small was possible without gradient clipping. It does not settle the choice for different scales or learning rates.

## Reproduce

After fetching the [primary evidence](results.md#verify-the-evidence), run

```bash
python tools/artifacts.py fetch multimodal-limits
python -m experiments.multimodal.tables limits
python -m experiments.multimodal.stability limits --verify-traces
```

Use the [eleven-source command](README.md#training-on-eleven-sources) from [the original trainer](https://github.com/tomdif/FiberJepa/tree/64c8d45) with the name and `--clip` value above.
