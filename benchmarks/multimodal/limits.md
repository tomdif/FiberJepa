# Did stability depend on the gradient limit?

We observed that **all 26,624 updates** in each of the first two eleven-source runs had a pre-clipping norm greater than 1. The observed median was 3.91 for seed 0 and 4.03 for seed 42. We do not know whether clipping was necessary. A large gradient norm on its own does not imply a large parameter change with AdamW.

This additional study was chosen after the first two development results, before running these controls or scoring the multimodal test partitions. Keep the [original recipe](protocol.md) and its primary selection. Repeat `unified_s0` on the same GPU with the same training source revision, parameter initialization, learning rate, 26,624 steps, batch size, sampling and optimizer. Change only the global gradient norm threshold. Retain finite-value checks and the complete traces for any successful fit.

| Fit | Maximum norm | Question |
| --- | ---: | --- |
| `unified_s0` | 1 | Original training recipe |
| `limit8_s0` | 8 | What changes if we clip only larger gradients? |
| `limitfree_s0` | 1e30 | Does training remain finite if the bound never activates? |

The last run still measures the norm on every step. Check whether the bound actually activated before describing the outcome as unclipped. An invalid loss or norm stops the fit. Report an interruption and its step instead of changing the rate or retrying a failed recipe. A completed run still needs predictive evaluation.

Compare relative optimizer changes on the prespecified sample of steps, pre-clipping norms, clipped fraction, training losses, effective ranks and all predictive panels including speaker, camera and wearable controls. Compare the three seed-zero runs directly. This test does not determine an optimal clipping value, replicate across seeds or cover every wider model.

Use the [eleven-source command](README.md#training-on-eleven-sources) from [the original trainer](https://github.com/tomdif/FiberJepa/tree/64c8d45) with the name and `--clip` value above.
