# Does remembering the last push help?

**Yes on these development puzzles.** With a changed grip and only 25 moves, ordinary Tempo completed 1,979 of 2,560 attempts (77.30%). A model that remembered discrepancies between predicted and observed motion completed 2,175 (84.96%). Teaching that model about both normal and tangential contact raised the count by three. We cannot separate such a small difference from variation across the 16 outline and camera groups.

[Design and inputs](../design.md) · [Every attempt](attempts.csv) · [Paired estimates](summary.json) · [Analysis](../../../experiments/slip/pilot_report.py) · [All 640 batches](https://github.com/tomdif/FiberJepa/releases/download/research-v1/slip-pilot.zip) · [Checkpoints](../../artifacts/slip-fits.json)

## Same starts and different grip

We repeated the same 640 starts at five fingertip and wall friction settings. The controller sees a camera image after every push. A hit requires the object to stay inside both tolerances for ten consecutive commands by move 25. We kept a single fit for each method. Each coefficient column shows hits out of 640. The last column pools the four changed settings and excludes the original 0.30.

| Predictor | 0.055 | 0.19 | 0.30 | 0.42 | 0.83 | Changed grip out of 2,560 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tempo | 433 | 539 | 564 | 551 | 456 | 1,979 (77.30%) |
| Mixed practice, no memory | 469 | 532 | 557 | 553 | 507 | 2,061 (80.51%) |
| Visual memory | 535 | 552 | 563 | 554 | 534 | 2,175 (84.96%) |
| Normal impulse | 535 | 558 | 563 | 553 | 535 | 2,181 (85.20%) |
| Normal and tangential impulse | 532 | 551 | 566 | 561 | 534 | 2,178 (85.08%) |
| Same impulse targets without extra embedding loss | 533 | 556 | 560 | 560 | 540 | 2,189 (85.51%) |
| Coefficient as a training target | 522 | 554 | 558 | 555 | 528 | 2,159 (84.34%) |
| Normal and tangential model with memory disabled at test | 447 | 534 | 564 | 551 | 463 | 1,995 (77.93%) |

These 25,600 attempts reuse 640 puzzles. All four changed coefficients differ from those seen in practice, but lie within the training range. All versions with a correction use the same frozen Tempo backbone. It already predicts future embeddings. The loss ablation applies only to the correction. The model called `pressure` learns normal impulse in simulator units. There is no physical pressure sensor or measurement of tensile force.

## Where the gains came from

At coefficient 0.055 visual memory gained a net 102 starts over Tempo, and at 0.83 it gained 78. Together those settings account for 180 of its 196 net additional completions. At the original setting the difference was one fewer completion.

| Change, first minus second | Gains | Losses | Points | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Mixed practice minus Tempo | 158 | 76 | +3.20 | +1.64 to +4.57 |
| Visual memory minus mixed practice | 151 | 37 | +4.45 | +3.05 to +5.94 |
| Both impulses minus visual memory | 46 | 43 | +0.12 | −0.51 to +0.78 |
| Both impulses minus normal alone | 44 | 47 | −0.12 | −0.90 to +0.59 |
| Both impulses minus same weights with memory disabled | 191 | 8 | +7.15 | +5.74 to +8.59 |
| Both impulses with versus without extra embedding loss | 42 | 53 | −0.43 | −1.02 to +0.16 |

The last two memory comparisons ask different questions. Removing memory after training leaves a predictor that expects context and gets zero. Training a model without memory gives it the chance to learn a compromise instead. Visual memory beat that trained compromise in all 16 groups. A stronger [friction readout](../forecast.md) from tangential supervision did not yield a clear improvement in control.

Intervals are exploratory paired percentile estimates from 20,000 resamples of whole groups with all starts and grips kept together. We inspected these trials during development. They motivate testing new outlines, views, coefficients and fits.

## Verify

The auditor requires identical opening observations, goals and calibration across all conditions. For each controller the first command must match across grips. Every batch stores the executed commands, simulator trajectories and observed poses. The runner replays the actions and checks the physical traces. The report independently recomputes hits and checks the archive hashes.

```bash
python -m experiments.slip.pilot_report
python tools/artifacts.py fetch slip-pilot
python -m experiments.slip.pilot_report --root results/slip/pilot
python -m experiments.slip.pilot --verify-only tempo static visual pressure shear motion label forget
```

The final command also needs the [simulation environment](../../tempo/protocol.md). Use a separate `--directory` with the [model weights](../forecast.md#verify) to generate fresh controller actions.
