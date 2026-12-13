# Matched validation on the restricted training pool

A shared controller with no search solved **250 of 256**. Adding visual landmarks, a recent motion estimate and alternative-path scoring did not improve that total. Three configurations tied at 247. The most successful 25-command rule among these three was `paths`, which reached 246 by then. We retained the simple controller as a comparison throughout development.

[Every first hit](base.csv) · [Settings, training hashes and all deadlines](base.json) · [Model weights and commands](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-base.zip) · [Checksums](../artifacts/shared-base.json) · [Training design](design.md)

## Identical sources and update counts

Both fits used 1,337,626 frames in 11,993 source episodes. We checked the packed RGB, source IDs, eligible windows and action hashes against each other. Each fit used 32,000 updates of 128 windows, 32 per environment, with seed 0. The two architectures initialize different numbers of weights, so this design matches the training pool and sampling rule without assuming identical batches.

All 16 conditions ran on the same 64 validation starts in each environment. Both policies begin with zero action history. The metric is first success at or before the command limit. A miss costs 50 in the last column. The four environment columns count successes by 50. Each row uses the same control rule and weights across all environments.

| Policy and rule | TwoRoom | Reacher | Cube | PushT | By 25 | By 50 | Mean commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Simple, 25 commands | 64 | 51 | 64 | 58 | 196 | 237 | 20.75 |
| Simple, 25 without endpoint correction | 64 | 50 | 64 | 58 | 199 | 236 | 20.52 |
| Simple, five-command feedback | 64 | 60 | 64 | 59 | 245 | 247 | 16.43 |
| Simple, always look 25 ahead | 62 | 20 | 46 | 16 | 112 | 144 | 29.64 |
| Simple, shorter plans | 64 | 61 | 58 | 45 | 228 | 228 | 14.02 |
| **Simple, feedback without correction** | **64** | **63** | **64** | **59** | **247** | **250** | **16.20** |
| Extended, open | 64 | 53 | 64 | 57 | 200 | 238 | 20.15 |
| Extended, plain | 64 | 63 | 64 | 55 | 243 | 246 | 16.39 |
| Extended, recent | 64 | 62 | 64 | 56 | 245 | 246 | 16.43 |
| Extended, guide | 64 | 63 | 64 | 56 | 245 | 247 | 16.42 |
| Extended, short | 64 | 62 | 61 | 42 | 227 | 229 | 14.06 |
| Extended, correct | 64 | 63 | 59 | 41 | 225 | 227 | 14.36 |
| Extended, paths | 64 | 63 | 64 | 56 | 246 | 247 | 16.43 |
| Extended, rank | 64 | 63 | 61 | 56 | 243 | 244 | 16.76 |
| Extended, combine | 64 | 63 | 62 | 58 | 245 | 247 | 16.50 |
| Extended, rapid | 64 | 63 | 60 | 42 | 228 | 229 | 14.03 |

Simple uses [2,655,791 parameters](../../fiber/shared/direct.py). Extended uses [2,861,448](../../fiber/shared/model.py). Its [ten planning rules](../../fiber/shared/planner.py) vary recent visual feedback, horizon, endpoint correction, alternative path generation and the predicted control remaining at the end of a plan. A fixed 25-command lookahead at every new decision performs poorly. A decreasing lookahead from 25 down to five gives the model an explicit deadline.

These are **development** results. The 4,096 trajectories reuse the same 256 validation inputs as the [pilot](README.md). Other than task identity for batching and source validation, no task label reaches the shared controller. Scores do not establish deployment reliability or transfer to a new environment.

## Reproduce

```bash
python -m experiments.shared.series
python tools/artifacts.py fetch shared-base
python -m experiments.shared.series --raw
```

For new fits and simulator runs, prepare the [standard data](../../docs/standard.md#environment-and-data) including the 112-pixel caches, fetch `clear-models`, and start without existing weights or validation records.

```bash
source scripts/env.sh
python -m experiments.shared.fit --variant full
python -m experiments.shared.fit --variant plain
python -m experiments.shared.screen
python -m experiments.shared.develop --model models/shared/shared_plain_0.pt \
    --dest results/shared/development/shared_plain_0 --history cold
```
