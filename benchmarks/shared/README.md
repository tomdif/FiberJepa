# Can one Fiber policy handle several different tasks?

A [follow-up on smaller objects](silhouettes/results.md) raised the visual controller from 3.16% to **68.68%** by command 25, with a view every five commands. Most of the gain came from varied practice. All 125,952 attempts include replay checks.

In a [matched test of recovery](reversal/README.md), the adaptive estimator improved success by about 31 points among trials still open after a reversal became visible.

[Unified v2](outlines/README.md) reached 94.89% by move 25 on new goals with the standard T but only 3.19% on the two other bodies, at five commands per view.

The [combined controller study](combined/README.md) includes 135,168 independently replayed attempts. With a view every five moves, it reached 81.87% by move 25 on new PushT cases, up 4.65 points. The [multimodal model](../multimodal/README.md) is a separate forecasting experiment.

**[Unified](unified.md)** now solves **96.29%** of long PushT attempts and **100%** of FourRoom attempts in a [27,648-trial registered comparison](transfer/README.md). These results use 1,024 pushes and 512 opposite-quadrant routes with three training fits. Unified had a lower 75-command score than the short-cycle variant. See [the follow-up plan](deadlines/protocol.md) and [batch-one timings](../performance/README.md).

**[Fiber-JEPA Shared](policy.md)** combines two visual predictions in one 3.01M-parameter checkpoint. [Download the policy](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-policy.zip) and [run the CPU example](../../examples/shared.py). The first feasibility experiment below used a smaller model.

Across [three fits on familiar public starts](familiar.md), the same controller solved 3,583 of 3,600 attempts with earlier commands available and 3,588 when they were withheld. PushT rose from 631 to 886 solves in 900 attempts. The [first fit](familiar-first.md) remains available separately.

On the [longer public goals](horizon.md), Shared solved 150 of 150 on Cube and 98 on PushT, but just seven in FourRoom. The report includes a reset correction and every original attempt.

The [route and path experiments](routes/README.md) examine two follow-ups on development data. A learned distribution of detours reached 365 of 384 on long pushes, compared with 313 when switched off. Planning from an observed barrier map raised FourRoom success from 21 to 64 of 64 in a separate pilot.

The [development audit](discovery.md) traces the PushT failures to contact prediction and shows how the new policy handles them. All variants and failed controls are included.

The [confirmation protocol](confirmation/protocol.md) fixes 5,376 start and goal pairs, ten shared controller variants and a separate INTACT reference on generated scenes. [Draws and image hashes](confirmation/draws.csv) and the [replay procedure](confirmation/README.md) are public.

[Shorter independent tests](confirmation/results.md) now cover all 164,352 registered trials. A [separate check of Unified](transfer/short.md) found 94 recoveries and 75 losses by 50 commands, with remaining weaknesses on unseen resets and returns.

[New contact training](rollout/README.md) raised the isolated contact score’s first-choice success from 396 to 456 on 768 sets of existing practice paths. In 252 of the searches, every proposed path failed.

## First experiment

**One 2.66M-parameter model solved 247 of 256 validation cases from a standing start.** With the same controller and the same settings in all four simulators, it matched the specialists on three tasks and trailed by seven on PushT. This first experiment selected a rule on validation cases. The separate [matched training design](design.md) sets aside new episodes before comparing the next models.

[Inputs and protocol](design.md) · [Matched training on restricted sources](base.md) · [FiberOne method](one.md) · [Four-task INTACT comparison](peer.md) · [Every validation result](pilot.csv) · [Policy configurations and scores](pilot.json) · [Failure replays](pilot-misses.json) · [Download weights and every action](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-pilot.zip) · [Checksums](../artifacts/shared-pilot.json)

The [reset audit](families.md) found that all 64 development and all 64 reserved PushT episodes share a starting arrangement with the restricted pooled training set. The [additional panels](families.md#one-policy-trained-across-four-tasks) cover more arrangements.

## What is shared?

A single CNN reads the current scene and desired scene. It predicts a plan from the difference between their learned representations and five previous commands. A recurrent model predicts future representations under these moves. The first three visual coordinates are trained to follow the first three control coordinates. Every task uses one set of weights, including the proposal and prediction heads. No model input specifies the simulator or requested number of outputs. A thin [adapter](../../fiber/shared/interface.py) resizes images to 112 × 112, appends zeros to short action histories and discards unused outputs.

The [initial pooled model](../../experiments/shared/plain.py) learned from 1,477,421 training frames. It saw 24,000 equal-mix batches of 128 windows. One fit uses 2,655,791 parameters for all four tasks. The old separate neural policies have four independent checkpoints. The specialists also vary their image processing, training and planning by environment. These comparisons measure whole systems at different training and search costs. All four environments were represented in training.

## Starting without past actions

Each row uses the same 64 validation episodes per task. A start and an image 25 commands later define each goal. Each method gets up to 50 commands in the simulator. The last column charges 50 for a miss. The first two rows can change the model by task. Every other row uses the identical pooled checkpoint. Only the planning rule changes between rows.

| Control rule | TwoRoom | Reacher | Cube | PushT | By 25 | By 50 | Mean commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Separate neural weights | 64 | 43 | 64 | 58 | 197 | 229 | 20.70 |
| Specialists | 64 | 63 | 64 | 63 | 223 | 254 | 18.73 |
| Commit 25, correct endpoint | 64 | 53 | 64 | 56 | 201 | 237 | 20.03 |
| Commit 25 without correction | 64 | 55 | 64 | 56 | 203 | 239 | 19.79 |
| Shorten the remaining plan every five moves, correct endpoint | 64 | 62 | 64 | 56 | 244 | 246 | 16.58 |
| Always look 25 moves ahead | 62 | 31 | 46 | 18 | 112 | 157 | 29.18 |
| Start with a 15-move plan | 64 | 62 | 58 | 45 | 228 | 229 | 14.02 |
| **Shorten the plan every five moves, no correction** | **64** | **63** | **64** | **56** | **247** | **247** | **16.31** |

The last rule, `bare`, plans 25, 20, 15, 10 and 5 moves as it approaches a deadline. It executes five moves, then observes the actual scene again. If needed, it repeats this schedule once. Replanning with a fixed 25-step lookahead instead lost 90 successes. Asking the model to finish soon appears important. Final endpoint correction had little benefit on this panel.

When the controller could read the preceding five recorded actions, `bare` solved 249 of 256. The specialists solved 255 and separate neural policies solved 238. All variants, including unsuccessful ones, appear in the [score file](pilot.json). The 4,096 trials reuse the same 256 starts. They are exploratory and do not measure uncertainty across training seeds.

## What went wrong?

We [replayed](../../experiments/shared/misses.py) every failure from the last row after scoring. The analysis alone reads simulation state. The specialists missed the same one Reacher and one PushT case. The arm came within 0.0685 radians on its worse joint against a required 0.05. The missed PushT start had no detectable blue fingertip in the initial image. It never made contact.

On **all seven extra PushT misses**, by step 25 the fingertip was within 10 units of its target. The simulator requires combined fingertip and block position error below 20 and rotation error below 20° at the same time. The controller got the fingertip back but displaced the block incorrectly. Four of these blocks never met both block tolerances. Three did so for 5, 7 and 11 commands respectively, always with the fingertip too far away. The second 25 commands recovered none.

| Index | Source / start | Finger error at 25 | Block error at 25 | Angle error at 25 | Steps with block alone correct |
| ---: | --- | ---: | ---: | ---: | ---: |
| 7 | 4006 / 89 | 4.5 | 120.9 | 72.8° | 0 |
| 25 | 1615 / 75 | 327.5 | 0.0 | 0.0° | 50 |
| 32 | 2609 / 37 | 6.8 | 49.4 | 23.1° | 0 |
| 46 | 3986 / 50 | 2.3 | 29.1 | 0.5° | 0 |
| 50 | 2679 / 40 | 1.0 | 36.2 | 20.9° | 5 |
| 52 | 2500 / 49 | 1.7 | 11.7 | 25.1° | 7 |
| 53 | 2017 / 66 | 10.0 | 28.7 | 2.9° | 11 |
| 59 | 3430 / 45 | 4.5 | 63.6 | 43.9° | 0 |

The raw PushT trace columns are fingertip error, block position error, wrapped degrees, combined position error and the larger of the two normalized grading errors. Reacher columns are the two raw absolute joint errors and their wrapped equivalents. The first two are graded.

## Reproduce

For the pilot, no download is required to recount the compact tables. The next two commands verify the model and action archive and check all 4,096 trajectories against it.

```bash
python -m experiments.shared.pilot
python tools/artifacts.py fetch shared-pilot
python -m experiments.shared.pilot --raw
```

To run the simulators, prepare the [standard environment and data](../../docs/standard.md#environment-and-data). The validation sampler reads the restricted split files from `clear-models`. The separate baseline weights are in `development-models` and `standard-models`. For a fresh run use another checkout without the archived output files. The first run used [this source revision of the data loader](https://github.com/tomdif/FiberJepa/blob/088c6eb/experiments/shared/data.py). The newer loader takes the original training set by default.

```bash
source scripts/env.sh
python tools/artifacts.py fetch clear-models development-models standard-models
for task in tworoom reacher cube pusht
do
    python -m scripts.small_rgb "$task"
done
python -m experiments.shared.plain
python -m experiments.shared.develop --history both
python -m experiments.shared.specialists
python -m experiments.shared.misses --output results/shared/my-replays.json
```

For the next [joint training study](design.md), `python -m experiments.shared.fit` trains the extended policy on a smaller, restricted pool. The control uses `--variant plain` with the same training pool and update budget. These fits use a separate output path and held-out split.
