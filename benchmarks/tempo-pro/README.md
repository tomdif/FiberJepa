# How soon does the T settle?

[Study plan](protocol.md) · [Registration](lock.json) · [First completed holds](first.csv) · [Results and intervals](summary.json) · [Grader and replay receipts](runs.json) · [Download all 24 runs](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-pro.zip)

The [original Push-T Pro evaluator](https://github.com/halcdev/jepa-dojo/tree/24f06e93ef572a6c72ff5e7ee66b9609aec57e1b/jepa_dojo/pusht_pro) gives a policy 300 commands. A win takes ten consecutive steps with the object's center and orientation within tolerance. The evaluator measures pose in the simulator. The policy sees only RGB. This check uses the familiar T and overhead view. The [new outline and camera study](../tempo/README.md) asks a different question.

## Official outcome

**Every controller solved 500 of 500 public test tasks in every fit.** Each run has a grader-reported Wilson interval of 99.2–100% and a 100% rate in every difficulty group. This includes the 239 long moves, 150 large turns and 155 goals near a wall on test. Groups overlap. The same ceiling held for all twelve development runs. Each row in [the full receipts](runs.json) contains the unmodified grader fields under `grade`, including group sizes, rate, interval and median. The official outcome gives no basis to rank these controllers.

## Speed on the same 500 test tasks

Each cell with three values lists fits **0** (primary), **42** and **3072**, in that order. The columns at 25, 30 and 40 count completed holds by that command. The hold itself uses ten samples, so a solution by 25 has to be in place by 16. Each fit repeats the same tasks. Medians follow the grader's lower-middle convention.

| Controller | By 25 | By 30 | By 40 | Median | Last success |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Earlier Pro](../pusht-pro/README.md) · archived | 248 / 251 / 242 | 411 / 413 / 413 | 492 / 490 / 489 | 26 / 25 / 26 | 65 / 68 / 70 |
| Contour | 378 / 371 / 372 | 401 / 395 / 400 | 419 / 412 / 415 | 23 / 23 / 23 | 202 / 112 / 127 |
| Tempo without routes | 437 / 435 / 432 | 475 / 472 / 471 | 488 / 488 / 487 | 22 / 22 / 22 | 45 / 46 / 105 |
| Tempo with pose-only dynamics | 443 / 437 / 440 | 477 / 475 / 477 | 490 / 487 / 488 | 22 / 21 / 21 | 55 / 55 / 113 |
| **Tempo** | **441 / 436 / 436** | 473 / 475 / 477 | 491 / 491 / 488 | 22 / 21 / 22 | 106 / 55 / 110 |

In the primary fit, Tempo completed the hold by command 25 on **441 tasks (88.2%)**. Contour did so on **378 (75.6%)**. Tempo gained 63 and lost none. For all three fits together Tempo reached 87.53% at 25, 95.00% at 30 and 98.00% at 40. The older Pro controller caught up by 40 (1,471 vs 1,470 of 1,500) and had a shorter worst case. These are times within the 300-command evaluation. All four new controllers use the same rolling recovery wrapper after 25 commands.

| Tempo minus control at 25 | Primary change in points [95% interval] | Mean over fits [95% interval] | Tasks better / worse / tied on mean |
| --- | ---: | ---: | ---: |
| Contour | +12.60 [9.80, 15.60] | +12.80 [10.27, 15.40] | 100 / 3 / 397 |
| No routes | +0.80 [−0.20, 2.00] | +0.60 [−0.20, 1.53] | 12 / 8 / 480 |
| Pose only | −0.40 [−1.40, 0.60] | −0.47 [−1.20, 0.20] | 8 / 12 / 480 |

The short-budget gain over Contour covers a package of changes, including additional training. There is no clear advantage here for explicit subgoals or for the contact model's embedding objective. The no-routes control removes both waypoint and predicted-state proposals. The pose-only contact model still uses the same action and timing teachers as Tempo. All four have 384 motion forecasts per decision. The archived row uses different training and search and is historical context.

## Development tasks

| Controller | By 25 | By 30 | By 40 | Median | Last success |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier Pro · archived | 261 / 257 / 262 | 405 / 420 / 420 | 487 / 489 / 492 | 25 / 25 / 25 | 91 / 60 / 52 |
| Contour | 388 / 387 / 382 | 414 / 408 / 412 | 427 / 425 / 430 | 23 / 23 / 23 | 83 / 137 / 87 |
| No routes | 439 / 442 / 439 | 475 / 478 / 480 | 491 / 493 / 491 | 21 / 21 / 21 | 71 / 48 / 45 |
| Pose only | 442 / 442 / 441 | 477 / 480 / 474 | 492 / 493 / 492 | 21 / 21 / 21 | 49 / 48 / 94 |
| Tempo | 439 / 442 / 443 | 474 / 481 / 478 | 494 / 493 / 493 | 21 / 21 / 21 | 62 / 46 / 46 |

At 25 the mean paired changes were +11.13 points [8.80, 13.53] against Contour, +0.27 [−0.40, 1.00] against no routes and −0.07 [−0.67, 0.60] against pose only. The [summary](summary.json) gives all thirteen cutoffs, counts, ties and uncertainty by split and fit. Intervals use 50,000 resamples of 500 task indices, keeping the fits together. These are nominal descriptive intervals. Both public splits were used earlier in this project. The [registered run](https://github.com/tomdif/FiberJepa/commit/e332c81) is a repeat evaluation on familiar tasks.

## Reproduce the checks

After [installation](../../README.md#try-it-on-cpu), the first command needs only the checked-in evidence. The next two fetch and regrade the traces on CPU. The archive contains the invocation, original JSON line, replay receipt and lossless numerical trace for each run. See the [file manifest](../artifacts/tempo-pro.json).

```bash
python -m experiments.tempo_pro.analyze
python tools/artifacts.py fetch tempo-pro
python -m experiments.tempo_pro.analyze --traces results/tempo-pro
```

Use the [Linux simulation setup](../../docs/push-t-pro.md#2-prepare-a-linux-environment) for a full physics replay. Use the exact relative path above for the published records. Each run's `policy_arg` names the temporary `stream.bin` file. The archive preserves those arrays inside `trace.npz` and replay reads the archive directly.

```bash
source scripts/pro_env.sh
python -m pip install -r requirements/contour.txt
python tools/artifacts.py fetch contour-models tempo-models
python -m experiments.tempo_pro.run replay
python -m experiments.tempo_pro.run run --root results/my-pro-check
```

For a new rollout use a fresh directory, as in the final command. Bitwise agreement across different GPU and library stacks is not guaranteed. The [replay](../../experiments/tempo_pro/run.py) starts again from the benchmark's public arrays, executes the proposed commands with zeroes after completion and checks all official measures. The [CPU analysis](../../experiments/tempo_pro/analyze.py) checks hashes, equal starting RGB and fitted geometry, proposed versus executed actions and the full sequence of physical pose errors. It found no discrepancies in 12,000 attempts.

The `records` array stores the visual state (15 columns), proposed command (2), estimated distance and angle, cost, braking and recovery flags. The `states` array stores the executed command (2), fingertip position (2) and velocity (2), block pose (3), distance and absolute angular residual in radians after each command. Time comes first, followed by task index. `at` is the first completed hold counted from one. All entries after a task's completion are padding for other tasks in its batch.
