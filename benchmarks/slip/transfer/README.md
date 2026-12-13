# Visual memory helps when grip changes

**Remembering how an object moved raised success from 80.82% to 85.00% at unfamiliar grips.** Across 30,720 paired attempts it recovered 1,688 misses and lost 405 successes. The gain was 4.18 percentage points, with a multiplicity-adjusted interval of 3.48 to 4.91. The extra contact-impulse targets improved some [forecasts](../forecast.md) but gave no detectable further improvement in this control test.

[Pre-run registration](https://github.com/tomdif/FiberJepa/blob/e35eb40/benchmarks/slip/transfer/protocol.md) · [Protocol](protocol.md) · [All 291,840 trials](attempts.csv) · [All comparisons](summary.json) · [Physical traces](https://github.com/tomdif/FiberJepa/releases/download/research-v1/slip-transfer.zip) · [SHA-256 manifest](../../artifacts/slip-transfer.json) · [Analysis](../../../experiments/slip/surface_report.py)

## What can the controller see?

We held the goal and first observation fixed while varying friction between the object, fingertip and walls in Push-T Pro. Each controller had to produce the identical first command for all three coefficients. Later images could reveal unexpected sliding or turning. The visual memory summarizes the difference between the observed and predicted motion, and starts empty on every attempt. The controller never receives the coefficient, contact readings, physical state or a success flag. Some models use extra simulator labels during training.

This is an in-house [Tempo](../../tempo/results.md) study. Each method has 25 commands to get within 20 position units and 20° for ten consecutive observations. Entering for the first time after command 16 leaves too little time. The planner proposes and refines 192 routes at each decision and executes one command. This is a different environment, command schedule and success criterion from the [four-task shared policy](../../shared/policy.md).

## Held-out results

The panel has 128 new shape and camera groups, each with 40 starts. Each group uses one nominal coefficient of 0.3 and two previously untested coefficients, one in 0.04–0.24 and one in 0.40–0.95. Each learned addition has three fits. Tempo is a fixed reference with one run per start at each coefficient. The shifted column pools the lower and higher settings equally. Figures are percentages.

| Controller | Nominal | Lower | Higher | Shifted | Shifted successes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Tempo | 87.85 | 77.40 | 75.72 | 76.56 | 7,840 / 10,240 |
| Vary grip in practice, no memory | 86.55 | 79.75 | 81.89 | 80.82 | 24,828 / 30,720 |
| **Visual memory** | **87.60** | **85.21** | **84.78** | **85.00** | **26,111 / 30,720** |
| Add normal impulse targets | 87.55 | 85.10 | 84.67 | 84.89 | 26,077 / 30,720 |
| Add normal and tangential impulse targets | 87.71 | 84.97 | 84.69 | 84.83 | 26,060 / 30,720 |
| Both impulse targets, omit the additional future-code loss | 87.70 | 85.06 | 84.73 | 84.90 | 26,080 / 30,720 |
| Use the grip coefficient as a training target | 87.71 | 84.85 | 84.52 | 84.68 | 26,015 / 30,720 |

The frozen base in every row already learned a future visual representation. This experiment isolates only the incremental objectives. Each member of the visual-memory trio solved 8,702, 8,729 and 8,680 of 10,240 shifted cases respectively. Per-group and per-fit counts are in [summary.json](summary.json).

## Four registered comparisons

Each interval uses 100,000 paired bootstrap draws of the 128 entire groups. All starts, both changed settings and all fits stay together. The 98.75% intervals control the family error rate across four primary comparisons. Effects are percentage points, positive for the first method. Wins and losses count paired attempts.

| First minus second | Difference | Adjusted interval | Wins | Losses | Groups better / worse |
| --- | ---: | ---: | ---: | ---: | ---: |
| Visual memory minus no memory | +4.18 | +3.48 to +4.91 | 1,688 | 405 | 121 / 4 |
| Both impulse targets minus visual memory | −0.17 | −0.46 to +0.12 | 549 | 600 | 43 / 58 |
| Both impulse targets minus normal only | −0.06 | −0.34 to +0.22 | 555 | 572 | 50 / 59 |
| Additional embedding objective with both impulse targets | −0.07 | −0.34 to +0.21 | 526 | 546 | 49 / 64 |

Only the memory comparison cleared its threshold. The other intervals include zero, leaving small effects in either direction plausible. In the secondary comparisons, varying grip in training plus memory gained 8.43 points over the original Tempo reference. Each reference result is reused across fits for pairing and counted once in the sample total.

Of the 4,609 shifted visual-memory misses, 2,807 first entered too late, 1,753 never entered, and 49 entered by command 16 but could not complete the hold. Earlier arrival accounts for much of the remaining opportunity. The result is conditional on the chosen fits, simulator and grip distribution.

## Verification

All 7,296 batches passed physical replay in the scoring run. The analysis rebuilt the CSV from the downloaded records and matched the compact results. Verify locally with the repository environment.

```bash
python -m experiments.slip.surface_report
python tools/artifacts.py fetch slip-transfer
python -m experiments.slip.surface_report --traces results/slip/transfer
python -m experiments.slip.surface replay
```

The final step requires the [simulation environment](../../../docs/push-t-pro.md) and the pinned [Push-T Pro solver](../design.md). For training and weights see the [grip experiments](../README.md).
