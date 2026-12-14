# What helped the short-deadline controller?

With a camera update every five moves, Combined solved **5,030 of 6,144 pushes by move 25** (81.87%). Earlier Unified solved 4,744 (77.21%). On the same cases and three training seeds this is **+4.65 percentage points**. The simultaneous interval is +3.06 to +6.27 points. The controller retained performance within the predeclared tolerance on the four other tasks at both camera rates.

[Registered protocol](protocol.md) · [Practice decisions](design.md) · [Controller and weights](controller.md) · [Every attempt](outcomes.csv) · [Full curves and tests](summary.json) · [Command tapes](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-combined.zip) · [Hashes](../../artifacts/unified-combined.json)

This is the **visual control** experiment. It has separate weights and inputs from the [multimodal forecasting model](../../multimodal/README.md). These scores apply to a local, conditionally sampled simulator suite. They do not measure real hardware or rank JEPA architectures.

## Reading the differences

- **More useful training examples.** Keeping curve proposals and pose checks fixed, additional simulated outcomes raised 25-move success by 3.19 points at five commands per image and 3.30 points at ten. Changing the initial curves on its own or adding an estimated improvement direction had inconclusive effects.
- **Scheduling matters.** With ten commands between images, the earlier sparse controller solved only 45 of 6,144 pushes by 25. The pose variant already solved 4,459, before adding training or estimating actuator response. It changes the schedule to fit a 25-move attempt into three camera intervals and changes scoring. This bundled change accounts for most of the 74.89-point difference. By 90 moves the difference between Combined and earlier had narrowed to 6.56 points.
- **Response calibration.** Coupling the axes changes what a command does. By move 90, online correction improved on the same trained policy without correction by 19.29 points with five-command updates and 45.07 with ten. With the longer interval, Combined still solved only 29.38% of coupled pushes by move 25. The correction needs measurements to learn from.
- **Trade-offs remain.** On ordinary ten-command pushes, steering scored 4,691 early successes and Combined scored 4,646. The selection rule was fixed on practice data. On ten-command Cube, Combined missed one case in one fit. The earlier policy missed none.

## All conditions

The two push panels share 2,048 starts and goals. Each other panel has 512. The same three fits run on each case, giving 6,144 or 1,536 attempts per row. The last deadline is move 90 for pushes and TwoRoom, 210 for FourRoom and 50 for Reacher and Cube. Capped means charge misses the full budget. All 135,168 attempts were independently replayed in native physics.

| Panel | Image every | Policy | By 25 | By final deadline | Mean moves |
| --- | ---: | --- | ---: | ---: | ---: |
| push | 5 | earlier | 4,744 (77.21%) | 5,757 (93.70%) | 35.26 |
| push | 5 | pose | 4,855 (79.02%) | 5,911 (96.21%) | 33.63 |
| push | 5 | curves | 4,833 (78.66%) | 5,941 (96.70%) | 33.94 |
| push | 5 | trained | 5,029 (81.85%) | 5,946 (96.78%) | 32.61 |
| push | 5 | steered | 5,042 (82.06%) | 5,971 (97.18%) | 32.24 |
| push | 5 | combined | 5,030 (81.87%) | 5,947 (96.79%) | 32.61 |
| push | 10 | earlier | 45 (0.73%) | 5,397 (87.84%) | 51.38 |
| push | 10 | pose | 4,459 (72.57%) | 5,747 (93.54%) | 41.20 |
| push | 10 | curves | 4,443 (72.31%) | 5,746 (93.52%) | 41.26 |
| push | 10 | trained | 4,646 (75.62%) | 5,800 (94.40%) | 39.26 |
| push | 10 | steered | 4,691 (76.35%) | 5,812 (94.60%) | 38.80 |
| push | 10 | combined | 4,646 (75.62%) | 5,800 (94.40%) | 39.26 |
| coupled | 5 | earlier | 2,439 (39.70%) | 4,364 (71.03%) | 55.37 |
| coupled | 5 | trained | 2,469 (40.19%) | 4,681 (76.19%) | 54.07 |
| coupled | 5 | combined | 4,427 (72.05%) | 5,866 (95.48%) | 36.59 |
| coupled | 10 | earlier | 49 (0.80%) | 2,538 (41.31%) | 74.68 |
| coupled | 10 | trained | 939 (15.28%) | 2,414 (39.29%) | 77.12 |
| coupled | 10 | combined | 1,805 (29.38%) | 5,183 (84.36%) | 67.97 |
| tworoom | 5 | earlier | 0 (0.00%) | 1,536 (100.00%) | 57.11 |
| tworoom | 5 | combined | 0 (0.00%) | 1,536 (100.00%) | 57.10 |
| tworoom | 10 | earlier | 0 (0.00%) | 1,536 (100.00%) | 56.19 |
| tworoom | 10 | combined | 0 (0.00%) | 1,536 (100.00%) | 61.32 |
| fourroom | 5 | earlier | 0 (0.00%) | 1,536 (100.00%) | 131.26 |
| fourroom | 5 | combined | 0 (0.00%) | 1,536 (100.00%) | 131.27 |
| fourroom | 10 | earlier | 0 (0.00%) | 1,536 (100.00%) | 124.92 |
| fourroom | 10 | combined | 0 (0.00%) | 1,536 (100.00%) | 134.67 |
| reacher | 5 | earlier | 1,324 (86.20%) | 1,529 (99.54%) | 23.75 |
| reacher | 5 | combined | 1,324 (86.20%) | 1,529 (99.54%) | 23.75 |
| reacher | 10 | earlier | 279 (18.16%) | 1,332 (86.72%) | 34.60 |
| reacher | 10 | combined | 1,333 (86.78%) | 1,342 (87.37%) | 23.64 |
| cube | 5 | earlier | 1,535 (99.93%) | 1,536 (100.00%) | 15.99 |
| cube | 5 | combined | 1,535 (99.93%) | 1,536 (100.00%) | 15.99 |
| cube | 10 | earlier | 756 (49.22%) | 1,536 (100.00%) | 20.96 |
| cube | 10 | combined | 1,534 (99.87%) | 1,535 (99.93%) | 16.02 |

## Prespecified comparisons

The change is in percentage points for the first policy minus the second. Gains and losses count matched attempts. Resampling keeps all three training fits on each case together and preserves the registered strata. Intervals below use 100,000 bootstrap replicates and a Bonferroni correction across 22 comparisons. The [machine-readable report](summary.json) also lists ordinary 95% intervals and one-sided bounds for zero observed losses. “Preserved” uses the two-point tolerance and does not imply equality.

| Panel | Image every | Comparison | Move | Gains / losses | Change | Adjusted interval | Decision |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| push | 5 | combined vs earlier | 25 | 597 / 311 | 4.65 | 3.06 to 6.27 | Gain |
| push | 5 | combined vs earlier | 90 | 327 / 137 | 3.09 | 2.00 to 4.18 | Preserved |
| push | 5 | curves vs pose | 25 | 314 / 336 | -0.36 | -1.69 to 0.96 | Inconclusive |
| push | 5 | trained vs curves | 25 | 476 / 280 | 3.19 | 1.78 to 4.61 | Gain |
| push | 5 | steered vs trained | 25 | 298 / 285 | 0.21 | -1.04 to 1.46 | Inconclusive |
| coupled | 5 | combined vs trained | 25 | 2101 / 143 | 31.87 | 29.64 to 34.15 | Gain |
| coupled | 5 | combined vs trained | 90 | 1312 / 127 | 19.29 | 17.46 to 21.13 | Gain |
| tworoom | 5 | combined vs earlier | 90 | 0 / 0 | 0.00 | 0.00 to 0.00 | Preserved |
| fourroom | 5 | combined vs earlier | 210 | 0 / 0 | 0.00 | 0.00 to 0.00 | Preserved |
| reacher | 5 | combined vs earlier | 50 | 0 / 0 | 0.00 | 0.00 to 0.00 | Preserved |
| cube | 5 | combined vs earlier | 50 | 0 / 0 | 0.00 | 0.00 to 0.00 | Preserved |
| push | 10 | combined vs earlier | 25 | 4603 / 2 | 74.89 | 72.79 to 76.95 | Gain |
| push | 10 | combined vs earlier | 90 | 624 / 221 | 6.56 | 5.05 to 8.15 | Preserved |
| push | 10 | curves vs pose | 25 | 350 / 366 | -0.26 | -1.66 to 1.12 | Inconclusive |
| push | 10 | trained vs curves | 25 | 571 / 368 | 3.30 | 1.76 to 4.85 | Gain |
| push | 10 | steered vs trained | 25 | 342 / 297 | 0.73 | -0.55 to 1.99 | Inconclusive |
| coupled | 10 | combined vs trained | 25 | 1017 / 151 | 14.10 | 12.30 to 15.89 | Gain |
| coupled | 10 | combined vs trained | 90 | 2930 / 161 | 45.07 | 42.77 to 47.38 | Gain |
| tworoom | 10 | combined vs earlier | 90 | 0 / 0 | 0.00 | 0.00 to 0.00 | Preserved |
| fourroom | 10 | combined vs earlier | 210 | 0 / 0 | 0.00 | 0.00 to 0.00 | Preserved |
| reacher | 10 | combined vs earlier | 50 | 39 / 29 | 0.65 | -1.17 to 2.54 | Preserved |
| cube | 10 | combined vs earlier | 50 | 0 / 1 | -0.07 | -0.33 to 0.00 | Preserved |

## Audit

```bash
python -m experiments.shared.combined_lock verify
python -m experiments.shared.combined_report
python tools/artifacts.py fetch unified-combined
python -m experiments.shared.combined_report --raw results/shared/combined
```

The first report recomputes results from the CSV. The second also verifies the command and replay receipts against the registered inputs. [Other tasks and familiar starts](history.md) are a separate experiment.

## Secondary turn comparison

On the [256 reference cases](../turn_return/README.md#matched-reference-starts) and observation schedule, this policy solved **709/768** attempts by command 90 and 506 by command 25. Each case was evaluated with three fits. These are descriptive repeats. The original paired comparison used Late with last look. [Full breakdown](secondary.json) · [Regression protocol](regression.md)
