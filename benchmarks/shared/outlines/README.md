# Contact prediction improved. Shape transfer remains weak.

With five moves per image, [Unified v2](../unified-v2/README.md) solved **2,915 of 3,072** new pushes with the standard T by move 25 (**94.89%**). On a short T and an L, it solved **98 of 3,072** (**3.19%**). All goals were produced by 25 legal commands. A large gain on familiar geometry did not carry over to other bodies.

[Protocol](protocol.md) · [Selection and simulator details](design.md) · [Every attempt](outcomes.csv) · [All curves, groups and tests](summary.json) · [Command tapes and replays](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-outlines.zip) · [SHA-256](../../artifacts/unified-outlines.json)

## What changed the result?

- **Contact prediction.** On the standard shape, replacing just the local predictor added 9.73 percentage points with five commands per view and 12.50 with ten. Full v2 added 10.35 and 12.37 points. The corresponding early gains on the two new shapes were inconclusive. At five commands per image the improvement on those shapes by move 90 was 1.82 points, from 121 to 177 successes.
- **Which trajectories are scored.** With the same number of forecasts and the standard body, the complete planner gained 9.05 points over geometric proposals and 15.17 over smooth paths at the faster camera rate. Removing the local term from scoring left only 45 early successes. The models still obtain visual measurements and use the same search budget. This is evidence for a useful learned local score on this task.
- **What the experiment cannot isolate.** Replacing projection onto a common command sum by clipping cost 0.98 and 1.07 points at the two rates. Both adjusted intervals cross zero. The result does not establish that exact projection is essential. This controller and the [multimodal model](../../multimodal/README.md) use different mechanisms and weights.
- **Seeing the board.** On tilted standard views, registering the image from its visible border raised five-move performance from 885 to 2,906 successes by move 25. With the same registration the earlier controller reached 2,551. The tilted new bodies still yielded only 122 early successes, despite a measurable gain over 33 without registration.
- **Other skills.** The registered preservation checks passed in both rooms, Reacher and Cube. The tolerance applies at the final deadline. It makes no statement about faster completion.

The next [silhouette study](../silhouettes/README.md) trains on more varied contact examples and tests fresh physical goals. Do not pool these results with that follow-up.

## Complete v2 results

Short T and L have different geometry and a different scale from the standard body. Sampling and minimum angle rules also differ, so the cross-panel gap is descriptive. Native and tilted presentations share the same cases. Each case runs under all three fits. The last budget is 90 commands for pushing and TwoRoom, 210 for FourRoom and 50 for both other skills. All 159,744 attempts, including controls, were independently replayed.

| Panel | Moves per view | Attempts | By move 25 | By final deadline |
| --- | ---: | ---: | ---: | ---: |
| standard | 5 | 3,072 | 2,915 (94.89%) | 3,059 (99.58%) |
| standard | 10 | 3,072 | 2,747 (89.42%) | 3,017 (98.21%) |
| short | 5 | 1,536 | 31 (2.02%) | 70 (4.56%) |
| short | 10 | 1,536 | 38 (2.47%) | 58 (3.78%) |
| corner | 5 | 1,536 | 67 (4.36%) | 107 (6.97%) |
| corner | 10 | 1,536 | 53 (3.45%) | 93 (6.05%) |
| tilt_standard | 5 | 3,072 | 2,906 (94.60%) | 3,056 (99.48%) |
| tilt_standard | 10 | 3,072 | 2,723 (88.64%) | 3,028 (98.57%) |
| tilt_short | 5 | 1,536 | 49 (3.19%) | 78 (5.08%) |
| tilt_short | 10 | 1,536 | 42 (2.73%) | 69 (4.49%) |
| tilt_corner | 5 | 1,536 | 73 (4.75%) | 128 (8.33%) |
| tilt_corner | 10 | 1,536 | 53 (3.45%) | 85 (5.53%) |
| tworoom | 5 | 1,536 | 0 (0.00%) | 1,536 (100.00%) |
| tworoom | 10 | 1,536 | 0 (0.00%) | 1,536 (100.00%) |
| fourroom | 5 | 1,536 | 0 (0.00%) | 1,536 (100.00%) |
| fourroom | 10 | 1,536 | 0 (0.00%) | 1,536 (100.00%) |
| reacher | 5 | 1,536 | 1,302 (84.77%) | 1,514 (98.57%) |
| reacher | 10 | 1,536 | 1,298 (84.51%) | 1,306 (85.03%) |
| cube | 5 | 1,536 | 1,531 (99.67%) | 1,531 (99.67%) |
| cube | 10 | 1,536 | 1,531 (99.67%) | 1,531 (99.67%) |

## All registered tests

The first and second success counts and discordant gains and losses count attempts. The difference is in percentage points. Each adjusted interval uses 100,000 bootstrap draws stratified by the registered group, resampling whole cases with the three fits together. The correction covers all 36 comparisons. The two-point preservation tolerance applies to the four additional skills. The report also gives ordinary intervals and one-sided bounds for zero observed losses. `novel` combines short T and L. `tilt_novel` combines their tilted views. `previous` is [Combined](../combined/README.md).

| Panel | Moves per view | Comparison | Deadline | First / second | Gains / losses | Change | Adjusted interval | Decision |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| standard | 5 | contact vs previous | 25 | 2896 / 2597 | 340 / 41 | 9.73 | 7.68 to 11.82 | Gain |
| standard | 5 | v2 vs previous | 25 | 2915 / 2597 | 366 / 48 | 10.35 | 8.14 to 12.60 | Gain |
| standard | 5 | v2 vs previous | 90 | 3059 / 3011 | 58 / 10 | 1.56 | 0.72 to 2.51 | Gain |
| novel | 5 | contact vs previous | 25 | 104 / 73 | 93 / 62 | 1.01 | -0.26 to 2.28 | Inconclusive |
| novel | 5 | v2 vs previous | 25 | 98 / 73 | 87 / 62 | 0.81 | -0.39 to 2.05 | Inconclusive |
| novel | 5 | v2 vs previous | 90 | 177 / 121 | 154 / 98 | 1.82 | 0.16 to 3.48 | Gain |
| standard | 5 | v2 vs geometric | 25 | 2915 / 2637 | 332 / 54 | 9.05 | 6.87 to 11.30 | Gain |
| standard | 5 | v2 vs smooth | 25 | 2915 / 2449 | 504 / 38 | 15.17 | 12.76 to 17.61 | Gain |
| standard | 5 | v2 vs clamp | 25 | 2915 / 2885 | 83 / 53 | 0.98 | -0.16 to 2.18 | Inconclusive |
| standard | 5 | v2 vs global | 25 | 2915 / 45 | 2870 / 0 | 93.42 | 91.57 to 95.15 | Gain |
| tilt_standard | 5 | v2 vs raw | 25 | 2906 / 885 | 2028 / 7 | 65.79 | 62.16 to 69.43 | Gain |
| tilt_standard | 5 | v2 vs aligned | 25 | 2906 / 2551 | 405 / 50 | 11.56 | 9.21 to 14.00 | Gain |
| tilt_novel | 5 | v2 vs raw | 25 | 122 / 33 | 113 / 24 | 2.90 | 1.73 to 4.13 | Gain |
| tilt_novel | 5 | v2 vs aligned | 25 | 122 / 70 | 104 / 52 | 1.69 | 0.49 to 2.99 | Gain |
| tworoom | 5 | v2 vs previous | 90 | 1536 / 1536 | 0 / 0 | 0.00 | 0.00 to 0.00 | Preserved |
| fourroom | 5 | v2 vs previous | 210 | 1536 / 1536 | 0 / 0 | 0.00 | 0.00 to 0.00 | Preserved |
| reacher | 5 | v2 vs previous | 50 | 1514 / 1514 | 0 / 0 | 0.00 | 0.00 to 0.00 | Preserved |
| cube | 5 | v2 vs previous | 50 | 1531 / 1531 | 0 / 0 | 0.00 | 0.00 to 0.00 | Preserved |
| standard | 10 | contact vs previous | 25 | 2751 / 2367 | 466 / 82 | 12.50 | 9.90 to 15.14 | Gain |
| standard | 10 | v2 vs previous | 25 | 2747 / 2367 | 478 / 98 | 12.37 | 9.73 to 15.07 | Gain |
| standard | 10 | v2 vs previous | 90 | 3017 / 2917 | 140 / 40 | 3.26 | 1.82 to 4.79 | Gain |
| novel | 10 | contact vs previous | 25 | 82 / 79 | 70 / 67 | 0.10 | -1.14 to 1.33 | Inconclusive |
| novel | 10 | v2 vs previous | 25 | 91 / 79 | 79 / 67 | 0.39 | -0.85 to 1.66 | Inconclusive |
| novel | 10 | v2 vs previous | 90 | 151 / 142 | 125 / 116 | 0.29 | -1.30 to 1.89 | Inconclusive |
| standard | 10 | v2 vs geometric | 25 | 2747 / 2464 | 374 / 91 | 9.21 | 6.87 to 11.59 | Gain |
| standard | 10 | v2 vs smooth | 25 | 2747 / 2124 | 676 / 53 | 20.28 | 17.42 to 23.23 | Gain |
| standard | 10 | v2 vs clamp | 25 | 2747 / 2714 | 136 / 103 | 1.07 | -0.59 to 2.73 | Inconclusive |
| standard | 10 | v2 vs global | 25 | 2747 / 44 | 2703 / 0 | 87.99 | 85.71 to 90.20 | Gain |
| tilt_standard | 10 | v2 vs raw | 25 | 2723 / 77 | 2648 / 2 | 86.13 | 83.69 to 88.44 | Gain |
| tilt_standard | 10 | v2 vs aligned | 25 | 2723 / 2351 | 484 / 112 | 12.11 | 9.38 to 14.88 | Gain |
| tilt_novel | 10 | v2 vs raw | 25 | 95 / 10 | 94 / 9 | 2.77 | 1.69 to 3.94 | Gain |
| tilt_novel | 10 | v2 vs aligned | 25 | 95 / 57 | 84 / 46 | 1.24 | 0.10 to 2.44 | Gain |
| tworoom | 10 | v2 vs previous | 90 | 1536 / 1536 | 0 / 0 | 0.00 | 0.00 to 0.00 | Preserved |
| fourroom | 10 | v2 vs previous | 210 | 1536 / 1536 | 0 / 0 | 0.00 | 0.00 to 0.00 | Preserved |
| reacher | 10 | v2 vs previous | 50 | 1306 / 1306 | 0 / 0 | 0.00 | 0.00 to 0.00 | Preserved |
| cube | 10 | v2 vs previous | 50 | 1531 / 1531 | 0 / 0 | 0.00 | 0.00 to 0.00 | Preserved |

## Reproduction

```bash
python -m experiments.shared.v2_lock outlines verify
python -m experiments.shared.v2_report outlines
python tools/artifacts.py fetch unified-outlines
python -m experiments.shared.v2_report outlines --raw results/shared/outlines
```

The second command reanalyzes the CSV without the larger download. The final command verifies the raw ledger against the registered fixtures before recomputing the report.
