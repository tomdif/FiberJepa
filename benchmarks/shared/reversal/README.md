# Can a controller recover when the motors change?

**Yes in this simulation.** Starting from identical histories, giving less weight to past measurements after an unexpected motion improved recovery by **31.87 percentage points** with a new image every five moves and **31.00 points** with one every ten. The corresponding gains over entire episodes were 8.33 and 21.19 points. Which number to use depends on whether the robot still needed to finish the push when the change was visible.

[Protocol](protocol.md) · [Case generation](design.md) · [Unified v2](../unified-v2/README.md) · [All 104,448 attempts](outcomes.csv) · [Curves and decisions](summary.json) · [Tapes and replays](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-reversal.zip) · [Checksums](../../artifacts/unified-reversal.json)

## Matched histories

These are [visual controller](../unified-v2/README.md) results with three training seeds. The policy estimates how commanded movements translate into observed movements. A motor change starts on command 41. It is first visible after command 45 or 50. Until then the paired controllers must have the same history of commands, measurements and estimator state. At that observation the paired variant switches to the [adaptive discount rule](../adaptation/design.md). No new network is trained during the episode.

| Moves per image | Starts still represented | Unfinished attempts | Ordinary solved | Switched rule solved | Gains / losses | Adjusted gain in points |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 469 | 891 | 466 | 750 | 303 / 19 | 31.87 [26.99, 36.76] |
| 10 | 836 | 2,090 | 313 | 961 | 674 / 26 | 31.00 [27.87, 34.23] |

This comparison conditions on still being unfinished at the common observation. The harder camera schedule leaves more trials unfinished, so its population differs. A reversal is one specific change to the simulated controls. Sensor failures, delays and physical damage could require different responses.

## From the beginning of the episode

Each row counts successes through move 90 on the same 1,024 fresh goals under three fits. Even with adaptation, the slower schedule leaves **1,126 of 3,072** reversing trials unsolved. The evidence for a gain is specific to a change within an episode. With fixed uneven gains or a fixed rotation, the adjusted intervals include zero. With the original commands the prescribed two-point preservation test passed.

| Control mapping | Moves per image | Adaptive solved of 3,072 | Success |
| --- | ---: | ---: | ---: |
| nominal | 5 | 3,050 | 99.28% |
| nominal | 10 | 2,964 | 96.48% |
| gain | 5 | 3,004 | 97.79% |
| gain | 10 | 2,736 | 89.06% |
| rotation | 5 | 2,968 | 96.61% |
| rotation | 10 | 2,737 | 89.10% |
| shift | 5 | 2,903 | 94.50% |
| shift | 10 | 1,946 | 63.35% |

## All twelve decisions

For the `common` rows the denominator is the unfinished count above. For every other row it is 3,072. The differences in percentage points use 100,000 stratified bootstrap replicates of whole cases and a simultaneous correction for twelve comparisons. The last two rows at each rate have different controls. `previous` uses the earlier checkpoint from the beginning. `paired` shares the same v2 weights and initial trajectory as `ordinary`.

| Panel | Moves per image | Comparison | Deadline | First / second | Gains / losses | Change | Adjusted interval | Decision |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| nominal | 5 | adaptive vs ordinary | 90 | 3050 / 3050 | 0 / 0 | 0.00 | 0.00 to 0.00 | Preserved |
| gain | 5 | adaptive vs ordinary | 90 | 3004 / 2995 | 21 / 12 | 0.29 | -0.23 to 0.85 | Inconclusive |
| rotation | 5 | adaptive vs ordinary | 90 | 2968 / 2975 | 29 / 36 | -0.23 | -1.01 to 0.52 | Inconclusive |
| shift | 5 | adaptive vs ordinary | 90 | 2903 / 2647 | 298 / 42 | 8.33 | 6.71 to 10.06 | Gain |
| shift | 5 | adaptive vs previous | 90 | 2903 / 2284 | 694 / 75 | 20.15 | 17.68 to 22.59 | Gain |
| common | 5 | paired vs ordinary | 90 | 750 / 466 | 303 / 19 | 31.87 | 26.99 to 36.76 | Gain |
| nominal | 10 | adaptive vs ordinary | 90 | 2964 / 2964 | 0 / 0 | 0.00 | 0.00 to 0.00 | Preserved |
| gain | 10 | adaptive vs ordinary | 90 | 2736 / 2746 | 30 / 40 | -0.33 | -1.11 to 0.42 | Inconclusive |
| rotation | 10 | adaptive vs ordinary | 90 | 2737 / 2744 | 36 / 43 | -0.23 | -1.07 to 0.59 | Inconclusive |
| shift | 10 | adaptive vs ordinary | 90 | 1946 / 1295 | 692 / 41 | 21.19 | 18.82 to 23.57 | Gain |
| shift | 10 | adaptive vs previous | 90 | 1946 / 1095 | 1048 / 197 | 27.70 | 24.51 to 30.89 | Gain |
| common | 10 | paired vs ordinary | 90 | 961 / 313 | 674 / 26 | 31.00 | 27.87 to 34.23 | Gain |

## Reproduction

```bash
python -m experiments.shared.v2_lock reversal verify
python -m experiments.shared.v2_report reversal
python tools/artifacts.py fetch unified-reversal
python -m experiments.shared.v2_report reversal --raw results/shared/reversal
```

The second command recomputes the comparisons from the local CSV. The last also audits the raw records and their independent simulation receipts. The [multimodal forecasting experiments](../../multimodal/README.md) have different inputs, weights and success criteria.
