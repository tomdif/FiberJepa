# Which paths tolerate small measurement errors?

The [practice comparison](design.md) chose `pose` across both camera rates. A plan now competes on how well it works if the predicted T starts slightly to the left or right, higher or lower, and rotated in either direction. Path generation and the first 513 predictions stay unchanged. The last 128 predictions check the best 16 plans eight times each.

[Design before practice](https://github.com/tomdif/FiberJepa/tree/531c8e3/benchmarks/shared/uncertainty) · [Implementation](../../../fiber/uncertainty.py) · [All 27,648 grades](practice.csv) · [Complete score table](practice.json) · [Commands and replay checks](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-uncertainty.zip)

## Development results

Each row pools 128 archive pairs and 256 constructed pairs with three fits, for 1,152 attempts. For readability these counts weight each attempt equally. The selection rule gives both sources equal weight and uses both camera intervals. Mean commands include 90 for misses.

| Moves per image | Last round | By 25 | By 50 | By 90 | Mean commands |
| ---: | --- | ---: | ---: | ---: | ---: |
| 5 | Full search | 788 | 965 | 1,083 | 38.56 |
| 5 | Full search + boundary cost | 788 | 956 | 1,086 | 38.76 |
| 5 | Repeat unchanged estimates | 779 | 943 | 1,076 | 39.48 |
| 5 | Vary estimated pose | **819** | **978** | **1,099** | **37.36** |
| 10 | Full search | 697 | 703 | 1,024 | 48.68 |
| 10 | Full search + boundary cost | 693 | 700 | 1,048 | 48.83 |
| 10 | Repeat unchanged estimates | 706 | 711 | 1,044 | 48.29 |
| 10 | Vary estimated pose | **747** | **760** | **1,073** | **45.82** |

Only the first row for each interval omits the boundary cost. All ten-move rows use the same `long25` clock. Compared with the full search including that cost, checking the finalists gained 13 successes at five and 25 at ten. Repeating the nominal estimate alone lost ten and four, respectively. The selected setting shifts the two coordinates by 0.06 times the predicted scale and rotates by 0.06 radians. Give the original and the mean of the perturbed costs equal weight.

The largest gain over full search came at the slower image rate, where a bad choice takes longer to correct. This sample selected the setting from twelve options. It cannot establish a gain on new tasks. The next check uses [a fresh set](../response/cases.md) and the same settings for each fit.

## Verify

```bash
python -m experiments.shared.uncertainty_report
python tools/artifacts.py fetch unified-uncertainty
python -m experiments.shared.uncertainty_report --raw results/shared/uncertainty
```

The first command reconstructs every comparison from the CSV. The final command checks the released traces, policy metadata and replay receipts against it. Replaying physics also requires the [training environment and data](../unified.md), archive practice endpoints and rebuilt generated images.
