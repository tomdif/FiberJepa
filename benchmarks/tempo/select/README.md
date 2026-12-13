# Can Fiber recognize the better opening?

A student learned from [eight attempts per start](../tournament/README.md). Here we put its choices in the loop. The best variant tied Tempo, trading **12 wins for 12 losses**.

[Decisions](../../../experiments/tempo/select_trial.py) · [All starts](cases.csv) · [Counts](summary.json) · [Archive contents](../../artifacts/tempo-select.json) · [Download trajectories](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-select.zip)

At each move Tempo draws two sets of 192 paths. The [student](../../../experiments/tempo/survivors.py) examines the predicted progress of the eight strongest candidates in the second set and estimates the distribution of arrival times. Favor earlier arrivals and penalize missing the remaining deadline. The score adjustment is measured relative to the original winner. Keep the same 384 proposals per move. The first action is executed and the whole process repeats on a fresh frame.

## Closed-loop results

These 24,960 development runs reuse 2,080 starts in [two draws](../development/README.md). Fit 0 of Tempo finished 988 of 1,120 on draw A and 845 of 960 on draw B by move 25. Each variant gets the same images at reset and 384 scored paths per move. Decisions can change every subsequent image. Compute time can differ.

| Variant | A by 25 | B by 25 | Both by 25 | Won / lost vs Tempo | By 30 | By 40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `steady` | 983 | 846 | 1829 | 11 / 15 | 1983 | 2049 |
| `mild` | 981 | 845 | 1826 | 9 / 16 | 1983 | 2048 |
| `force` | 981 | 844 | 1825 | 14 / 22 | 1993 | 2046 |
| `wide` | 984 | 849 | 1833 | 12 / 12 | 1987 | 2048 |
| `both` | 980 | 844 | 1824 | 11 / 20 | 1984 | 2045 |
| `launch` | 988 | 842 | 1830 | 12 / 15 | 1987 | 2047 |
| `middle` | 982 | 847 | 1829 | 8 / 12 | 1980 | 2035 |
| `finish` | 988 | 844 | 1832 | 2 / 3 | 1987 | 2047 |
| `time` | 979 | 847 | 1826 | 11 / 18 | 1978 | 2039 |
| `plain` | 985 | 845 | 1830 | 13 / 16 | 1985 | 2041 |
| `single` | 976 | 844 | 1820 | 8 / 21 | 1983 | 2048 |
| `parity` | 988 | 845 | 1833 | 0 / 0 | 1979 | 2046 |

The win and loss columns use the 25-command grade on paired starts. Later endpoints use the same path with an extension after move 25. In `summary.json` the separate `curve_vs_recovery` field pairs these paths with a controller that extends at 16. These comparisons are exploratory. Repeated use of these puzzles and selecting among many proposals can exaggerate gains.

`wide` looks at 32 candidates and uses weight 9. It changed at least one command through move 25 on 1,842 starts. On draw A it solved four fewer cases than Tempo and on draw B four more. `steady`, `mild` and `force` vary the weight on a shortlist of eight. `both` applies the score in both rounds. `launch`, `middle` and `finish` limit the intervention to particular amounts of remaining time. `time`, `plain` and `single` switch students. `parity` uses zero weight and reproduced all 2,080 strict decisions at the recorded precision.

The eight-attempt practice study could identify promising alternatives in hindsight. Selecting from predicted futures proved much harder. This experiment leaves open whether substantially different proposals could help.

## Reproduce

From the repository root the first command checks the tables alone. To verify the underlying trajectories use the second block with the [simulation dependencies](../../../docs/push-t-pro.md#2-prepare-a-linux-environment). Remove `--verify-only` and choose a fresh output directory to run the controller again on CUDA.

```bash
python -m experiments.tempo.extra_report select
```

```bash
python tools/artifacts.py fetch tempo-development tempo-pace tempo-models tempo-tournament-fits tempo-select
python -m experiments.tempo.extra_report select --root results
for draw in 572923 33460029; do
  python -m experiments.tempo.select_trial --draw "$draw" --verify-only steady mild force wide both launch middle finish time plain single parity
done
```
