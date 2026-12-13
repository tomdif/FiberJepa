# Does disagreement between predictions help pick a push?

[Open-loop diagnosis](check.md) found that comparing two descriptions of the next frame helped flag large errors. Penalizing that disagreement during planning cost six successes in the main one-step check. Neither the reverse sign nor a simple motion control gave more than two extra successes.

[Decisions](../../../experiments/tempo/echo_trial.py) · [All starts](cases.csv) · [Counts](summary.json) · [Archive contents](../../artifacts/tempo-echo.json) · [Download trajectories](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-echo.zip)

The controller compares the predicted contact embedding with an encoding of its own predicted pose. It reranks the best 40 paths from each round of 192. `one`, `light` and `strong` change the penalty weight. `three` uses three steps. `contact` starts at predicted motion onset and `closing` applies only near the deadline. `zero` leaves the original costs intact. `reverse` rewards disagreement and `motion` uses travel as a control.

## Closed-loop results

These 18,720 development runs reuse 2,080 starts in [two draws](../development/README.md). Fit 0 of Tempo finished 988 of 1,120 on draw A and 845 of 960 on draw B by move 25. Each variant gets the same images at reset and 384 scored paths per move. Decisions can change every subsequent image. Compute time can differ.

| Variant | A by 25 | B by 25 | Both by 25 | Won / lost vs Tempo | By 30 | By 40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `zero` | 988 | 845 | 1833 | 0 / 0 | 1979 | 2046 |
| `one` | 980 | 847 | 1827 | 8 / 14 | 1973 | 2036 |
| `light` | 986 | 843 | 1829 | 3 / 7 | 1985 | 2047 |
| `strong` | 983 | 845 | 1828 | 9 / 14 | 1973 | 2027 |
| `three` | 982 | 843 | 1825 | 3 / 11 | 1975 | 2039 |
| `contact` | 986 | 847 | 1833 | 9 / 9 | 1981 | 2043 |
| `closing` | 987 | 844 | 1831 | 2 / 4 | 1985 | 2043 |
| `reverse` | 987 | 848 | 1835 | 6 / 4 | 1978 | 2046 |
| `motion` | 991 | 844 | 1835 | 6 / 4 | 1984 | 2053 |

The win and loss columns use the 25-command grade on paired starts. Later endpoints use the same path with an extension after move 25. In `summary.json` the separate `curve_vs_recovery` field pairs these paths with a controller that extends at 16. These comparisons are exploratory. Repeated use of these puzzles and selecting among many proposals can exaggerate gains.

A path may have high disagreement because it involves a difficult contact. Penalizing it also steers the planner away from useful pushes. Among 2,080 paired starts the one-step penalty changed actions in 1,941, gained eight completions and lost fourteen. Recognizing uncertainty and improving a decision with it are separate tests.

## Reproduce

From the repository root the first command checks the tables alone. To verify the underlying trajectories use the second block with the [simulation dependencies](../../../docs/push-t-pro.md#2-prepare-a-linux-environment). Remove `--verify-only` and choose a fresh output directory to run the controller again on CUDA.

```bash
python -m experiments.tempo.extra_report echo
```

```bash
python tools/artifacts.py fetch tempo-development tempo-pace tempo-models tempo-echo
python -m experiments.tempo.extra_report echo --root results
for draw in 572923 33460029; do
  python -m experiments.tempo.echo_trial --draw "$draw" --verify-only zero one light strong three contact closing reverse motion
done
```
