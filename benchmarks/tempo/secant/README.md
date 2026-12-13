# Correcting commands from the first round of forecasts

Using the predicted contact code to select neighbors improved 11 starts but lost 13. Restricting updates to the last four decisions gained two overall. That comparison rests on four changed outcomes.

[Decisions](../../../experiments/tempo/secant.py) · [All starts](cases.csv) · [Counts](summary.json) · [Archive contents](../../artifacts/tempo-secant.json) · [Download trajectories](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-secant.zip)

Round one supplies 192 predictions. For each surviving path, we find nearby alternatives and fit a small ridge regression linking differences in predicted position and angle to differences in commands. We use that estimate to steer part of the second round. The original scorer chooses which planned push to execute.

`code` uses the contact representation to weight neighbors. `motion` and `action` use forecast motion or planned commands. `global` removes the contact weighting, `close` narrows the neighborhood, `mix` combines descriptors and `limit` compares poses at the last forecast time available. `last` activates only with four or fewer moves left to enter the target. `none` retains ordinary Tempo.

## Closed-loop results

These 18,720 development runs reuse 2,080 starts in [two draws](../development/README.md). Fit 0 of Tempo finished 988 of 1,120 on draw A and 845 of 960 on draw B by move 25. Each variant gets the same images at reset and 384 scored paths per move. Decisions can change every subsequent image. Compute time can differ.

| Variant | A by 25 | B by 25 | Both by 25 | Won / lost vs Tempo | By 30 | By 40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `none` | 988 | 845 | 1833 | 0 / 0 | 1979 | 2046 |
| `code` | 985 | 846 | 1831 | 11 / 13 | 1977 | 2039 |
| `motion` | 985 | 848 | 1833 | 14 / 14 | 1977 | 2039 |
| `action` | 981 | 846 | 1827 | 11 / 17 | 1976 | 2042 |
| `global` | 985 | 847 | 1832 | 8 / 9 | 1980 | 2040 |
| `close` | 981 | 843 | 1824 | 7 / 16 | 1978 | 2043 |
| `last` | 989 | 846 | 1835 | 3 / 1 | 1981 | 2045 |
| `limit` | 986 | 847 | 1833 | 10 / 10 | 1975 | 2039 |
| `mix` | 983 | 847 | 1830 | 13 / 16 | 1977 | 2034 |

The win and loss columns use the 25-command grade on paired starts. Later endpoints use the same path with an extension after move 25. In `summary.json` the separate `curve_vs_recovery` field pairs these paths with a controller that extends at 16. These comparisons are exploratory. Repeated use of these puzzles and selecting among many proposals can exaggerate gains.

The mapping can change abruptly when the fingertip starts or loses contact. The fitted local slope is only useful if the selected commands still encounter the same surface. No rule in this family improved the count by 40.

## Reproduce

From the repository root the first command checks the tables alone. To verify the underlying trajectories use the second block with the [simulation dependencies](../../../docs/push-t-pro.md#2-prepare-a-linux-environment). Remove `--verify-only` and choose a fresh output directory to run the controller again on CUDA.

```bash
python -m experiments.tempo.extra_report secant
```

```bash
python tools/artifacts.py fetch tempo-development tempo-pace tempo-models tempo-secant
python -m experiments.tempo.extra_report secant --root results
for draw in 572923 33460029; do
  python -m experiments.tempo.secant --draw "$draw" --verify-only none code motion action global close last limit mix
done
```
