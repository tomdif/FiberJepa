# Moving the fingertip sideways without slowing the approach

Each way of moving a contact sideways lost at least as many successes as it gained by 25. Even the version free to change both command axes gained nine and lost twelve.

[Decisions](../../../experiments/tempo/rail.py) · [All starts](cases.csv) · [Counts](summary.json) · [Archive contents](../../artifacts/tempo-rail.json) · [Download trajectories](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-rail.zip)

Some approaches run one coordinate of the command near its limit. `side` stays on the same schedule along that coordinate at every step and uses available capacity on the other axis to shift the contact. `free` also changes the faster coordinate. `turn` biases the direction using predicted angular error. `back` tries to undo the extra motion after contact. `small` and `wide` vary the spread and the number of replacements. `glide` and `late` shift the timing of the correction. `none` preserves ordinary Tempo.

## Closed-loop results

These 18,720 development runs reuse 2,080 starts in [two draws](../development/README.md). Fit 0 of Tempo finished 988 of 1,120 on draw A and 845 of 960 on draw B by move 25. Each variant gets the same images at reset and 384 scored paths per move. Decisions can change every subsequent image. Compute time can differ.

| Variant | A by 25 | B by 25 | Both by 25 | Won / lost vs Tempo | By 30 | By 40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `none` | 988 | 845 | 1833 | 0 / 0 | 1979 | 2046 |
| `side` | 982 | 845 | 1827 | 9 / 15 | 1977 | 2036 |
| `free` | 986 | 844 | 1830 | 9 / 12 | 1973 | 2039 |
| `turn` | 981 | 846 | 1827 | 12 / 18 | 1978 | 2042 |
| `back` | 980 | 842 | 1822 | 10 / 21 | 1980 | 2033 |
| `small` | 982 | 847 | 1829 | 9 / 13 | 1977 | 2041 |
| `wide` | 985 | 842 | 1827 | 11 / 17 | 1988 | 2049 |
| `glide` | 979 | 848 | 1827 | 13 / 19 | 1978 | 2035 |
| `late` | 981 | 846 | 1827 | 9 / 15 | 1984 | 2040 |

The win and loss columns use the 25-command grade on paired starts. Later endpoints use the same path with an extension after move 25. In `summary.json` the separate `curve_vs_recovery` field pairs these paths with a controller that extends at 16. These comparisons are exploratory. Repeated use of these puzzles and selecting among many proposals can exaggerate gains.

There was room to vary proposals, but the planner did not turn that freedom into a consistent gain. The widest version changed 1,977 trajectories by 25, gained 11 successes and lost 17. It finished three more by 40 than the unchanged controller.

## Reproduce

From the repository root the first command checks the tables alone. To verify the underlying trajectories use the second block with the [simulation dependencies](../../../docs/push-t-pro.md#2-prepare-a-linux-environment). Remove `--verify-only` and choose a fresh output directory to run the controller again on CUDA.

```bash
python -m experiments.tempo.extra_report rail
```

```bash
python tools/artifacts.py fetch tempo-development tempo-pace tempo-models tempo-rail
python -m experiments.tempo.extra_report rail --root results
for draw in 572923 33460029; do
  python -m experiments.tempo.rail --draw "$draw" --verify-only none side free turn back small wide glide late
done
```
