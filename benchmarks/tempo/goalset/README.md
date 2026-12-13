# Should the model aim for the edge of the target?

Changing where the planner aims failed to improve its count by 25 on either development draw consistently. A mixed set tied Tempo overall but solved 16 different starts at the cost of 16 previous successes.

[Decisions](../../../experiments/tempo/goalset.py) · [All starts](cases.csv) · [Counts](summary.json) · [Archive contents](../../artifacts/tempo-goalset.json) · [Download trajectories](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-goalset.zip)

The proposal network sees a temporary aim point. `near` uses the nearest part of a disk around the target, measuring travel along the more constrained image axis. `through` asks for more travel and rotation than the task needs. `angle` shifts rotation alone, `slide` changes translation, and `lateral` shifts sideways. `mix` combines offsets for 48 first-round proposals and for continuations. `all` changes 72 first-round proposals. `start` or `later` limits the mix to one stage. `none` keeps the original aims. We grade and score every resulting path against the original target.

## Closed-loop results

These 20,800 development runs reuse 2,080 starts in [two draws](../development/README.md). Fit 0 of Tempo finished 988 of 1,120 on draw A and 845 of 960 on draw B by move 25. Each variant gets the same images at reset and 384 scored paths per move. Decisions can change every subsequent image. Compute time can differ.

| Variant | A by 25 | B by 25 | Both by 25 | Won / lost vs Tempo | By 30 | By 40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `none` | 988 | 845 | 1833 | 0 / 0 | 1979 | 2046 |
| `near` | 987 | 843 | 1830 | 13 / 16 | 1982 | 2036 |
| `through` | 981 | 845 | 1826 | 14 / 21 | 1968 | 2034 |
| `angle` | 984 | 843 | 1827 | 12 / 18 | 1976 | 2045 |
| `slide` | 986 | 843 | 1829 | 14 / 18 | 1984 | 2033 |
| `mix` | 988 | 845 | 1833 | 16 / 16 | 1979 | 2044 |
| `all` | 973 | 846 | 1819 | 14 / 28 | 1984 | 2047 |
| `start` | 982 | 844 | 1826 | 10 / 17 | 1970 | 2041 |
| `later` | 983 | 846 | 1829 | 14 / 18 | 1976 | 2036 |
| `lateral` | 986 | 843 | 1829 | 15 / 19 | 1975 | 2044 |

The win and loss columns use the 25-command grade on paired starts. Later endpoints use the same path with an extension after move 25. In `summary.json` the separate `curve_vs_recovery` field pairs these paths with a controller that extends at 16. These comparisons are exploratory. Repeated use of these puzzles and selecting among many proposals can exaggerate gains.

Aiming closer was appealing because the fingertip often runs out of travel. The nearest acceptable point for the object can still require a poor contact or leave too little room to finish rotating. Applying the mix to every initial learned proposal lost twice as many starts as it gained.

## Reproduce

From the repository root the first command checks the tables alone. To verify the underlying trajectories use the second block with the [simulation dependencies](../../../docs/push-t-pro.md#2-prepare-a-linux-environment). Remove `--verify-only` and choose a fresh output directory to run the controller again on CUDA.

```bash
python -m experiments.tempo.extra_report goalset
```

```bash
python tools/artifacts.py fetch tempo-development tempo-pace tempo-models tempo-goalset
python -m experiments.tempo.extra_report goalset --root results
for draw in 572923 33460029; do
  python -m experiments.tempo.goalset --draw "$draw" --verify-only none near through angle slide mix all start later lateral
done
```
