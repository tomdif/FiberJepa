# Does learning from faster attempts improve the controller?

On both practice draws together, **none of the eight variants surpassed the original 1,833 finishes by command 25**. The fastest-tagged generator used throughout search recovered 16 misses and lost 19 successes. Improving the auxiliary contact prediction in training did not establish an advantage in control.

[Decisions](../../../experiments/tempo/rally_trial.py) · [All starts](cases.csv) · [Counts](summary.json) · [Archive contents](../../artifacts/tempo-rally.json) · [Download trajectories](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-rally.zip)

The [training study](../tournament/README.md) asks the generator to propose commands under two conditions. One asks for a path as fast as the quickest of eight attempts. The other asks for a path that arrives on time. Both are measured using visual estimates. At test time we ask for both, with the exceptions below. The controller receives the current and goal images, scores 192 candidates twice, issues one command and observes a new frame.

- `all` switches both the 72 learned initial proposals and the learned continuations to Rally. `start` switches only the first set, `split` switches 36 initial proposals and `tail` switches only continuations.
- `eager` raises both positive tags from one to 1.5, beyond training. `ordinary` asks for an on-time path without requiring it to be fastest.
- `action` omits the future embedding objective from proposal training. `pooled` omits relative speed and timeliness tags while retaining the embedding objective. Both replace all the learned proposals. Every condition retains the same underlying motion predictor and scoring rule.

## Closed-loop results

These 16,640 development runs reuse 2,080 starts in [two draws](../development/README.md). Fit 0 of Tempo finished 988 of 1,120 on draw A and 845 of 960 on draw B by move 25. Each variant gets the same images at reset and 384 scored paths per move. Decisions can change every subsequent image. Compute time can differ.

| Variant | A by 25 | B by 25 | Both by 25 | Won / lost vs Tempo | By 30 | By 40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `all` | 984 | 846 | 1830 | 16 / 19 | 1988 | 2046 |
| `start` | 974 | 848 | 1822 | 15 / 26 | 1977 | 2043 |
| `split` | 981 | 846 | 1827 | 14 / 20 | 1979 | 2035 |
| `tail` | 982 | 845 | 1827 | 13 / 19 | 1974 | 2043 |
| `eager` | 979 | 847 | 1826 | 15 / 22 | 1979 | 2043 |
| `ordinary` | 980 | 848 | 1828 | 16 / 21 | 1989 | 2041 |
| `action` | 982 | 844 | 1826 | 12 / 19 | 1974 | 2039 |
| `pooled` | 982 | 847 | 1829 | 16 / 20 | 1980 | 2047 |

The win and loss columns use the 25-command grade on paired starts. Later endpoints use the same path with an extension after move 25. In `summary.json` the separate `curve_vs_recovery` field pairs these paths with a controller that extends at 16. These comparisons are exploratory. Repeated use of these puzzles and selecting among many proposals can exaggerate gains.

Changing the initial proposals alone was particularly sensitive to the draw. That version lost fourteen finishes on A and gained three on B. Swapping [only the first decision](../opening/README.md) tests whether a shorter intervention helps.

## Reproduce

From the repository root the first command checks the tables alone. To verify the underlying trajectories use the second block with the [simulation dependencies](../../../docs/push-t-pro.md#2-prepare-a-linux-environment). Remove `--verify-only` and choose a fresh output directory to run the controller again on CUDA.

```bash
python -m experiments.tempo.extra_report rally
```

```bash
python tools/artifacts.py fetch tempo-development tempo-pace tempo-models tempo-tournament-fits tempo-rally
python -m experiments.tempo.extra_report rally --root results
for draw in 572923 33460029; do
  python -m experiments.tempo.rally_trial --draw "$draw" --verify-only all start split tail eager ordinary action pooled
done
```
