# Unified v2 on prior evaluations

With a new camera image every five commands, **Unified v2 solved 3,046 of 3,072 turning attempts**. [Combined](../combined/history.md) solved 2,925. There were 141 gains and 20 losses. The largest improvement on that schedule was on turns. On the official short PushT draws v2 lost one solve and gained none. The same fits also ran on three other tasks without manual task selection.

[Design](regression.md) · [All first hits](regression.csv) · [Per-fit outcomes](regression.json) · [Actions and physics receipts](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-v2-regression.zip) · [Manifest](../../artifacts/unified-v2-regression.json)

## Matched repeats

The 53,850 attempts below use exactly the earlier cases. Gains and losses compare the same start, training seed and deadline. Three fits and several schedules reuse starts. These measurements describe behavior on previous draws. The [new outline](../outlines/protocol.md) and [changed command](../reversal/protocol.md) studies use different draws.

| Panel | Task | Interval | Limit | Attempts | Unified v2 | Combined | Gains | Losses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Public | TwoRoom | 5 | 50 | 900 | 900 | 900 | 0 | 0 |
| Public | Reacher | 5 | 50 | 900 | 900 | 900 | 0 | 0 |
| Public | Cube | 5 | 50 | 900 | 900 | 900 | 0 | 0 |
| Public | PushT | 5 | 50 | 900 | 893 | 894 | 0 | 1 |
| No history | TwoRoom | 5 | 50 | 900 | 900 | 900 | 0 | 0 |
| No history | Reacher | 5 | 50 | 900 | 900 | 900 | 0 | 0 |
| No history | Cube | 5 | 50 | 900 | 900 | 900 | 0 | 0 |
| No history | PushT | 5 | 50 | 900 | 892 | 894 | 0 | 2 |
| Cold start | TwoRoom | 5 | 50 | 150 | 150 | 150 | 0 | 0 |
| Cold start | Reacher | 5 | 50 | 150 | 150 | 150 | 0 | 0 |
| Cold start | Cube | 5 | 50 | 150 | 150 | 150 | 0 | 0 |
| Cold start | PushT | 5 | 50 | 150 | 150 | 150 | 0 | 0 |
| Reserved | TwoRoom | 5 | 50 | 192 | 192 | 192 | 0 | 0 |
| Reserved | Reacher | 5 | 50 | 192 | 192 | 192 | 0 | 0 |
| Reserved | Cube | 5 | 50 | 192 | 192 | 192 | 0 | 0 |
| Reserved | PushT | 5 | 50 | 192 | 187 | 187 | 1 | 1 |
| Later | PushT | 5 | 50 | 6144 | 6102 | 6099 | 9 | 6 |
| Elbow | Reacher | 5 | 50 | 3072 | 3035 | 3034 | 1 | 0 |
| Lifting | Cube | 5 | 50 | 3072 | 3071 | 3071 | 0 | 0 |
| Generated | PushT | 5 | 50 | 3072 | 3068 | 3024 | 46 | 2 |
| Public long | Cube | 5 | 30 | 150 | 150 | 150 | 0 | 0 |
| Public long | PushT | 5 | 90 | 150 | 148 | 148 | 2 | 2 |
| Public long | FourRoom | 5 | 210 | 150 | 150 | 150 | 0 | 0 |
| First transfer | PushT | 5 | 90 | 3072 | 3011 | 2997 | 36 | 22 |
| First transfer | FourRoom | 5 | 210 | 1536 | 1536 | 1536 | 0 | 0 |
| Later transfer | PushT | 5 | 90 | 2502 | 2461 | 2440 | 28 | 7 |
| Later transfer | FourRoom | 5 | 210 | 2568 | 2568 | 2568 | 0 | 0 |
| Turns | PushT | 5 | 90 | 3072 | 3046 | 2925 | 141 | 20 |
| Public long | Cube | 10 | 30 | 150 | 150 | 150 | 0 | 0 |
| Public long | PushT | 10 | 90 | 150 | 147 | 144 | 6 | 3 |
| Public long | FourRoom | 10 | 210 | 150 | 150 | 150 | 0 | 0 |
| First transfer | PushT | 10 | 90 | 3072 | 2987 | 2936 | 87 | 36 |
| First transfer | FourRoom | 10 | 210 | 1536 | 1536 | 1536 | 0 | 0 |
| Later transfer | PushT | 10 | 90 | 2502 | 2417 | 2400 | 60 | 43 |
| Later transfer | FourRoom | 10 | 210 | 2568 | 2568 | 2568 | 0 | 0 |
| Turns | PushT | 10 | 90 | 3072 | 2947 | 2875 | 165 | 93 |
| Public long | Cube | 10 + final | 30 | 150 | 150 | 150 | 0 | 0 |
| Public long | PushT | 10 + final | 90 | 150 | 148 | 144 | 6 | 2 |
| Public long | FourRoom | 10 + final | 210 | 150 | 150 | 150 | 0 | 0 |
| Turns | PushT | 10 + final | 90 | 3072 | 2946 | 2876 | 163 | 93 |

## Timing check

The final option splits the last ten commands into two blocks of five. It added three solves and lost four on turns versus v2's strict ten-command schedule. We checked 128,644 early requests across 3,522 pairs. The [prefix audit](prefix.json) found small changes on every Cube pair, with a maximum absolute difference of 0.002310. No other pair had a changed early request, and all first-hit records agreed up to the point where the extra image becomes available.

```bash
python -m experiments.shared.v2_repeat_report
python tools/artifacts.py fetch unified-v2-regression
python -m experiments.shared.v2_repeat_report --raw results/shared/v2-regression
```
