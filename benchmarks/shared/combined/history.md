# Combined on 53,850 previously drawn attempts

On the 3,072 turns with an extra final image, Combined solved **2,876** and the earlier policy solved 2,625. The net difference comes from 370 gains and 119 losses. On reserved short PushT cases the change went the other way, with two gains and five losses. These are descriptive repeats of tasks available during development. The [prospective comparison](protocol.md) uses different starting conditions.

[Design](regression.md) · [First hits](regression.csv) · [All paired comparisons and deadlines](regression.json) · [Commands and replay checks](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-regression.zip) · [File manifest](../../artifacts/unified-regression.json)

## Complete scorecard

Each row combines three fixed fits. The interval gives the number of commands per camera update. The final option takes another image with five commands left. The earlier controller uses the corresponding schedule. A dash means there is no matching earlier run. The rows repeat some initial states and should be interpreted separately.

| Panel | Task | Interval | Limit | Attempts | Combined | Earlier | Gains | Losses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Public | TwoRoom | 5 | 50 | 900 | 900 | 900 | 0 | 0 |
| Public | Reacher | 5 | 50 | 900 | 900 | 900 | 0 | 0 |
| Public | Cube | 5 | 50 | 900 | 900 | 900 | 0 | 0 |
| Public | PushT | 5 | 50 | 900 | 894 | 890 | 4 | 0 |
| No history | TwoRoom | 5 | 50 | 900 | 900 | 900 | 0 | 0 |
| No history | Reacher | 5 | 50 | 900 | 900 | 900 | 0 | 0 |
| No history | Cube | 5 | 50 | 900 | 900 | 900 | 0 | 0 |
| No history | PushT | 5 | 50 | 900 | 894 | 891 | 3 | 0 |
| Cold start | TwoRoom | 5 | 50 | 150 | 150 | 150 | 0 | 0 |
| Cold start | Reacher | 5 | 50 | 150 | 150 | 150 | 0 | 0 |
| Cold start | Cube | 5 | 50 | 150 | 150 | 150 | 0 | 0 |
| Cold start | PushT | 5 | 50 | 150 | 150 | 150 | 0 | 0 |
| Reserved | TwoRoom | 5 | 50 | 192 | 192 | 192 | 0 | 0 |
| Reserved | Reacher | 5 | 50 | 192 | 192 | 192 | 0 | 0 |
| Reserved | Cube | 5 | 50 | 192 | 192 | 192 | 0 | 0 |
| Reserved | PushT | 5 | 50 | 192 | 187 | 190 | 2 | 5 |
| Later | PushT | 5 | 50 | 6144 | 6099 | 6080 | 28 | 9 |
| Elbow | Reacher | 5 | 50 | 3072 | 3034 | 3034 | 0 | 0 |
| Lifting | Cube | 5 | 50 | 3072 | 3071 | 3071 | 0 | 0 |
| Generated | PushT | 5 | 50 | 3072 | 3024 | 3013 | 51 | 40 |
| Public long | Cube | 5 | 30 | 150 | 150 | 150 | 0 | 0 |
| Public long | PushT | 5 | 90 | 150 | 148 | 146 | 3 | 1 |
| Public long | FourRoom | 5 | 210 | 150 | 150 | 150 | 0 | 0 |
| First transfer | PushT | 5 | 90 | 3072 | 2997 | 2958 | 73 | 34 |
| First transfer | FourRoom | 5 | 210 | 1536 | 1536 | 1536 | 0 | 0 |
| Later transfer | PushT | 5 | 90 | 2502 | 2440 | 2432 | 62 | 26 |
| Later transfer | FourRoom | 5 | 210 | 2568 | 2568 | 2568 | 0 | 0 |
| Turns | PushT | 5 | 90 | 3072 | 2925 | 2809 | 227 | 111 |
| Public long | Cube | 10 | 30 | 150 | 150 | 150 | 0 | 0 |
| Public long | PushT | 10 | 90 | 150 | 144 | 138 | 12 | 6 |
| Public long | FourRoom | 10 | 210 | 150 | 150 | 150 | 0 | 0 |
| First transfer | PushT | 10 | 90 | 3072 | 2936 | — | — | — |
| First transfer | FourRoom | 10 | 210 | 1536 | 1536 | — | — | — |
| Later transfer | PushT | 10 | 90 | 2502 | 2400 | 2300 | 147 | 47 |
| Later transfer | FourRoom | 10 | 210 | 2568 | 2568 | 2568 | 0 | 0 |
| Turns | PushT | 10 | 90 | 3072 | 2875 | 2619 | 374 | 118 |
| Public long | Cube | 10 + final | 30 | 150 | 150 | 150 | 0 | 0 |
| Public long | PushT | 10 + final | 90 | 150 | 144 | 140 | 10 | 6 |
| Public long | FourRoom | 10 + final | 210 | 150 | 150 | 150 | 0 | 0 |
| Turns | PushT | 10 + final | 90 | 3072 | 2876 | 2625 | 370 | 119 |

## The last camera update

On turns, changing only Combined's last observation schedule yielded four gains and three losses. Most of the improvement over the earlier policy was already present with strict ten-command updates.

Across all 3,522 pairs we compared 156,010 requests through the point where the extra image could first matter. All 150 Cube histories showed at least one numerical difference, with a largest absolute coordinate change of 0.003175. No other panel changed an early request. **All first-hit records through this point agreed.** The [prefix audit](prefix.json) contains the differences. This measurement alone does not identify the source of the numerical changes.

## Verify the results

```bash
python -m experiments.shared.combined_replay_report
python tools/artifacts.py fetch unified-regression
python -m experiments.shared.combined_replay_report --raw results/shared/combined-regression
```
