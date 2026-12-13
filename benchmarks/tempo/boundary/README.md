# How much time would a better sequence need?

On 1,120 familiar puzzles, Tempo fit 0 completed 988 holds in the first 25 commands. We tried to solve **each of the other 132** with full access to the simulator, true initial states, goals, previous attempts and outcomes. Replaying successful sequences from reset gives a lower bound on how many puzzles admit solutions. This cannot prove the other puzzles impossible or predict how many a controller will solve from images.

[All 132 misses](misses.csv) · [Counts and travel bins](results.json) · [Search](../../../experiments/tempo/boundary.py) · [Regrade](../../../experiments/tempo/boundary_report.py) · [Commands and poses](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-boundary.zip)

[Additional searches from reset](beam.md) later found two more strict solutions. They also found paths for the last corner case by move 39 and measured how quickly those paths break under command noise. The table below retains the original search results.

## Did the search find working commands?

| Command limit | Latest entry | Solutions found among the 132 | Demonstrated solutions among all 1,120 | Tempo with the original first 25 commands |
| ---: | ---: | ---: | ---: | ---: |
| 25 | 16 | 36 | 1,024 (91.43%) | 988 (88.21%) |
| 26 | 17 | 72 | 1,060 (94.64%) | 1,030 (91.96%) |
| 27 | 18 | 94 | 1,082 (96.61%) | 1,050 (93.75%) |
| 28 | 19 | 110 | 1,098 (98.04%) | 1,057 (94.38%) |
| 29 | 20 | 119 | 1,107 (98.84%) | 1,059 (94.55%) |
| 30 | 21 | 127 | 1,115 (99.55%) | 1,061 (94.73%) |
| 34 | 25 | 131 | 1,119 (99.91%) | 1,075 (95.98%) |

Columns three and four use hindsight. The last column measures an RGB policy that resumes planning only after command 25. An [earlier recovery controller](../development/README.md) reopens the horizon nine moves sooner. All three columns concern the same development problems, with the same ten-step hold, center tolerance and angle tolerance. A command takes 0.1 simulated seconds. Each additional command can create an opportunity for a different approach from the very first move.

The earlier RGB trials contain valid strict solutions for 30 misses. Adding the older simulator-assisted searches raises that to 35. New optimization finds one more, at pair 16, task 29 using zero-based indices. There the repaired run starts moving the object at command nine, one later than the original. It still completes at 25, one earlier than the resumed policy. Early contact alone is an incomplete measure of a good approach.

We could demonstrate **no** solution by 25 for any of the 55 misses with [estimated travel](../development/README.md#how-much-time-is-available) above 650. This estimate approximates reaching a suitable side and pushing the object. It is not a constraint imposed by the simulator.

## Method

1. Keep a portfolio of all 108 pilot runs and 28 follow-up runs on this draw. Include the earlier simulator, pose and partial-trajectory diagnostics. Select a successful 25-command record if one exists. Use the command arrays from the archive as initial directions in the remaining cases.
2. Optimize the state at the last possible entry, starting with 16 moves. Keep 24 parent sequences. Try local changes, stroke timing shifts, swaps between parents and joint saturation. Every third round, estimate how terminal position and angle change when varying each command component. Vary saturated commands toward the allowed interval. Use three bounded least-squares updates and multiple step sizes to propose new commands. The local derivatives can be inaccurate when contact changes.
3. Every 12 rounds, try nine legal braking commands after the current leader. Evaluate the actual hold using the simulator. Keep the first success. At 25 commands allow up to 192 rounds. On unresolved cases extend the horizon by one command at a time, up to 34. Add variants of the previous finalist with each possible single insertion and allow up to 48 rounds per budget.
4. Store the full final sequence attempted for every searched budget, including failures. Independently replay all commands and require exact equality of the post-command poses. The CPU audit recomputes the grade, checks the order of the searches and compares the earlier successful paths byte for byte. A failure at a budget reflects the limits of this search. The procedure only checks a small fraction of possible sequences. No hindsight solution, path, action or label from this study is used to fit the controller.

The CSV columns `baseline_gap` and `search_gap` give the smallest multiplier of both tolerance limits that would cover a ten-frame window in the original and searched 25-command paths. A value of 1 or less meets the original rule. The median fell from 3.08 to 2.03. The columns ending in `_contact` record the first object displacement above 0.5 board units or 0.01 radians, a proxy for contact. Negative step values indicate that the event did not occur. `budget_searched` gives the last attempted budget. `hold` is the first completion of the successful sequence, if any. `resumed_hold` uses the separate continuous run extended to 100 commands.

## Verify

The first command rechecks the compact tables. The remaining commands download the three source collections and the new records, then recompute the results.

```bash
python -m experiments.tempo.boundary_report
python tools/artifacts.py fetch tempo-development tempo-followup tempo-diagnostics tempo-boundary
python -m experiments.tempo.boundary_report --root results
```

For physical replay and a new run, use the [simulation environment](../README.md#run-the-comparison). The first command checks the published states exactly. The second performs a new search in an empty directory. Floating-point differences across devices can change the selected routes.

```bash
python -m experiments.tempo.boundary --verify-only
python -m experiments.tempo.boundary --directory results/my-boundary
```
