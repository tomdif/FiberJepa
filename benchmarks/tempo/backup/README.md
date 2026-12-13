# When should the planner give up on arriving by move 16?

On 2,080 familiar starts, a conservative switch kept all 1,833 successes by command 25 and completed **2,051 by command 30 (98.61%)**. That is 13 wins and five losses by 30 relative to [Spin](../brake/). It lost one by 40. A more aggressive rule gained another three by command 30 while dropping two by 25. All results here use development fit 0.

[Timing rules](../../../experiments/tempo/backup.py) · [Paired changes](comparison.json) · [Full curves](summary.json) · [12,480 attempts](cases.csv) · [Command and observation records](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-backup.zip)

## The decision

A controller that needs ten consecutive qualifying poses must enter by move 16 to finish by 25. Continuing to sprint when the chance of timely arrival looks remote can leave the object in a poor position. The agent can aim for a later entry while the scorer keeps the original deadline. Every trial still receives a separate grade for 25, 30 and 40 commands.

The time predictor estimates the probability of reaching the goal in the remaining time. These values are thresholds on a model output. They are not measured probabilities of completing a ten-step hold. All rules use the same models, Spin brake, data and 384 proposed paths per move. Rechecking and estimating arrival times can add inference calls.

| Policy | Trigger | By 25 | By 30 | Gain / loss at 30 vs Spin | By 40 |
|---|---|---:|---:|---:|---:|
| `stop` | No switch, reproduce Spin | 1,833 | 2,043 | 0 / 0 | 2,077 |
| `rare` | Below 0.002, aim five moves later | 1,833 | 2,051 | 13 / 5 | 2,076 |
| `third` | Below 0.03, aim five moves later | 1,830 | 2,052 | 13 / 4 | 2,077 |
| `shift` | Below 0.03, adapt the extension | 1,831 | **2,054** | 13 / 2 | 2,074 |
| `check` | Below 0.03, inspect the first round too | 1,832 | 2,049 | 11 / 5 | **2,078** |
| `middle` | Below 0.12, inspect and adapt | 1,830 | 2,051 | 10 / 2 | 2,075 |

The adaptive extension targets the earliest move whose forecast reaches 0.40, bounded by the original target and five additional moves. The inspection checks the top eight candidates from round one. It retains the strict aim if a path predicts a timely close approach or if a first command leaves a chance of at least 0.10 (`check`) or 0.20 (`middle`) with time remaining. The inspection can only change the second round. After 16 moves the same post-deadline rules apply across all six variants.

On 229 starts `rare` changed a command before 17. The 25-command results were identical, including two previous successes where actions differed. The [independent study](../extensions/protocol.md) was registered before the second development draw completed. It includes `rare` and `check`. Its primary endpoint compares the brake itself against Grace. The early switches are exploratory.

## Reproduce

```bash
python -m experiments.tempo.extra_report backup
python -m experiments.tempo.brake_report backup
python tools/artifacts.py fetch tempo-backup tempo-development tempo-pace
python -m experiments.tempo.extra_report backup --root results
```

Replay in the [simulation environment](../README.md#run-the-comparison). To rerun the policies, remove `--verify-only` and use `--directory` to name a fresh output folder.

```bash
for draw in 572923 33460029
do
  python -m experiments.tempo.backup --draw "$draw" --verify-only stop rare third shift check middle
done
```
