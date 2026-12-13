# Should the controller repeat a corner maneuver?

**On 5,120 fresh starts, handing the object back to the learned planner after one maneuver helped.** With three fitted models and an 80-command limit, the single-attempt rule reached **97.27%** compared with **96.23%** when retries were allowed. It gained 222 attempts and lost 63. The net change was +1.04 percentage points, with a paired 95% interval of +0.06 to +2.29.

[Registration](lock.json) · [Protocol](protocol.md) · [Starts](cases.csv) · [Every outcome](outcomes.csv) · [All contrasts and deadlines](summary.json) · [Raw trajectories](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-handover.zip) · [Monitoring disclosure](monitoring.md)

## Same maneuver, different handoff

Each L-shaped object starts against two walls. A hand-written maneuver tries to open space for the fingertip. A learned image planner controls the remaining commands. The repeated rule allows up to four attempts, the single rule allows one. Both let that first maneuver finish. Combined pressure and slide changes were chosen on the [earlier pilot](../rescue/README.md). We kept every new pair, including the difficult ones.

| Rule | First eligible move | Retry | By 25 | By 80 | By 80, percent | Cleared a wall by 80 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Original (`clear`) | 1 | Yes | 184 | 14,728 | 95.89% | 14,891 |
| Original (`origin`) | 1 | No | 184 | 14,937 | 97.25% | 15,058 |
| Reverse pressure (`lever`) | 1 | Yes | 191 | 14,787 | 96.27% | 14,963 |
| Reverse pressure (`fast`) | 1 | No | 191 | 14,932 | 97.21% | 15,061 |
| Reverse and slow (`mix`) | 1 | Yes | 191 | 14,781 | **96.23%** | 14,941 |
| Reverse and slow (`once`) | 1 | No | 191 | 14,940 | **97.27%** | 15,037 |
| Delayed (`sixteen`) | 17 | Yes | 745 | 13,117 | 85.40% | 14,401 |
| Delayed (`strict`) | 17 | No | 745 | 13,201 | 85.94% | 14,517 |

Counts are out of 15,360 per row. The predeclared comparison is `once` against `mix` at command 80. The gain was positive on each fit. The interval resamples 128 entire outline and camera pairs 100,000 times. All other contrasts are descriptive. The delayed rows differ in other settings as well. Wall clearance is an intermediate event. Success requires ten consecutive measurements within 20 board units and 20° of the target.

The original `origin` rule finished just three fewer attempts than `once`. The useful lesson is about limiting retries. **Only 191 of 15,360** succeeded by 25 under either primary rule. The long-budget result does not solve the short-budget corner problem.

## Reproducibility and deviations

An [accidental interim view](monitoring.md) exposed the first fit of a reference arm. Neither primary arm was viewed. We kept the evaluation and decision rules unchanged.

After collection, the original results writer used `cases.csv` for its output, temporarily replacing the local copy of the input table. We preserved the output as `outcomes.csv` and restored the inputs from the preregistration. SHA-256 `2e48f395190e801bb49bf46d5ebbd04b396499978623c599055036e80ae22346` matches the registration and the unchanged evaluation host. Both the full trajectory analysis and the compact analysis reproduced all counts and intervals. No such replacement entered Git.

Use the [safe entry point](../../../../experiments/tempo/handover_audit.py) below. It checks the registered sources, calls the original collection and summary functions and compares both outputs. An optional `--out` must name a new directory. The old registered `handover_report` entry point has a filename collision in write mode and remains unchanged for digest verification.

```bash
python -m experiments.tempo.handover_audit
python tools/artifacts.py fetch tempo-handover
python -m experiments.tempo.handover_audit --root results
```
