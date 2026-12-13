# One policy, four public tasks, three independent fits

**Follow-up.** [Unified](transfer/public.md) reached 3,590/3,600 here, with nine recoveries and two regressions against Shared.

**Fiber-JEPA Shared solved 3,583 of 3,600 attempts (99.53%).** The largest change from the previous pooled planner was in pushing. It gained **255 solves on 900 PushT attempts**, recovering 258 failures and losing three successes. The comparison uses the same global weights within each fit. The new planner includes a learned local predictor and evaluates more trajectories.

These are **familiar public draws**. Each fit sees the same 1,200 draws, including one repeated start, for 1,199 distinct task and row combinations. The three fits give a check on training variability. They do not triple the number of different scenarios. The [separate study](confirmation/README.md) uses other episodes and generated scenes.

[Every first hit](familiar.csv) · [Counts, paired outcomes, parameters and limits](familiar.json) · [Train and run](policy.md) · [Weights and actions for both new fits](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-replication.zip) · [SHA-256 manifest](../artifacts/shared-replication.json) · [First fit](familiar-first.md) · [Peer controls](peer.md)

## What the controller sees

The same weights and code run all four tasks within a fit. The inputs are the current RGB image, an RGB goal 25 commands away and up to five preceding controls. Missing history is zero. Each planner can request another image after five commands. The simulator checks success after each command and stops at the first success or 50 commands. The earlier planner evaluates 41 candidate paths and Shared scores 225. The INTACT E5 Direct comparison uses a shared image encoder and separate task heads. Its demonstration sources, training cost and planning method differ.

| Task | Shared by 25 | Shared by 50 | Earlier paths by 50 | E5 every 5 by 50 | E5 every 25 by 50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TwoRoom | 897 | 897 | 897 | 627 | 734 |
| Reacher | 883 | 900 | 890 | 896 | 875 |
| Cube | 900 | 900 | 896 | 900 | 900 |
| PushT | 881 | **886** | 631 | 803 | 774 |
| **Total** | **3,561** | **3,583** | **3,314** | **3,226** | **3,283** |

The last column restores the [original E5 feedback cadence](peer.md#what-changes-with-five-command-feedback) using the same starts. That schedule improves the total for E5 and lowers its PushT score. The five-command wrapper passes E5 commands to each simulator unchanged, including some requests outside the nominal interval in TwoRoom and Cube. [The limit audit](familiar.json) reports counts and maxima. All shared and earlier Fiber traces passed the command bound check.

### Did it repeat?

| Training seed | Shared by 25 | Shared by 50 | Earlier paths by 50 | E5 every 5 by 50 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 1,185 | 1,195 | 1,110 | 1,084 |
| 42 | 1,187 | 1,194 | 1,104 | 1,076 |
| 3072 | 1,189 | 1,194 | 1,100 | 1,066 |

Against the earlier planner, Shared recovered **272** failures and lost **3** successes. Against E5 with the same feedback cadence it gained **362** and lost **5**. Charging 50 for a miss, Shared averaged 15.26 executed commands, earlier paths 17.46 and E5 18.94. Compute per decision differs. See [wall-clock measurements](../performance/README.md).

The 17 misses came from **seven distinct starts**. All three fits missed the same TwoRoom goal. Three PushT goals defeated every fit and three more failed in one or two fits. Shared solved 98.44% of the PushT attempts but the archive repeatedly starts from the same layouts. The [reset analysis](families.md) explains this limitation.

### Removing the recorded past

Here every policy starts with a zero command history. In the first row all public starts are unchanged. The second row uses the smaller [native draw](../standard/native.csv) of 50 starts per task, which can overlap other public draws.

| Starts | Shared | Earlier paths | E5 every 5 |
| --- | ---: | ---: | ---: |
| 300 per task, three fits | 3,588 / 3,600 | 3,327 / 3,600 | 2,956 / 3,600 |
| 50 per task, three fits | 600 / 600 | 543 / 600 | 478 / 600 |

Shared solved 891 of the 900 PushT attempts with empty history. This check shows that the gain survives without commands preceding the first observation. The policy still sees the commands it executed after reset.

## Reproduce

```bash
python -m experiments.shared.familiar --repeats
python tools/artifacts.py fetch shared-base shared-policy shared-public shared-feedback shared-replication
python -m experiments.shared.familiar --repeats --raw results/shared
```

The second check validates archived file hashes, start IDs, typed and zero-padded command hashes, lengths, checkpoints, search settings, first-hit records, and the [first report](familiar-first.md) against the expanded table. The simulator runner is [standard.py](../../experiments/shared/standard.py). Use a clean output folder for a fresh run. E5 requires its [separate runtime](peer.md) and a fresh process to set CUDA determinism before initialization. The [first report](familiar-first.md) records an early process restart. No score was selected from alternative retries.

```bash
python -m experiments.shared.standard --kinds shared paths
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m experiments.shared.standard --kinds e5
```

The second command produces the history-free E5 runs. Use [feedback.py](../../experiments/shared/feedback.py) for the two previously measured E5 schedules. External reference checkpoints remain with their publishers.
