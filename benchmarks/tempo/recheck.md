# Replaying the December 13 run window

I accidentally used the name `experiments/tempo/pivot.py` for a new development experiment. This replaced an existing file in the local working tree for about three minutes on December 13, 2026 and on the evaluation host from about 07:11:25 to 07:12:30 UTC. I restored the registered version on both machines, verified SHA-256 `e1e1eda7ab93d02ca8c5ff6cc4f54e53835c24e826e0dbbf9708ece611932b0c` and moved the experiment to `swivel.py`. The replacement never entered the Git history.

Both running processes had already loaded their definitions and checked their registrations. The file is covered by the [corner](corners/lock.json) and [extension](extensions/lock.json) checksums. The active conditions used Renew, Strict and Recovery. None invokes the experimental Pivot maneuver. The [main study](lock.json) does not depend on this file.

## Independent rerun

A fresh process rechecked both registrations including weights, initialized each controller, rendered scenes from the original draw and ran the entire feedback loop. It then checked physical replay and compared **every array** against the original output for exact equality and identical raw bytes. The rerun left all original trajectories intact. Its [receipts](recheck.json) record a SHA-256 for each compressed file and another for its sorted array names, shapes, types and values.

We covered the files written between 07:08:00 and 07:13:22 UTC and included adjacent batches at the outer boundaries. Indices are inclusive.

| Experiment | Controller | Fit | Pair indices | Commands | Episodes | Exact |
|---|---|---:|---|---:|---:|---:|
| Corners | Renew | 3072 | 3–32 | 80 | 1,200 | 1,200 |
| Extensions | Strict | 42 | 105–127 | 40 | 920 | 920 |
| Extensions | Recovery | 42 | 0–32 | 40 | 1,320 | 1,320 |
| Total | | | | | **3,440** | **3,440** |

The [verification program](../../experiments/tempo/recheck_windows.py) prints equality checks only. These repetitions contribute zero additional trials to the estimates. Agreement establishes reproducibility for these batches on the same hardware and software.

## Reproduce

Use the [simulation installation](../../docs/push-t-pro.md#2-prepare-a-linux-environment), the registered weights and both complete trace sets. From the repository root, run the first invocation to check file and array hashes and the second to repeat the decisions on CUDA. Changing CUDA, PyTorch or hardware can change floating point decisions.

```bash
python tools/artifacts.py fetch tempo-models contour-models tempo-corners tempo-extensions
python -m experiments.tempo.recheck_windows
python -m experiments.tempo.recheck_windows --replay
```
