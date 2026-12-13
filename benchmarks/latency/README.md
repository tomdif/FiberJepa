# Batch-one planning latency

[Task results, memory estimates and CSV export](../performance/README.md) cover all timing studies.

For the newer push controller see the [Tempo latency study](../tempo/latency/README.md). It times a single feedback command with the newest camera frame.

These measurements time one current and goal RGB pair through to a CPU-resident 25-command plan. Each row uses five warm-up calls, then one pass over the same 50 public starts. The [timing runner](../../scripts/latency.py) rotates method order and synchronizes CUDA before and after each call. It excludes model loading, simulator, rendering, image acquisition and disk I/O. No initial action history is available.

| Task and system | Device | Parameters | Median ms | 95th percentile ms |
| --- | --- | ---: | ---: | ---: |
| [TwoRoom](tworoom.json) Fiber | CPU | 30,428 | 4.74 | 7.41 |
| TwoRoom LeWM | A100 | 18,034,478 | 556.43 | 564.39 |
| [Reacher](reacher.json) Fiber | CPU | 22,110 | 4.45 | 5.22 |
| Reacher LeWM | A100 | 18,034,478 | 554.61 | 562.62 |
| [Cube](cube.json) Fiber | A100 | 2,655,791 | 7.51 | 11.75 |
| Cube without inference correction | A100 | 2,655,791 | 4.77 | 8.54 |
| Cube LeWM | A100 | 18,034,628 | 562.15 | 567.36 |
| [PushT](pusht.json) initial planner | A100 | 204,931 | 186.74 | 190.93 |
| PushT Bridge | A100 | 1,767,931 | 225.06 | 234.06 |
| PushT LeWM | A100 | 18,034,478 | 564.04 | 569.39 |

The GPU is an A100-SXM4-80GB. The process used two PyTorch CPU threads. This comparison measures complete software configurations with different search budgets. The initial and Bridge measurements predate the Covered planner. Neither number describes Push-T Pro, whose procedure issues one action at a time.

Run this in an idle [standard environment](../../docs/standard.md) with the local and reference checkpoints.

```bash
source scripts/env.sh
python scripts/latency.py cube pusht reacher tworoom
```
