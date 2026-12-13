# Results, parameter counts and latency

**Identify the task and the controller first.** Fiber uses different networks and planners for different environments. Each row times one warm call, batch size one, including the transfer of the answer back to host memory. The links in the first column open the raw measurements.

[All benchmark results](../README.md) · [CSV with exact counts and timing sources](calls.csv) · [Rebuild this page](../../experiments/performance/catalog.py)

## One fresh image to one pushing command

The controller receives the goal at reset. Each timed call processes a new RGB frame, estimates the pose, decides how to move and returns one command. Each method gets the same 120 streams after two full streams for warm-up. CPU rows use an Apple M3 Max. CUDA graphs run on an RTX PRO 6000 Blackwell Server Edition. A skipped search still includes the observation and brake command. In the traced run 1,425 of 3,000 frames qualified for a skip.

| Controller | Device | CPU threads | Parameters | FP32 MiB | Median ms | p95 ms | Calls |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Tempo, traced](../../benchmarks/tempo/latency/native.json) | Apple M3 Max | 1 | 938,353 | 3.58 | 38.12 | 58.92 | 3,000 |
| [Tempo, traced with brake skips](../../benchmarks/tempo/latency/brake_trace.json) | Apple M3 Max | 1 | 938,353 | 3.58 | 28.94 | 51.76 | 3,000 |
| [Tempo, eager with brake skips](../../benchmarks/tempo/latency/brake_eager.json) | Apple M3 Max | 1 | 938,353 | 3.58 | 38.26 | 71.03 | 3,000 |
| [Tempo, eager](../../benchmarks/tempo/latency/cpu_1_tempo.json) | Apple M3 Max | 2 | 938,353 | 3.58 | 85.68 | 137.27 | 3,000 |
| [Contour](../../benchmarks/tempo/latency/cpu_1_contour.json) | Apple M3 Max | 2 | 80,741 | 0.31 | 46.76 | 69.64 | 3,000 |
| [Aligned original](../../benchmarks/tempo/latency/cpu_1_legacy.json) | Apple M3 Max | 2 | 112,869 | 0.43 | 62.25 | 115.85 | 3,000 |
| [Tempo, CUDA graph](../../benchmarks/tempo/latency/cuda_1_tempo.json) | NVIDIA RTX PRO 6000 Blackwell Server Edition | 2 | 938,353 | 3.58 | 19.98 | 20.38 | 3,000 |
| [Contour, CUDA graph](../../benchmarks/tempo/latency/cuda_1_contour.json) | NVIDIA RTX PRO 6000 Blackwell Server Edition | 2 | 80,741 | 0.31 | 16.58 | 16.93 | 3,000 |
| [Aligned original, CUDA graph](../../benchmarks/tempo/latency/cuda_1_legacy.json) | NVIDIA RTX PRO 6000 Blackwell Server Edition | 2 | 112,869 | 0.43 | 11.93 | 12.56 | 3,000 |

[Timing protocol, command parity and worst calls](../tempo/latency/README.md) · [Transfer success](../contour/README.md) · [Push-T Pro results](../tempo-pro/README.md)

Two traced calls with skips exceeded the 100 ms window for a 10 Hz control loop. The maximum was 143.59 ms. The stream replay measures compute. Its prerecorded future observations are independent of the issued actions, so success is evaluated separately in closed loop.

## Standard visual control

Each call takes a current and goal image and returns a complete 25-command plan. The first call starts without action history. We timed the same 50 starts per environment once per policy after five warm-ups, rotating model order. The host has an NVIDIA A100-SXM4-80GB and uses two PyTorch CPU threads. CPU rows do not use the accelerator. Each A100 call is synchronized.

| Task and controller | Native successes | Device | Parameters | FP32 MiB | Median ms | p95 ms |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| [TwoRoom · Fiber](../../benchmarks/latency/tworoom.json) | 150 / 150 | CPU on A100 host | 30,428 | 0.12 | 4.74 | 7.41 |
| [TwoRoom · LeWM](../../benchmarks/latency/tworoom.json) | 43 / 50 | A100 | 18,034,478 | 68.80 | 556.43 | 564.39 |
| [Reacher · Fiber](../../benchmarks/latency/reacher.json) | 150 / 150 | CPU on A100 host | 22,110 | 0.08 | 4.45 | 5.22 |
| [Reacher · LeWM](../../benchmarks/latency/reacher.json) | 39 / 50 | A100 | 18,034,478 | 68.80 | 554.61 | 562.62 |
| [Cube · Fiber](../../benchmarks/latency/cube.json) | 150 / 150 | A100 | 2,655,791 | 10.13 | 7.51 | 11.75 |
| [Cube · LeWM](../../benchmarks/latency/cube.json) | 34 / 50 | A100 | 18,034,628 | 68.80 | 562.15 | 567.36 |
| [Cube · Fiber without projection](../../benchmarks/latency/cube.json) | — | A100 | 2,655,791 | 10.13 | 4.77 | 8.54 |
| [PushT · Fiber initial](../../benchmarks/latency/pusht.json) | — | A100 | 204,931 | 0.78 | 186.74 | 190.93 |
| [PushT · LeWM](../../benchmarks/latency/pusht.json) | 47 / 50 | A100 | 18,034,478 | 68.80 | 564.04 | 569.39 |
| [PushT · Fiber Bridge](../../benchmarks/latency/pusht.json) | — | A100 | 1,767,931 | 6.74 | 225.06 | 234.06 |

[Native results](../standard/README.md) · [Timing protocol](../latency/README.md) · [Raw episode outcomes](../standard/native.csv)

Fiber success counts combine three fits on the same 50 starts, with timing for fit 0. LeWM has one checkpoint per task. The command budget for success is 50. A dash marks a timing control without this exact native score. In particular, the current native PushT controller uses Covered. An older timer for the initial planner or Bridge cannot establish its speed.

## Reading the measurements

Parameter counts refer to one deployed model configuration. The FP32 estimate is the parameter count times four divided by 1,048,576. Checkpoint files can contain additional arrays and metadata. Neither file size nor working memory is measured by this estimate.

Timing excludes model loading, image acquisition, simulator steps, rendering, file I/O and robot communication. Search budgets differ across systems. Compare matching task, hardware and output lengths. The [H-JEPA evaluations](../hjepa/README.md) use separate weights and planning schedules.

Run `python -m experiments.performance.catalog` from the repository root to recalculate the displayed figures and check the CSV against the per-call records.
