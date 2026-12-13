# Results, parameter counts and latency

**Unified uses one checkpoint across all four tasks.** The earlier specialists use separate networks. Every measurement times one input after warm-up, including transfer of the answer back to host memory. Click a controller for its raw timings.

[All benchmark results](../README.md) · [CSV with exact counts and timing sources](calls.csv) · [Rebuild this page](../../experiments/performance/catalog.py)

## One controller across tasks

Each first call receives a pair of RGB frames with zero command history and returns a 25-command plan. The same 50 pairs are used for all controllers on each task. Each later column pools 200 feedback calls with demonstrated controls and fresh observations at commands 5, 10, 15 and 20. The remaining plans have lengths 20, 15, 10 and 5. Values are medians and p95 in milliseconds.

[Unified controller](../shared/unified.md) · [Timing method](../../experiments/performance/shared.py) · [Graph verification](../../experiments/performance/parity.py) · [How to repeat](shared/README.md)

Unified has 3,588,993 neural parameters and 1,464 additional calibration values. Guided search uses the wider 641-candidate search with calibration alone. Shared uses 225 candidates. E5 has separate task heads. We count the active model for each task. E5 has 65,726,012 distinct parameters across the four tasks.

### A100

| Task | Controller | Parameters | First median | First p95 | Later median | Later p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| TwoRoom | [Paths](shared/a100/tworoom_paths.json) | 2,861,448 | 15.76 | 17.76 | 10.59 | 13.93 |
| TwoRoom | [Shared](shared/a100/tworoom_shared.json) | 3,008,653 | 80.17 | 84.94 | 49.08 | 70.00 |
| TwoRoom | [Guided search](shared/a100/tworoom_guided.json) | 3,008,653 | 185.93 | 195.15 | 107.98 | 158.71 |
| TwoRoom | [Unified](shared/a100/tworoom_unified.json) | 3,588,993 | 189.62 | 195.51 | 116.08 | 161.92 |
| TwoRoom | [Shared graph](shared/a100/tworoom_captured.json) | 3,008,653 | 21.07 | 21.52 | 13.63 | 18.31 |
| TwoRoom | [Guided search graph](shared/a100/tworoom_route_graph.json) | 3,008,653 | 50.11 | 56.31 | 33.01 | 47.51 |
| TwoRoom | [Unified graph](shared/a100/tworoom_unified_graph.json) | 3,588,993 | 51.25 | 57.48 | 34.51 | 48.91 |
| TwoRoom | [INTACT E5 Direct](shared/a100/tworoom_e5.json) | 21,144,386 | 50.39 | 53.84 | 35.37 | 46.06 |
| Reacher | [Paths](shared/a100/reacher_paths.json) | 2,861,448 | 15.83 | 18.44 | 10.79 | 14.08 |
| Reacher | [Shared](shared/a100/reacher_shared.json) | 3,008,653 | 80.43 | 86.98 | 50.69 | 72.28 |
| Reacher | [Guided search](shared/a100/reacher_guided.json) | 3,008,653 | 179.83 | 193.58 | 105.84 | 156.76 |
| Reacher | [Unified](shared/a100/reacher_unified.json) | 3,588,993 | 184.13 | 196.98 | 113.73 | 158.80 |
| Reacher | [Shared graph](shared/a100/reacher_captured.json) | 3,008,653 | 21.00 | 21.14 | 13.98 | 18.28 |
| Reacher | [Guided search graph](shared/a100/reacher_route_graph.json) | 3,008,653 | 47.09 | 47.49 | 29.29 | 40.21 |
| Reacher | [Unified graph](shared/a100/reacher_unified_graph.json) | 3,588,993 | 48.41 | 49.40 | 30.68 | 41.82 |
| Reacher | [INTACT E5 Direct](shared/a100/reacher_e5.json) | 21,144,386 | 49.37 | 52.69 | 34.69 | 43.76 |
| Cube | [Paths](shared/a100/cube_paths.json) | 2,861,448 | 15.73 | 17.64 | 10.72 | 13.86 |
| Cube | [Shared](shared/a100/cube_shared.json) | 3,008,653 | 79.34 | 84.52 | 52.89 | 69.12 |
| Cube | [Guided search](shared/a100/cube_guided.json) | 3,008,653 | 178.55 | 193.21 | 105.40 | 153.27 |
| Cube | [Unified](shared/a100/cube_unified.json) | 3,588,993 | 182.96 | 195.82 | 110.27 | 158.41 |
| Cube | [Shared graph](shared/a100/cube_captured.json) | 3,008,653 | 21.00 | 21.25 | 13.56 | 18.21 |
| Cube | [Guided search graph](shared/a100/cube_route_graph.json) | 3,008,653 | 46.73 | 46.99 | 28.94 | 39.82 |
| Cube | [Unified graph](shared/a100/cube_unified_graph.json) | 3,588,993 | 48.33 | 48.84 | 30.78 | 41.41 |
| Cube | [INTACT E5 Direct](shared/a100/cube_e5.json) | 21,175,286 | 49.71 | 51.37 | 36.14 | 44.23 |
| PushT | [Paths](shared/a100/pusht_paths.json) | 2,861,448 | 15.83 | 20.44 | 10.85 | 14.50 |
| PushT | [Shared](shared/a100/pusht_shared.json) | 3,008,653 | 80.35 | 85.73 | 51.83 | 71.03 |
| PushT | [Guided search](shared/a100/pusht_guided.json) | 3,008,653 | 181.37 | 191.97 | 106.98 | 156.19 |
| PushT | [Unified](shared/a100/pusht_unified.json) | 3,588,993 | 186.04 | 197.22 | 111.71 | 162.45 |
| PushT | [Shared graph](shared/a100/pusht_captured.json) | 3,008,653 | 21.01 | 21.26 | 13.64 | 18.27 |
| PushT | [Guided search graph](shared/a100/pusht_route_graph.json) | 3,008,653 | 46.86 | 47.19 | 28.98 | 39.97 |
| PushT | [Unified graph](shared/a100/pusht_unified_graph.json) | 3,588,993 | 48.31 | 48.94 | 31.53 | 41.62 |
| PushT | [INTACT E5 Direct](shared/a100/pusht_e5.json) | 21,144,386 | 49.72 | 58.74 | 36.27 | 44.45 |

### RTX PRO 6000

| Task | Controller | Parameters | First median | First p95 | Later median | Later p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| TwoRoom | [Paths](shared/rtx/tworoom_paths.json) | 2,861,448 | 12.15 | 12.68 | 7.42 | 10.44 |
| TwoRoom | [Shared](shared/rtx/tworoom_shared.json) | 3,008,653 | 60.46 | 62.97 | 35.25 | 52.12 |
| TwoRoom | [Guided search](shared/rtx/tworoom_guided.json) | 3,008,653 | 137.07 | 143.76 | 77.84 | 119.73 |
| TwoRoom | [Unified](shared/rtx/tworoom_unified.json) | 3,588,993 | 136.20 | 145.08 | 79.84 | 115.98 |
| TwoRoom | [Shared graph](shared/rtx/tworoom_captured.json) | 3,008,653 | 15.89 | 16.10 | 9.40 | 13.52 |
| TwoRoom | [Guided search graph](shared/rtx/tworoom_route_graph.json) | 3,008,653 | 39.31 | 43.86 | 24.42 | 36.56 |
| TwoRoom | [Unified graph](shared/rtx/tworoom_unified_graph.json) | 3,588,993 | 40.89 | 45.10 | 25.96 | 38.15 |
| Reacher | [Paths](shared/rtx/reacher_paths.json) | 2,861,448 | 10.63 | 12.65 | 7.42 | 9.88 |
| Reacher | [Shared](shared/rtx/reacher_shared.json) | 3,008,653 | 54.04 | 65.95 | 36.08 | 48.04 |
| Reacher | [Guided search](shared/rtx/reacher_guided.json) | 3,008,653 | 120.76 | 146.59 | 76.87 | 113.15 |
| Reacher | [Unified](shared/rtx/reacher_unified.json) | 3,588,993 | 136.70 | 142.10 | 77.05 | 115.81 |
| Reacher | [Shared graph](shared/rtx/reacher_captured.json) | 3,008,653 | 15.89 | 15.94 | 9.45 | 13.44 |
| Reacher | [Guided search graph](shared/rtx/reacher_route_graph.json) | 3,008,653 | 36.84 | 37.22 | 21.06 | 30.72 |
| Reacher | [Unified graph](shared/rtx/reacher_unified_graph.json) | 3,588,993 | 38.12 | 38.71 | 22.64 | 32.33 |
| Cube | [Paths](shared/rtx/cube_paths.json) | 2,861,448 | 10.94 | 12.42 | 7.37 | 10.42 |
| Cube | [Shared](shared/rtx/cube_shared.json) | 3,008,653 | 56.74 | 61.91 | 36.05 | 51.97 |
| Cube | [Guided search](shared/rtx/cube_guided.json) | 3,008,653 | 126.54 | 136.93 | 73.72 | 112.93 |
| Cube | [Unified](shared/rtx/cube_unified.json) | 3,588,993 | 127.88 | 144.69 | 79.53 | 118.36 |
| Cube | [Shared graph](shared/rtx/cube_captured.json) | 3,008,653 | 15.83 | 15.97 | 9.38 | 13.39 |
| Cube | [Guided search graph](shared/rtx/cube_route_graph.json) | 3,008,653 | 36.74 | 37.04 | 21.13 | 30.71 |
| Cube | [Unified graph](shared/rtx/cube_unified_graph.json) | 3,588,993 | 37.99 | 38.33 | 22.42 | 32.00 |
| PushT | [Paths](shared/rtx/pusht_paths.json) | 2,861,448 | 11.52 | 12.97 | 7.34 | 10.47 |
| PushT | [Shared](shared/rtx/pusht_shared.json) | 3,008,653 | 56.42 | 63.36 | 35.18 | 52.09 |
| PushT | [Guided search](shared/rtx/pusht_guided.json) | 3,008,653 | 125.34 | 145.88 | 72.59 | 113.41 |
| PushT | [Unified](shared/rtx/pusht_unified.json) | 3,588,993 | 133.62 | 139.65 | 75.00 | 116.10 |
| PushT | [Shared graph](shared/rtx/pusht_captured.json) | 3,008,653 | 15.82 | 15.93 | 9.37 | 13.36 |
| PushT | [Guided search graph](shared/rtx/pusht_route_graph.json) | 3,008,653 | 36.61 | 36.85 | 21.01 | 30.51 |
| PushT | [Unified graph](shared/rtx/pusht_unified_graph.json) | 3,588,993 | 38.32 | 38.46 | 22.55 | 32.20 |

### Apple M3 Max

| Task | Controller | Parameters | First median | First p95 | Later median | Later p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| TwoRoom | [Paths](shared/apple/tworoom_paths.json) | 2,861,448 | 8.97 | 9.67 | 6.26 | 8.28 |
| TwoRoom | [Shared](shared/apple/tworoom_shared.json) | 3,008,653 | 36.79 | 38.65 | 21.85 | 32.25 |
| TwoRoom | [Guided search](shared/apple/tworoom_guided.json) | 3,008,653 | 89.64 | 95.79 | 51.76 | 75.96 |
| TwoRoom | [Unified](shared/apple/tworoom_unified.json) | 3,588,993 | 92.08 | 99.63 | 53.69 | 78.87 |
| Reacher | [Paths](shared/apple/reacher_paths.json) | 2,861,448 | 8.58 | 9.04 | 6.04 | 7.56 |
| Reacher | [Shared](shared/apple/reacher_shared.json) | 3,008,653 | 35.30 | 36.30 | 20.79 | 30.40 |
| Reacher | [Guided search](shared/apple/reacher_guided.json) | 3,008,653 | 83.78 | 86.03 | 46.55 | 70.01 |
| Reacher | [Unified](shared/apple/reacher_unified.json) | 3,588,993 | 88.19 | 92.63 | 50.15 | 75.43 |
| Cube | [Paths](shared/apple/cube_paths.json) | 2,861,448 | 9.08 | 9.74 | 6.31 | 8.25 |
| Cube | [Shared](shared/apple/cube_shared.json) | 3,008,653 | 36.62 | 39.46 | 21.96 | 32.41 |
| Cube | [Guided search](shared/apple/cube_guided.json) | 3,008,653 | 88.32 | 91.96 | 48.02 | 75.00 |
| Cube | [Unified](shared/apple/cube_unified.json) | 3,588,993 | 90.92 | 93.75 | 51.90 | 77.54 |
| PushT | [Paths](shared/apple/pusht_paths.json) | 2,861,448 | 9.19 | 9.78 | 6.31 | 8.21 |
| PushT | [Shared](shared/apple/pusht_shared.json) | 3,008,653 | 37.39 | 38.55 | 23.86 | 32.18 |
| PushT | [Guided search](shared/apple/pusht_guided.json) | 3,008,653 | 88.90 | 91.82 | 49.16 | 74.54 |
| PushT | [Unified](shared/apple/pusht_unified.json) | 3,588,993 | 86.25 | 88.37 | 53.41 | 72.56 |

## Longer public H-JEPA tasks

Each row times a **new first plan** at 50 public starts, after five warm-ups. No subsequent buffer reads are counted. The observation and goal bytes match across the corresponding rows. Each GPU call waits for a host answer. The label gives the number of commands before another image is allowed. Unified with a held frame prepares ten commands in two internal calls using the same image. The [ten-command option](../shared/interval/README.md) uses a single plan and estimates the missing intermediate observation. Its [timer and equivalence checks](sparse/summary.json) exclude graph setup.

The specialists and reference solvers ran in rotating order. Unified ran separately on the same A100 with the same simulator fork. The Ant and FourRoom specialists use CPU. Unified accepts up to five actuator coordinates, which excludes the eight-actuator Ant. The Ant reference additionally uses body observations.

| Task | Controller | Device | Block | Parameters | FP32 MiB | Median ms | p95 ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Cube | [Fiber specialist](../../benchmarks/performance/first-cube.json) | A100 | 10 | 2,655,791 | 10.13 | 7.60 | 10.31 |
| Cube | [Fiber Clasp5](../../benchmarks/performance/first-cube.json) | A100 | 10 | 2,655,791 | 10.13 | 7.95 | 11.48 |
| Cube | [H-JEPA L4](../../benchmarks/performance/first-cube.json) | A100 | 10 | 47,092,200 | 179.64 | 1687.58 | 2339.47 |
| Cube | [LeWM (H-JEPA release)](../../benchmarks/performance/first-cube.json) | A100 | 10 | 11,288,196 | 43.06 | 1385.11 | 2913.08 |
| Cube | [Unified](../../benchmarks/performance/unified-cube.json) | A100 | 5 | 3,588,993 | 13.69 | 188.59 | 196.63 |
| Cube | [Unified graph](../../benchmarks/performance/unified-cube.json) | A100 | 5 | 3,588,993 | 13.69 | 48.53 | 49.75 |
| Cube | [Unified, held frame](../../benchmarks/performance/unified-cube.json) | A100 | 10 | 3,588,993 | 13.69 | 347.62 | 356.42 |
| Cube | [Unified graph, held frame](../../benchmarks/performance/unified-cube.json) | A100 | 10 | 3,588,993 | 13.69 | 89.55 | 90.99 |
| Cube | [Unified, ten commands](../../benchmarks/performance/sparse/cube.json) | A100 | 10 | 3,588,993 | 13.69 | 198.74 | 275.71 |
| Cube | [Unified graph, ten commands](../../benchmarks/performance/sparse/cube.json) | A100 | 10 | 3,588,993 | 13.69 | 49.95 | 54.48 |
| PushT | [Fiber specialist](../../benchmarks/performance/first-pusht.json) | A100 | 10 | 1,767,931 | 6.74 | 527.19 | 584.57 |
| PushT | [H-JEPA L2](../../benchmarks/performance/first-pusht.json) | A100 | 10 | 23,222,714 | 88.59 | 4721.72 | 8113.23 |
| PushT | [LeWM (H-JEPA release)](../../benchmarks/performance/first-pusht.json) | A100 | 10 | 11,288,046 | 43.06 | 8643.02 | 15438.44 |
| PushT | [Unified](../../benchmarks/performance/unified-pusht.json) | A100 | 5 | 3,588,993 | 13.69 | 190.20 | 198.78 |
| PushT | [Unified graph](../../benchmarks/performance/unified-pusht.json) | A100 | 5 | 3,588,993 | 13.69 | 48.42 | 49.03 |
| PushT | [Unified, held frame](../../benchmarks/performance/unified-pusht.json) | A100 | 10 | 3,588,993 | 13.69 | 349.43 | 363.81 |
| PushT | [Unified graph, held frame](../../benchmarks/performance/unified-pusht.json) | A100 | 10 | 3,588,993 | 13.69 | 89.45 | 90.42 |
| PushT | [Unified, ten commands](../../benchmarks/performance/sparse/pusht.json) | A100 | 10 | 3,588,993 | 13.69 | 200.60 | 303.65 |
| PushT | [Unified graph, ten commands](../../benchmarks/performance/sparse/pusht.json) | A100 | 10 | 3,588,993 | 13.69 | 50.08 | 54.17 |
| FourRoom | [Fiber specialist](../../benchmarks/performance/first-fourroom.json) | CPU on A100 host | 10 | 7,909 | 0.03 | 8.54 | 16.66 |
| FourRoom | [H-JEPA L3](../../benchmarks/performance/first-fourroom.json) | A100 | 10 | 21,664,134 | 82.64 | 2957.75 | 3542.23 |
| FourRoom | [LeWM (H-JEPA release)](../../benchmarks/performance/first-fourroom.json) | A100 | 10 | 14,714,170 | 56.13 | 9617.43 | 17446.15 |
| FourRoom | [Unified](../../benchmarks/performance/unified-fourroom.json) | A100 | 5 | 3,588,993 | 13.69 | 190.75 | 199.19 |
| FourRoom | [Unified graph](../../benchmarks/performance/unified-fourroom.json) | A100 | 5 | 3,588,993 | 13.69 | 49.29 | 56.25 |
| FourRoom | [Unified, held frame](../../benchmarks/performance/unified-fourroom.json) | A100 | 10 | 3,588,993 | 13.69 | 349.85 | 367.34 |
| FourRoom | [Unified graph, held frame](../../benchmarks/performance/unified-fourroom.json) | A100 | 10 | 3,588,993 | 13.69 | 91.20 | 98.16 |
| FourRoom | [Unified, ten commands](../../benchmarks/performance/sparse/fourroom.json) | A100 | 10 | 3,588,993 | 13.69 | 207.46 | 307.50 |
| FourRoom | [Unified graph, ten commands](../../benchmarks/performance/sparse/fourroom.json) | A100 | 10 | 3,588,993 | 13.69 | 57.43 | 63.15 |
| AntMaze | [Fiber specialist](../../benchmarks/performance/first-ant.json) | CPU on A100 host | 10 | 2,117,869 | 8.08 | 21.30 | 25.74 |
| AntMaze | [H-JEPA L3](../../benchmarks/performance/first-ant.json) | A100 | 10 | 34,758,834 | 132.59 | 3733.24 | 5731.79 |
| AntMaze | [LeWM (H-JEPA release)](../../benchmarks/performance/first-ant.json) | A100 | 10 | 12,349,210 | 47.11 | 9182.80 | 17960.17 |

[Task scores and weights](../hjepa/README.md) · [Native reference timer](../../experiments/performance/first.py) · [Unified timer](../../experiments/performance/observed.py)

The long-task LeWM models are the flat baselines supplied with H-JEPA. Standard LeWM tasks use other checkpoints and planners. These numbers are for the named implementations, including search. They are independent of how quickly a rollout reaches its goal.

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
| [PushT · Fiber Covered](../../benchmarks/performance/covered.json) | 150 / 150 | A100 | 1,869,742 | 7.13 | 572.12 | 608.91 |
| [PushT · LeWM repeat](../../benchmarks/performance/covered.json) | 47 / 50 | A100 | 18,034,478 | 68.80 | 555.71 | 560.34 |

[Native results](../standard/README.md) · [Timing protocol](../latency/README.md) · [Raw episode outcomes](../standard/native.csv)

Fiber success counts combine three fits on the same 50 starts, with timing for fit 0. LeWM has one checkpoint per task. The command budget for success is 50. A dash marks a timing control without this exact native score. The current native PushT controller is Covered. We timed Covered and the LeWM repeat together with alternating order. The earlier timers for other PushT methods are separate sessions.

## Reading the measurements

Parameter counts refer to one deployed model configuration. The FP32 estimate is the parameter count times four divided by 1,048,576. Checkpoint files can contain additional arrays and metadata. Neither file size nor working memory is measured by this estimate.

Timing excludes model loading, image acquisition, simulator steps, rendering, file I/O and robot communication. Search budgets differ across systems. Compare matching task, hardware and output lengths. The [H-JEPA evaluations](../hjepa/README.md) use the same weights for Unified and separate weights for the specialists and released planners.

Run `python -m experiments.performance.catalog` from the repository root to recalculate the displayed figures and check the CSV against the per-call records.
