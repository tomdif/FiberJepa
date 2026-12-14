# Results, parameter counts and latency

**Unified uses one checkpoint across all four tasks.** The earlier specialists use separate networks. Every measurement times one input after warm-up, including transfer of the answer back to host memory. Click a controller for its raw timings.

[All benchmark results](../README.md) · [CSV with exact counts and timing sources](calls.csv) · [Rebuild this page](../../experiments/performance/catalog.py)

**Multimodal model timing.** The [4,998,714-parameter network](../multimodal/timing.md#shared-predictors) predicted the result of one camera-guided plan in 2.84 ms on one M3 Max CPU thread. The [5,244,250-parameter motor system](../multimodal/timing.md#motor-forecasts) evaluated 64 alternatives in 3.02 ms from one set of robot readings. These times measure forecasts. The [complete eight-command controller](../packing/kinetic.md#eight-action-planner-latency) also chooses an object and constructs actions.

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

## Unified v2 and Combined

A [Unified v2 fit](../shared/unified-v2/README.md) contains **3,588,993 parameters** and 1,464 calibration values. The two policies have the same parameter count and evaluate 641 trajectories per decision. Each comparison includes RGB processing, feedback, search and the return of a command block. Unified v2 checks the goal image for visible edges on the first call.

The same 50 recordings per task are replayed at both camera rates. The order rotates. These images do not depend on what the policy requests. First and later rows describe compute time, independent of [task success](../shared/outlines/README.md). The two timing campaigns have separate samples for Combined.

[Protocol and raw calls](joint/README.md) · [Timing code](../../experiments/performance/joint.py) · [Parameter counts and timings](calls.csv)

### Apple M3 Max

All times in milliseconds. P95 is the 95th percentile.

| Steps per image | Task | Controller | First median | First p95 | Later median | Later p95 |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 5 | TwoRoom | [Combined](joint/apple/tworoom_5_combined.json) | 92.92 | 96.23 | 54.31 | 79.04 |
| 5 | TwoRoom | [Unified v2](joint/apple/tworoom_5_v2.json) | 92.76 | 96.78 | 54.42 | 78.71 |
| 5 | Reacher | [Combined](joint/apple/reacher_5_combined.json) | 89.01 | 92.07 | 52.54 | 75.95 |
| 5 | Reacher | [Unified v2](joint/apple/reacher_5_v2.json) | 88.92 | 91.13 | 52.33 | 75.74 |
| 5 | Cube | [Combined](joint/apple/cube_5_combined.json) | 88.84 | 92.73 | 52.23 | 75.55 |
| 5 | Cube | [Unified v2](joint/apple/cube_5_v2.json) | 89.38 | 92.32 | 53.14 | 75.81 |
| 5 | PushT | [Combined](joint/apple/pusht_5_combined.json) | 89.00 | 91.61 | 52.21 | 75.97 |
| 5 | PushT | [Unified v2](joint/apple/pusht_5_v2.json) | 89.99 | 94.15 | 52.97 | 75.83 |
| 10 | TwoRoom | [Combined](joint/apple/tworoom_10_combined.json) | 93.56 | 100.12 | 48.08 | 67.13 |
| 10 | TwoRoom | [Unified v2](joint/apple/tworoom_10_v2.json) | 94.07 | 99.00 | 48.12 | 66.24 |
| 10 | Reacher | [Combined](joint/apple/reacher_10_combined.json) | 88.88 | 90.71 | 44.48 | 60.78 |
| 10 | Reacher | [Unified v2](joint/apple/reacher_10_v2.json) | 89.39 | 92.05 | 44.51 | 60.67 |
| 10 | Cube | [Combined](joint/apple/cube_10_combined.json) | 89.51 | 93.64 | 45.26 | 62.68 |
| 10 | Cube | [Unified v2](joint/apple/cube_10_v2.json) | 89.88 | 94.84 | 45.30 | 62.43 |
| 10 | PushT | [Combined](joint/apple/pusht_10_combined.json) | 90.92 | 93.65 | 48.52 | 62.11 |
| 10 | PushT | [Unified v2](joint/apple/pusht_10_v2.json) | 90.99 | 98.69 | 46.20 | 63.62 |

### RTX PRO 6000

All times in milliseconds. P95 is the 95th percentile.

| Steps per image | Task | Controller | First median | First p95 | Later median | Later p95 |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 5 | TwoRoom | [Combined](joint/rtx/tworoom_5_combined.json) | 181.18 | 205.19 | 108.01 | 164.93 |
| 5 | TwoRoom | [Unified v2](joint/rtx/tworoom_5_v2.json) | 182.34 | 213.19 | 110.23 | 170.41 |
| 5 | TwoRoom | [Combined graph](joint/rtx/tworoom_5_combined_graph.json) | 44.09 | 49.52 | 29.65 | 41.32 |
| 5 | TwoRoom | [Unified v2 graph](joint/rtx/tworoom_5_v2_graph.json) | 44.21 | 49.62 | 30.02 | 41.82 |
| 5 | Reacher | [Combined](joint/rtx/reacher_5_combined.json) | 188.90 | 212.65 | 109.85 | 169.63 |
| 5 | Reacher | [Unified v2](joint/rtx/reacher_5_v2.json) | 187.15 | 207.12 | 110.41 | 167.10 |
| 5 | Reacher | [Combined graph](joint/rtx/reacher_5_combined_graph.json) | 41.53 | 43.25 | 27.90 | 36.86 |
| 5 | Reacher | [Unified v2 graph](joint/rtx/reacher_5_v2_graph.json) | 41.91 | 43.68 | 29.36 | 38.27 |
| 5 | Cube | [Combined](joint/rtx/cube_5_combined.json) | 175.72 | 190.56 | 101.80 | 159.34 |
| 5 | Cube | [Unified v2](joint/rtx/cube_5_v2.json) | 176.59 | 191.54 | 102.92 | 160.48 |
| 5 | Cube | [Combined graph](joint/rtx/cube_5_combined_graph.json) | 41.59 | 42.21 | 26.70 | 36.82 |
| 5 | Cube | [Unified v2 graph](joint/rtx/cube_5_v2_graph.json) | 41.72 | 42.69 | 27.02 | 37.22 |
| 5 | PushT | [Combined](joint/rtx/pusht_5_combined.json) | 176.44 | 201.82 | 104.80 | 159.18 |
| 5 | PushT | [Unified v2](joint/rtx/pusht_5_v2.json) | 174.01 | 204.64 | 106.19 | 158.47 |
| 5 | PushT | [Combined graph](joint/rtx/pusht_5_combined_graph.json) | 41.04 | 42.13 | 26.68 | 36.84 |
| 5 | PushT | [Unified v2 graph](joint/rtx/pusht_5_v2_graph.json) | 42.24 | 43.40 | 27.34 | 37.20 |
| 10 | TwoRoom | [Combined](joint/rtx/tworoom_10_combined.json) | 183.05 | 217.68 | 95.57 | 140.04 |
| 10 | TwoRoom | [Unified v2](joint/rtx/tworoom_10_v2.json) | 183.51 | 209.93 | 100.54 | 137.51 |
| 10 | TwoRoom | [Combined graph](joint/rtx/tworoom_10_combined_graph.json) | 45.05 | 49.29 | 27.77 | 37.53 |
| 10 | TwoRoom | [Unified v2 graph](joint/rtx/tworoom_10_v2_graph.json) | 45.16 | 50.80 | 29.25 | 37.26 |
| 10 | Reacher | [Combined](joint/rtx/reacher_10_combined.json) | 188.89 | 222.21 | 98.94 | 152.20 |
| 10 | Reacher | [Unified v2](joint/rtx/reacher_10_v2.json) | 188.40 | 237.22 | 97.24 | 148.39 |
| 10 | Reacher | [Combined graph](joint/rtx/reacher_10_combined_graph.json) | 42.26 | 45.07 | 29.93 | 33.55 |
| 10 | Reacher | [Unified v2 graph](joint/rtx/reacher_10_v2_graph.json) | 42.85 | 46.27 | 25.79 | 33.49 |
| 10 | Cube | [Combined](joint/rtx/cube_10_combined.json) | 179.79 | 214.98 | 95.01 | 140.10 |
| 10 | Cube | [Unified v2](joint/rtx/cube_10_v2.json) | 182.45 | 218.47 | 92.74 | 143.49 |
| 10 | Cube | [Combined graph](joint/rtx/cube_10_combined_graph.json) | 42.22 | 44.46 | 26.72 | 32.47 |
| 10 | Cube | [Unified v2 graph](joint/rtx/cube_10_v2_graph.json) | 42.72 | 44.56 | 26.99 | 32.98 |
| 10 | PushT | [Combined](joint/rtx/pusht_10_combined.json) | 175.71 | 202.75 | 92.10 | 136.45 |
| 10 | PushT | [Unified v2](joint/rtx/pusht_10_v2.json) | 175.60 | 207.63 | 92.22 | 135.00 |
| 10 | PushT | [Combined graph](joint/rtx/pusht_10_combined_graph.json) | 42.02 | 44.03 | 24.93 | 32.02 |
| 10 | PushT | [Unified v2 graph](joint/rtx/pusht_10_v2_graph.json) | 43.42 | 45.41 | 25.58 | 32.30 |

### A100

All times in milliseconds. P95 is the 95th percentile.

| Steps per image | Task | Controller | First median | First p95 | Later median | Later p95 |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 5 | TwoRoom | [Combined](joint/a100/tworoom_5_combined.json) | 207.38 | 227.60 | 133.07 | 183.20 |
| 5 | TwoRoom | [Unified v2](joint/a100/tworoom_5_v2.json) | 207.77 | 233.16 | 133.42 | 184.61 |
| 5 | TwoRoom | [Combined graph](joint/a100/tworoom_5_combined_graph.json) | 61.48 | 70.29 | 40.67 | 59.10 |
| 5 | TwoRoom | [Unified v2 graph](joint/a100/tworoom_5_v2_graph.json) | 60.94 | 71.54 | 42.07 | 58.96 |
| 5 | Reacher | [Combined](joint/a100/reacher_5_combined.json) | 205.18 | 242.05 | 131.27 | 181.57 |
| 5 | Reacher | [Unified v2](joint/a100/reacher_5_v2.json) | 204.53 | 236.05 | 132.53 | 181.33 |
| 5 | Reacher | [Combined graph](joint/a100/reacher_5_combined_graph.json) | 53.03 | 67.19 | 39.18 | 47.94 |
| 5 | Reacher | [Unified v2 graph](joint/a100/reacher_5_v2_graph.json) | 53.19 | 63.42 | 39.66 | 51.44 |
| 5 | Cube | [Combined](joint/a100/cube_5_combined.json) | 195.11 | 205.28 | 121.50 | 170.51 |
| 5 | Cube | [Unified v2](joint/a100/cube_5_v2.json) | 196.38 | 203.74 | 124.90 | 170.34 |
| 5 | Cube | [Combined graph](joint/a100/cube_5_combined_graph.json) | 52.81 | 58.28 | 39.17 | 49.72 |
| 5 | Cube | [Unified v2 graph](joint/a100/cube_5_v2_graph.json) | 53.03 | 56.67 | 39.61 | 48.45 |
| 5 | PushT | [Combined](joint/a100/pusht_5_combined.json) | 200.87 | 207.92 | 121.86 | 176.19 |
| 5 | PushT | [Unified v2](joint/a100/pusht_5_v2.json) | 202.28 | 212.11 | 131.77 | 176.98 |
| 5 | PushT | [Combined graph](joint/a100/pusht_5_combined_graph.json) | 52.95 | 66.08 | 39.17 | 49.89 |
| 5 | PushT | [Unified v2 graph](joint/a100/pusht_5_v2_graph.json) | 54.29 | 67.44 | 39.58 | 50.48 |
| 10 | TwoRoom | [Combined](joint/a100/tworoom_10_combined.json) | 207.35 | 217.19 | 109.56 | 153.07 |
| 10 | TwoRoom | [Unified v2](joint/a100/tworoom_10_v2.json) | 207.22 | 215.72 | 109.14 | 149.86 |
| 10 | TwoRoom | [Combined graph](joint/a100/tworoom_10_combined_graph.json) | 58.13 | 65.69 | 39.04 | 49.72 |
| 10 | TwoRoom | [Unified v2 graph](joint/a100/tworoom_10_v2_graph.json) | 58.01 | 64.24 | 39.74 | 50.96 |
| 10 | Reacher | [Combined](joint/a100/reacher_10_combined.json) | 198.67 | 215.06 | 120.24 | 146.22 |
| 10 | Reacher | [Unified v2](joint/a100/reacher_10_v2.json) | 196.10 | 211.90 | 108.26 | 146.43 |
| 10 | Reacher | [Combined graph](joint/a100/reacher_10_combined_graph.json) | 54.86 | 59.51 | 39.18 | 43.57 |
| 10 | Reacher | [Unified v2 graph](joint/a100/reacher_10_v2_graph.json) | 54.95 | 64.36 | 36.61 | 45.69 |
| 10 | Cube | [Combined](joint/a100/cube_10_combined.json) | 201.17 | 261.66 | 131.29 | 164.09 |
| 10 | Cube | [Unified v2](joint/a100/cube_10_v2.json) | 199.80 | 301.77 | 131.77 | 150.37 |
| 10 | Cube | [Combined graph](joint/a100/cube_10_combined_graph.json) | 54.81 | 69.39 | 37.39 | 47.24 |
| 10 | Cube | [Unified v2 graph](joint/a100/cube_10_v2_graph.json) | 55.40 | 68.53 | 40.94 | 46.94 |
| 10 | PushT | [Combined](joint/a100/pusht_10_combined.json) | 201.08 | 216.85 | 116.81 | 147.98 |
| 10 | PushT | [Unified v2](joint/a100/pusht_10_v2.json) | 203.20 | 225.07 | 112.98 | 154.86 |
| 10 | PushT | [Combined graph](joint/a100/pusht_10_combined_graph.json) | 54.41 | 65.50 | 37.17 | 43.59 |
| 10 | PushT | [Unified v2 graph](joint/a100/pusht_10_v2_graph.json) | 55.76 | 59.01 | 39.27 | 44.14 |

## Earlier and combined control on the same image sequences

The [combined policy](../shared/combined/README.md) uses **3,588,993 parameters** (13.69 MiB at float32) and 1,464 calibration values. It fits a small response map within each episode. Each paired row below uses the same 50 public starts at batch one. Times include RGB processing, search, feedback and returning the requested command block to the host. Graph creation and initial warm-up are excluded.

The inputs at 0, 5, 10, 15 and 20 commands or at 0, 10 and 20 come from fixed public recordings, independent of what a model asks to do. Each controller remembers its own requests. Later calls measure computation on the recorded stream. Use the [closed-loop results](../shared/combined/README.md) to judge task success. The earlier table of shrinking 25-command plans uses a different return value and history.

[Timing code](../../experiments/performance/combined.py) · [Reproduction](combined/README.md) · [All calls and parameter counts](calls.csv)

### Apple M3 Max

All times in milliseconds. P95 is the 95th percentile.

| Steps per image | Task | Controller | First median | First p95 | Later median | Later p95 |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 5 | TwoRoom | [Unified](combined/apple/tworoom_5_earlier.json) | 89.60 | 94.94 | 52.77 | 76.05 |
| 5 | TwoRoom | [Combined](combined/apple/tworoom_5_combined.json) | 92.06 | 96.19 | 54.92 | 78.48 |
| 5 | Reacher | [Unified](combined/apple/reacher_5_earlier.json) | 87.51 | 89.39 | 50.99 | 73.78 |
| 5 | Reacher | [Combined](combined/apple/reacher_5_combined.json) | 89.51 | 91.30 | 52.59 | 75.95 |
| 5 | Cube | [Unified](combined/apple/cube_5_earlier.json) | 87.64 | 90.31 | 51.58 | 74.09 |
| 5 | Cube | [Combined](combined/apple/cube_5_combined.json) | 89.25 | 92.45 | 52.91 | 76.13 |
| 5 | PushT | [Unified](combined/apple/pusht_5_earlier.json) | 89.04 | 93.94 | 51.90 | 77.03 |
| 5 | PushT | [Combined](combined/apple/pusht_5_combined.json) | 90.61 | 95.79 | 53.40 | 79.17 |
| 10 | TwoRoom | [Unified](combined/apple/tworoom_10_earlier.json) | 92.73 | 96.73 | 77.42 | 95.94 |
| 10 | TwoRoom | [Combined](combined/apple/tworoom_10_combined.json) | 94.57 | 98.33 | 47.58 | 66.45 |
| 10 | Reacher | [Unified](combined/apple/reacher_10_earlier.json) | 88.04 | 92.71 | 74.58 | 91.89 |
| 10 | Reacher | [Combined](combined/apple/reacher_10_combined.json) | 89.73 | 94.07 | 45.20 | 62.47 |
| 10 | Cube | [Unified](combined/apple/cube_10_earlier.json) | 89.56 | 97.39 | 80.99 | 95.68 |
| 10 | Cube | [Combined](combined/apple/cube_10_combined.json) | 91.34 | 98.26 | 48.62 | 66.03 |
| 10 | PushT | [Unified](combined/apple/pusht_10_earlier.json) | 91.42 | 96.59 | 75.97 | 96.77 |
| 10 | PushT | [Combined](combined/apple/pusht_10_combined.json) | 93.94 | 98.91 | 53.26 | 66.17 |

### RTX PRO 6000

All times in milliseconds. P95 is the 95th percentile.

| Steps per image | Task | Controller | First median | First p95 | Later median | Later p95 |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 5 | TwoRoom | [Unified](combined/rtx/tworoom_5_earlier.json) | 156.76 | 182.61 | 90.37 | 139.11 |
| 5 | TwoRoom | [Combined](combined/rtx/tworoom_5_combined.json) | 163.15 | 191.40 | 97.18 | 148.40 |
| 5 | TwoRoom | [Unified graph](combined/rtx/tworoom_5_earlier_graph.json) | 40.33 | 45.33 | 25.68 | 37.17 |
| 5 | TwoRoom | [Combined graph](combined/rtx/tworoom_5_combined_graph.json) | 44.09 | 48.48 | 29.24 | 41.03 |
| 5 | Reacher | [Unified](combined/rtx/reacher_5_earlier.json) | 155.41 | 182.35 | 92.18 | 140.70 |
| 5 | Reacher | [Combined](combined/rtx/reacher_5_combined.json) | 155.76 | 170.40 | 95.61 | 138.80 |
| 5 | Reacher | [Unified graph](combined/rtx/reacher_5_earlier_graph.json) | 38.23 | 38.74 | 23.60 | 32.24 |
| 5 | Reacher | [Combined graph](combined/rtx/reacher_5_combined_graph.json) | 41.04 | 42.23 | 28.59 | 36.01 |
| 5 | Cube | [Unified](combined/rtx/cube_5_earlier.json) | 151.57 | 177.75 | 91.23 | 132.64 |
| 5 | Cube | [Combined](combined/rtx/cube_5_combined.json) | 155.89 | 174.58 | 95.58 | 139.12 |
| 5 | Cube | [Unified graph](combined/rtx/cube_5_earlier_graph.json) | 38.24 | 38.69 | 22.70 | 32.17 |
| 5 | Cube | [Combined graph](combined/rtx/cube_5_combined_graph.json) | 41.00 | 41.99 | 27.66 | 36.04 |
| 5 | PushT | [Unified](combined/rtx/pusht_5_earlier.json) | 149.71 | 164.02 | 88.37 | 133.20 |
| 5 | PushT | [Combined](combined/rtx/pusht_5_combined.json) | 156.67 | 169.82 | 92.68 | 138.17 |
| 5 | PushT | [Unified graph](combined/rtx/pusht_5_earlier_graph.json) | 38.16 | 38.59 | 22.64 | 32.28 |
| 5 | PushT | [Combined graph](combined/rtx/pusht_5_combined_graph.json) | 41.26 | 42.05 | 26.33 | 36.36 |
| 10 | TwoRoom | [Unified](combined/rtx/tworoom_10_earlier.json) | 160.04 | 185.05 | 138.43 | 173.67 |
| 10 | TwoRoom | [Combined](combined/rtx/tworoom_10_combined.json) | 163.47 | 180.20 | 87.89 | 120.34 |
| 10 | TwoRoom | [Unified graph](combined/rtx/tworoom_10_earlier_graph.json) | 41.92 | 46.60 | 37.51 | 46.42 |
| 10 | TwoRoom | [Combined graph](combined/rtx/tworoom_10_combined_graph.json) | 44.88 | 49.58 | 28.38 | 38.25 |
| 10 | Reacher | [Unified](combined/rtx/reacher_10_earlier.json) | 151.71 | 194.71 | 136.56 | 170.77 |
| 10 | Reacher | [Combined](combined/rtx/reacher_10_combined.json) | 158.24 | 178.30 | 83.81 | 121.08 |
| 10 | Reacher | [Unified graph](combined/rtx/reacher_10_earlier_graph.json) | 39.53 | 40.29 | 33.61 | 40.22 |
| 10 | Reacher | [Combined graph](combined/rtx/reacher_10_combined_graph.json) | 42.10 | 43.99 | 25.76 | 32.24 |
| 10 | Cube | [Unified](combined/rtx/cube_10_earlier.json) | 147.27 | 171.68 | 125.71 | 164.85 |
| 10 | Cube | [Combined](combined/rtx/cube_10_combined.json) | 151.27 | 175.52 | 80.49 | 112.99 |
| 10 | Cube | [Unified graph](combined/rtx/cube_10_earlier_graph.json) | 39.18 | 40.08 | 34.24 | 40.20 |
| 10 | Cube | [Combined graph](combined/rtx/cube_10_combined_graph.json) | 41.65 | 44.22 | 27.06 | 32.04 |
| 10 | PushT | [Unified](combined/rtx/pusht_10_earlier.json) | 144.02 | 162.52 | 126.56 | 161.48 |
| 10 | PushT | [Combined](combined/rtx/pusht_10_combined.json) | 149.36 | 171.17 | 84.10 | 113.91 |
| 10 | PushT | [Unified graph](combined/rtx/pusht_10_earlier_graph.json) | 39.18 | 40.29 | 33.41 | 39.95 |
| 10 | PushT | [Combined graph](combined/rtx/pusht_10_combined_graph.json) | 41.79 | 43.56 | 24.43 | 31.55 |

### A100

All times in milliseconds. P95 is the 95th percentile.

| Steps per image | Task | Controller | First median | First p95 | Later median | Later p95 |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 5 | TwoRoom | [Unified](combined/a100/tworoom_5_earlier.json) | 204.14 | 221.69 | 131.61 | 179.69 |
| 5 | TwoRoom | [Combined](combined/a100/tworoom_5_combined.json) | 210.20 | 243.51 | 133.82 | 184.58 |
| 5 | TwoRoom | [Unified graph](combined/a100/tworoom_5_earlier_graph.json) | 51.49 | 57.81 | 34.70 | 49.70 |
| 5 | TwoRoom | [Combined graph](combined/a100/tworoom_5_combined_graph.json) | 56.42 | 61.82 | 39.96 | 54.52 |
| 5 | Reacher | [Unified](combined/a100/reacher_5_earlier.json) | 208.76 | 214.38 | 129.28 | 180.05 |
| 5 | Reacher | [Combined](combined/a100/reacher_5_combined.json) | 215.55 | 245.01 | 129.52 | 187.32 |
| 5 | Reacher | [Unified graph](combined/a100/reacher_5_earlier_graph.json) | 48.67 | 49.93 | 30.96 | 42.14 |
| 5 | Reacher | [Combined graph](combined/a100/reacher_5_combined_graph.json) | 52.80 | 54.80 | 36.87 | 48.33 |
| 5 | Cube | [Unified](combined/a100/cube_5_earlier.json) | 196.28 | 199.02 | 118.28 | 165.50 |
| 5 | Cube | [Combined](combined/a100/cube_5_combined.json) | 202.36 | 208.02 | 126.12 | 173.93 |
| 5 | Cube | [Unified graph](combined/a100/cube_5_earlier_graph.json) | 48.57 | 49.24 | 30.64 | 41.84 |
| 5 | Cube | [Combined graph](combined/a100/cube_5_combined_graph.json) | 52.58 | 52.97 | 35.84 | 47.05 |
| 5 | PushT | [Unified](combined/a100/pusht_5_earlier.json) | 196.76 | 200.27 | 117.18 | 166.22 |
| 5 | PushT | [Combined](combined/a100/pusht_5_combined.json) | 202.85 | 210.28 | 125.39 | 173.78 |
| 5 | PushT | [Unified graph](combined/a100/pusht_5_earlier_graph.json) | 48.60 | 49.09 | 30.68 | 41.74 |
| 5 | PushT | [Combined graph](combined/a100/pusht_5_combined_graph.json) | 52.57 | 53.62 | 36.06 | 46.95 |
| 10 | TwoRoom | [Unified](combined/a100/tworoom_10_earlier.json) | 202.26 | 215.27 | 178.99 | 208.70 |
| 10 | TwoRoom | [Combined](combined/a100/tworoom_10_combined.json) | 208.74 | 218.83 | 114.75 | 150.23 |
| 10 | TwoRoom | [Unified graph](combined/a100/tworoom_10_earlier_graph.json) | 52.89 | 58.31 | 48.27 | 58.58 |
| 10 | TwoRoom | [Combined graph](combined/a100/tworoom_10_combined_graph.json) | 56.64 | 62.44 | 38.32 | 48.91 |
| 10 | Reacher | [Unified](combined/a100/reacher_10_earlier.json) | 198.70 | 201.88 | 167.59 | 200.41 |
| 10 | Reacher | [Combined](combined/a100/reacher_10_combined.json) | 204.97 | 206.43 | 109.18 | 142.52 |
| 10 | Reacher | [Unified graph](combined/a100/reacher_10_earlier_graph.json) | 50.06 | 50.55 | 43.93 | 50.48 |
| 10 | Reacher | [Combined graph](combined/a100/reacher_10_combined_graph.json) | 53.96 | 54.30 | 33.31 | 40.82 |
| 10 | Cube | [Unified](combined/a100/cube_10_earlier.json) | 198.58 | 200.70 | 166.65 | 200.71 |
| 10 | Cube | [Combined](combined/a100/cube_10_combined.json) | 204.63 | 206.69 | 108.91 | 143.65 |
| 10 | Cube | [Unified graph](combined/a100/cube_10_earlier_graph.json) | 50.03 | 50.41 | 43.31 | 50.44 |
| 10 | Cube | [Combined graph](combined/a100/cube_10_combined_graph.json) | 53.91 | 54.22 | 33.21 | 40.71 |
| 10 | PushT | [Unified](combined/a100/pusht_10_earlier.json) | 199.48 | 201.73 | 169.20 | 201.20 |
| 10 | PushT | [Combined](combined/a100/pusht_10_combined.json) | 205.56 | 209.96 | 109.73 | 143.41 |
| 10 | PushT | [Unified graph](combined/a100/pusht_10_earlier_graph.json) | 50.06 | 50.48 | 43.01 | 50.35 |
| 10 | PushT | [Combined graph](combined/a100/pusht_10_combined_graph.json) | 53.95 | 54.25 | 33.46 | 40.69 |

## Longer public H-JEPA tasks

Each row times a **new first plan** at 50 public starts, after five warm-ups. No subsequent buffer reads are counted. The observation and goal bytes match across the corresponding rows. Each GPU call waits for a host answer. The label gives the number of commands before another image is allowed. Unified with a held frame prepares ten commands in two internal calls using the same image. The [ten-command option](../shared/interval/README.md) uses a single plan and estimates the missing intermediate observation. Its [timer and equivalence checks](sparse/summary.json) exclude graph setup.

The specialists and reference solvers ran in rotating order. Combined and Unified v2 ran [together](joint/README.md#initial-plans-on-public-images) in a separate session on the same camera inputs. Unified ran separately on the same A100 with the same simulator fork. The Ant and FourRoom specialists use CPU. Unified accepts up to five actuator coordinates, which excludes the eight-actuator Ant. The Ant reference additionally uses body observations.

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
| Cube | [Combined, ten commands](../../benchmarks/performance/joint/public/cube.json) | A100 | 10 | 3,588,993 | 13.69 | 207.94 | 213.23 |
| Cube | [Unified v2, ten commands](../../benchmarks/performance/joint/public/cube.json) | A100 | 10 | 3,588,993 | 13.69 | 207.34 | 212.27 |
| Cube | [Combined graph, ten commands](../../benchmarks/performance/joint/public/cube.json) | A100 | 10 | 3,588,993 | 13.69 | 54.29 | 55.76 |
| Cube | [Unified v2 graph, ten commands](../../benchmarks/performance/joint/public/cube.json) | A100 | 10 | 3,588,993 | 13.69 | 54.51 | 56.08 |
| PushT | [Fiber specialist](../../benchmarks/performance/first-pusht.json) | A100 | 10 | 1,767,931 | 6.74 | 527.19 | 584.57 |
| PushT | [H-JEPA L2](../../benchmarks/performance/first-pusht.json) | A100 | 10 | 23,222,714 | 88.59 | 4721.72 | 8113.23 |
| PushT | [LeWM (H-JEPA release)](../../benchmarks/performance/first-pusht.json) | A100 | 10 | 11,288,046 | 43.06 | 8643.02 | 15438.44 |
| PushT | [Unified](../../benchmarks/performance/unified-pusht.json) | A100 | 5 | 3,588,993 | 13.69 | 190.20 | 198.78 |
| PushT | [Unified graph](../../benchmarks/performance/unified-pusht.json) | A100 | 5 | 3,588,993 | 13.69 | 48.42 | 49.03 |
| PushT | [Unified, held frame](../../benchmarks/performance/unified-pusht.json) | A100 | 10 | 3,588,993 | 13.69 | 349.43 | 363.81 |
| PushT | [Unified graph, held frame](../../benchmarks/performance/unified-pusht.json) | A100 | 10 | 3,588,993 | 13.69 | 89.45 | 90.42 |
| PushT | [Unified, ten commands](../../benchmarks/performance/sparse/pusht.json) | A100 | 10 | 3,588,993 | 13.69 | 200.60 | 303.65 |
| PushT | [Unified graph, ten commands](../../benchmarks/performance/sparse/pusht.json) | A100 | 10 | 3,588,993 | 13.69 | 50.08 | 54.17 |
| PushT | [Combined, ten commands](../../benchmarks/performance/joint/public/pusht.json) | A100 | 10 | 3,588,993 | 13.69 | 208.37 | 215.30 |
| PushT | [Unified v2, ten commands](../../benchmarks/performance/joint/public/pusht.json) | A100 | 10 | 3,588,993 | 13.69 | 208.98 | 215.86 |
| PushT | [Combined graph, ten commands](../../benchmarks/performance/joint/public/pusht.json) | A100 | 10 | 3,588,993 | 13.69 | 54.68 | 61.68 |
| PushT | [Unified v2 graph, ten commands](../../benchmarks/performance/joint/public/pusht.json) | A100 | 10 | 3,588,993 | 13.69 | 56.85 | 67.65 |
| FourRoom | [Fiber specialist](../../benchmarks/performance/first-fourroom.json) | CPU on A100 host | 10 | 7,909 | 0.03 | 8.54 | 16.66 |
| FourRoom | [H-JEPA L3](../../benchmarks/performance/first-fourroom.json) | A100 | 10 | 21,664,134 | 82.64 | 2957.75 | 3542.23 |
| FourRoom | [LeWM (H-JEPA release)](../../benchmarks/performance/first-fourroom.json) | A100 | 10 | 14,714,170 | 56.13 | 9617.43 | 17446.15 |
| FourRoom | [Unified](../../benchmarks/performance/unified-fourroom.json) | A100 | 5 | 3,588,993 | 13.69 | 190.75 | 199.19 |
| FourRoom | [Unified graph](../../benchmarks/performance/unified-fourroom.json) | A100 | 5 | 3,588,993 | 13.69 | 49.29 | 56.25 |
| FourRoom | [Unified, held frame](../../benchmarks/performance/unified-fourroom.json) | A100 | 10 | 3,588,993 | 13.69 | 349.85 | 367.34 |
| FourRoom | [Unified graph, held frame](../../benchmarks/performance/unified-fourroom.json) | A100 | 10 | 3,588,993 | 13.69 | 91.20 | 98.16 |
| FourRoom | [Unified, ten commands](../../benchmarks/performance/sparse/fourroom.json) | A100 | 10 | 3,588,993 | 13.69 | 207.46 | 307.50 |
| FourRoom | [Unified graph, ten commands](../../benchmarks/performance/sparse/fourroom.json) | A100 | 10 | 3,588,993 | 13.69 | 57.43 | 63.15 |
| FourRoom | [Combined, ten commands](../../benchmarks/performance/joint/public/fourroom.json) | A100 | 10 | 3,588,993 | 13.69 | 209.23 | 272.16 |
| FourRoom | [Unified v2, ten commands](../../benchmarks/performance/joint/public/fourroom.json) | A100 | 10 | 3,588,993 | 13.69 | 211.90 | 281.23 |
| FourRoom | [Combined graph, ten commands](../../benchmarks/performance/joint/public/fourroom.json) | A100 | 10 | 3,588,993 | 13.69 | 62.17 | 76.73 |
| FourRoom | [Unified v2 graph, ten commands](../../benchmarks/performance/joint/public/fourroom.json) | A100 | 10 | 3,588,993 | 13.69 | 62.35 | 73.03 |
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
