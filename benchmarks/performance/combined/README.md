# Image to command latency with memory

The public interface takes one fresh RGB frame and returns a host array of five or ten requested moves. The comparison uses one model fit per controller and the same images, goal pairs and history lengths. Session creation, loading, compilation, graph capture, simulator work and image acquisition are outside the timer. Each call includes image preparation, a full search and transfer of the answer to host memory. The GPU synchronizes immediately before and after the measured call.

[Earlier weights](../../shared/unified.md) · [Combined weights and instructions](../../shared/combined/controller.md) · [Timing program](../../../experiments/performance/combined.py) · [Input extraction](../../../experiments/performance/observations.py)

## Apple M3 Max

Median milliseconds per call after five warm-up streams for each method. The first call is over 50 starts in each row. Later calls use 200 measurements per method at five commands per image and 100 at ten. Both methods use two PyTorch CPU threads.

| Task | Commands | Earlier first | Combined first | Earlier later | Combined later |
| --- | ---: | ---: | ---: | ---: | ---: |
| TwoRoom | 5 | 89.60 | 92.06 | 52.77 | 54.92 |
| Reacher | 5 | 87.51 | 89.51 | 50.99 | 52.59 |
| Cube | 5 | 87.64 | 89.25 | 51.58 | 52.91 |
| PushT | 5 | 89.04 | 90.61 | 51.90 | 53.40 |
| TwoRoom | 10 | 92.73 | 94.57 | 77.42 | 47.58 |
| Reacher | 10 | 88.04 | 89.73 | 74.58 | 45.20 |
| Cube | 10 | 89.56 | 91.34 | 80.99 | 48.62 |
| PushT | 10 | 91.42 | 93.94 | 75.97 | 53.26 |

The two ten-move schedules use **different planning horizons**. Combined counts down to a 25-command attempt, then starts its longer retry. The two follow-up observations in this timing test fall on the short plans. Do not extrapolate that speed advantage to a whole 90-command rollout. Timings use fixed recorded frames. Each controller remembers what it requested, even when the next frame differs from the result of executing its request. Use simulator rollouts to measure success.

## A100

Median milliseconds per call using captured CUDA graphs for both policies. Each comparison alternates the running order on the same recordings at batch size one. The [raw records](a100/) include all 6,400 calls in both graph and eager execution, timing in nanoseconds and a hash of each returned command block. Three calls make up each ten-command stream. Its final planning horizon can be shorter for Combined.

| Task | Commands | Earlier first | Combined first | Earlier later | Combined later |
| --- | ---: | ---: | ---: | ---: | ---: |
| TwoRoom | 5 | [51.49](a100/tworoom_5_earlier_graph.json) | [56.42](a100/tworoom_5_combined_graph.json) | [34.70](a100/tworoom_5_earlier_graph.json) | [39.96](a100/tworoom_5_combined_graph.json) |
| Reacher | 5 | [48.67](a100/reacher_5_earlier_graph.json) | [52.80](a100/reacher_5_combined_graph.json) | [30.96](a100/reacher_5_earlier_graph.json) | [36.87](a100/reacher_5_combined_graph.json) |
| Cube | 5 | [48.57](a100/cube_5_earlier_graph.json) | [52.58](a100/cube_5_combined_graph.json) | [30.64](a100/cube_5_earlier_graph.json) | [35.84](a100/cube_5_combined_graph.json) |
| PushT | 5 | [48.60](a100/pusht_5_earlier_graph.json) | [52.57](a100/pusht_5_combined_graph.json) | [30.68](a100/pusht_5_earlier_graph.json) | [36.06](a100/pusht_5_combined_graph.json) |
| TwoRoom | 10 | [52.89](a100/tworoom_10_earlier_graph.json) | [56.64](a100/tworoom_10_combined_graph.json) | [48.27](a100/tworoom_10_earlier_graph.json) | [38.32](a100/tworoom_10_combined_graph.json) |
| Reacher | 10 | [50.06](a100/reacher_10_earlier_graph.json) | [53.96](a100/reacher_10_combined_graph.json) | [43.93](a100/reacher_10_earlier_graph.json) | [33.31](a100/reacher_10_combined_graph.json) |
| Cube | 10 | [50.03](a100/cube_10_earlier_graph.json) | [53.91](a100/cube_10_combined_graph.json) | [43.31](a100/cube_10_earlier_graph.json) | [33.21](a100/cube_10_combined_graph.json) |
| PushT | 10 | [50.06](a100/pusht_10_earlier_graph.json) | [53.95](a100/pusht_10_combined_graph.json) | [43.01](a100/pusht_10_earlier_graph.json) | [33.46](a100/pusht_10_combined_graph.json) |

## Reproduce

Start with the four LeWM archives as in the [training guide](../../shared/unified.md). From the source checkout use the same exploration seed and the 50 recorded starts per task. The cache contains only RGB, row indices and input history. The timing loop starts each session with zero history. Every controller goes first in rotation. Each record includes the input digest and a SHA-256 hash of each returned command block.

```bash
python tools/artifacts.py fetch shared-proposals unified-hindsight
python -m experiments.performance.observations
python -m experiments.performance.combined measure --host apple --dest scratch/timings-apple
python -m experiments.performance.combined verify --host apple
```

The last command audits the released records. A new timing directory is separate because machine load and runtime versions affect latency. Replace `apple` with `a100` or `rtx` for GPU reproduction, including the graph variants.
## RTX PRO 6000

The [6,400 RTX calls](rtx) use the same recordings and both eager and CUDA graph paths. For Cube with ten commands between images the median graph call at the first observation took 39.18 ms for Unified and 41.65 ms for Combined. Later calls took 34.24 and 27.06 ms. Compare [all tasks and devices](../README.md#earlier-and-combined-control-on-the-same-image-sequences) and the [separate Unified v2 measurements](../joint/README.md).
