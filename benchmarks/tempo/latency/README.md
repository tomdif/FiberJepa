# Can the controller answer within 100 milliseconds?

On an Apple M3 Max, the [one-thread CPU trace](../../../fiber/tempo/host.py) produced the same 3,000 commands as the default Tempo implementation. Through the public controller interface its median was **38.12 ms**, the 99th percentile was **70.37 ms**, and **2,993 of 3,000** calls were under 100 ms. Its worst call took 178.29 ms. This leaves a timing risk at 10 Hz. Camera capture, actuator communication, safety checks and the physical robot are outside the measurement.

[Public interface run](native.json) · [Interleaved experiment](host.json) · [Common camera frames](../../artifacts/tempo-latency.json) · [Per-call timer](../../../experiments/tempo/latency.py) · [Audit](../../../experiments/tempo/latency_audit.py)

## Run the fast version

```bash
python -m pip install -e '.[contour]'
python tools/artifacts.py fetch tempo-models
python -m examples.tempo --trace
```

To apply the same optimization in a program, initialize it once before the first goal.

```python
import torch
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.host import trace_cpu

policy = TempoPolicy(n_envs=1, device="cpu", seed=0)
torch.set_num_threads(1)
trace_cpu(policy)
# Call policy.reset(goal_rgb) once per task, then policy.act(current_rgb).
```

The thread setting applies to the Python process. `trace_cpu` records the tensor operations of the two search rounds on the current host. It keeps the observed state, target, action history, estimated outline and deadline as inputs. The networks, two rounds of 192 paths, 14-step horizon and replanning rule stay fixed. The solver checks every retained path and the random number state on an alternate geometry before installation. Rebuild the trace if the batch, model, hardware or search settings change. Other backends and library versions may produce different floating-point results.

Setup took 3.60 s in the public-interface test. Two full 25-command streams warmed the controller before measurement. Median goal processing took 5.20 ms. The timed action path starts from a uint8 RGB image in host memory, aligns the view from the measured board, estimates pose, plans, and returns a copied two-number action on the host. Each GPU timing also synchronizes. No disk I/O, simulator steps or logging enter the timer.

## Can the controller skip unused forecasts?

The brake has priority once the visible object is within the inner target. The normal controller still scores all 384 paths and discards the new solution on braking rows. The optional [skip_braked](../../../fiber/tempo/idle.py) mode skips that step when **every** row will brake. It still observes the frame and computes the stop, preserves its warm starts and consumes the usual random draws so it can resume on the next frame. It checks the local random stream before enabling the shortcut. On skipped frames `policy.solver.last_skip` is true and `policy.last_cost` is NaN. Disable this mode if you need the unused scores.

```bash
python -m examples.tempo --skip-braked
python -m examples.tempo --trace --skip-braked
```

Call `skip_braked(policy)` after any call to `trace_cpu(policy)`. On one thread, 1,425 of the 3,000 frames allowed a skip. Both runs produced **exactly the original command bytes on every stream**. These are separate runs with the public controller interface. The rates depend on how often a stop is appropriate, so we report this optimization separately from the studies that score every candidate at every step. Different machines and loads can move the tail substantially.

| Mode | Mean ms | Median ms | 95th | 99th | Worst | Under 100 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Eager with skips](brake_eager.json) | 29.32 | 38.26 | 71.03 | 87.29 | 167.77 | 2,989 / 3,000 |
| [Traced with skips](brake_trace.json) | 21.59 | 28.94 | 51.76 | 63.73 | 143.59 | 2,998 / 3,000 |

### PyTorch compatibility

The tagged measurements used PyTorch 2.8.0. A second checkout with 2.15.0 ran the traced example and warned that [TorchScript is deprecated](https://docs.pytorch.org/docs/stable/notes/cpu_threading_torchscript_inference.html). The ordinary controller and the eager version with skips run without tracing. Compare commands within a fixed software version. Tiny numerical differences can change a later decision.

A [small compatibility probe](../../../experiments/tempo/export_probe.py) used `torch.export.export` and the returned Python module with one synthetic input and a changed deadline and outline. After 20 searches, the final plans, score and random stream matched eager on both versions. Export took about 28–30 seconds. The median exported search alone took 107 ms with 2.8.0 and 98 ms with 2.15.0 in that probe. This measures execution of the exported graph without an optimizing backend. It excludes the camera and is separate from the 120-stream replay.

## Separate thread and trace effects

All four schedules ran on every one of the 120 streams. Each of the 24 possible orders occurred five times. Timing began after switching the thread setting. All four schedules produced exactly the reference action bytes for all 120 streams. The machine also handled other work, including batch timing, so numbers from different passes can vary.

| Schedule | Threads | Median ms | 95th | 99th | Max | Under 100 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2 | 93.25 | 133.42 | 167.04 | 229.74 | 1,921 / 3,000 |
| Traced | 2 | 71.04 | 111.75 | 160.34 | 233.19 | 2,721 / 3,000 |
| Eager | 1 | 52.60 | 82.32 | 96.68 | 156.35 | 2,977 / 3,000 |
| Traced | 1 | 39.60 | 63.20 | 76.88 | 101.97 | 2,998 / 3,000 |

Moving to one thread reduced median latency by 40.65 ms in eager mode. Tracing then saved another 13.00 ms at one thread. The separate public-interface run described above repeated the fastest schedule with the board mapper inside `TempoPolicy`.

## Default settings across planners

The original timings below used two PyTorch threads and one OpenCV thread. Each single-image row has 120 goal resets and 3,000 action timings. For batch 40, each pair of shape and camera was presented four times for 300 timed calls per planner. A batch time measures the delay until the **whole batch** is ready. Dividing by 40 would give a throughput statistic.

| Method | Parameters | Batch | Reset median ms | Action median ms | 95th | Under 100 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Aligned original](cpu_1_legacy.json) | 112,869 | 1 | 6.36 | 62.25 | 115.85 | 2,720 / 3,000 |
| [Contour](cpu_1_contour.json) | 80,741 | 1 | 12.82 | 46.76 | 69.64 | 2,986 / 3,000 |
| [Tempo](cpu_1_tempo.json) | 938,353 | 1 | 11.72 | 85.68 | 137.27 | 2,233 / 3,000 |
| [Aligned original](cpu_40_legacy.json) | 112,869 | 40 | 112.22 | 792.09 | 994.44 | 0 / 300 |
| [Contour](cpu_40_contour.json) | 80,741 | 40 | 188.54 | 919.33 | 1,180.57 | 0 / 300 |
| [Tempo](cpu_40_tempo.json) | 938,353 | 40 | 178.92 | 1,506.57 | 1,905.53 | 0 / 300 |

These tests replay the exact same observations from [development](../development/README.md), draw 572923, pairs 0, 12 and 22, all 40 starts per pair. Each policy maintains its own history. Commands do not affect later input images in this test. Only closed-loop evaluation measures task success. The [earlier LeWM comparison](../../latency/README.md) times the production of a 25-command plan under a different protocol. It cannot establish a speed ratio against this controller.

## GPU feedback

On an RTX PRO 6000 Blackwell Server Edition, Tempo returned a single command in **19.98 ms** at the median. The slowest of the 3,000 calls took 24.13 ms. The same model returned 40 commands for 40 separate streams in 23.24 ms at the median. The latter is batch throughput, with a separate median goal reset of 115.92 ms. All figures include CPU camera processing from a host image, CUDA graph replay and the return to host memory. These calls exclude camera capture, model initialization, robot I/O and dynamics.

| Method | Parameters | Batch | Reset median ms | Action median ms | 95th | Worst ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Aligned original](cuda_1_legacy.json) | 112,869 | 1 | 3.86 | 11.93 | 12.56 | 20.54 |
| [Contour](cuda_1_contour.json) | 80,741 | 1 | 7.53 | 16.58 | 16.93 | 24.18 |
| [Tempo](cuda_1_tempo.json) | 938,353 | 1 | 7.64 | 19.98 | 20.38 | 24.13 |
| [Aligned original](cuda_40_legacy.json) | 112,869 | 40 | 78.23 | 12.77 | 14.92 | 15.40 |
| [Contour](cuda_40_contour.json) | 80,741 | 40 | 119.11 | 18.49 | 18.80 | 19.48 |
| [Tempo](cuda_40_tempo.json) | 938,353 | 40 | 115.92 | 23.24 | 23.62 | 25.69 |

The GPU used PyTorch 2.8.0+cu128 on Linux with two CPU threads. All 9,900 timed calls used the same stream files as the CPU runs. We check input digests, graph use, action digest format, fallback counts and every timing summary. We do not assume bitwise equivalence across devices. This measures the Tempo pushing controller. The [multitask model](../../shared/policy.md) has its own planner and weight file.

```bash
python -m experiments.tempo.latency_audit --backend cuda
python -m experiments.tempo.latency --device cuda --batch 1 --out results/local-gpu
python -m experiments.tempo.latency --device cuda --batch 40 --out results/local-gpu
```

## Reproduce

Use Python 3.12.13, PyTorch 2.8.0, NumPy 2.2.6 and OpenCV 4.12. Run `python -m experiments.tempo.latency_audit` for the archived measurements. To run locally, direct results to new files. The paired commands below compare against the archived M3 Max records and will report a mismatch on a different device or if command bytes differ.

```bash
python tools/fetch_pro.py
python tools/artifacts.py fetch contour-models tempo-models tempo-latency
mkdir -p results/local-speed
python -m experiments.tempo.latency --device cpu --batch 1 --out results/local-speed
python -m experiments.tempo.latency --device cpu --batch 40 --out results/local-speed
python -m experiments.tempo.host_timing --run --out results/local-speed/host.json
python -m experiments.tempo.native_timing --run --out results/local-speed/native.json
python -m experiments.tempo.native_timing --run --skip-braked --out results/local-speed/brake_trace.json
python -m experiments.tempo.native_timing --run --skip-braked --eager --out results/local-speed/brake_eager.json
python -m experiments.tempo.export_probe
```

To verify pixel identity with the original development trajectories use the [simulator environment](../../../docs/push-t-pro.md#2-prepare-a-linux-environment), fetch `tempo-development` and run `python -m experiments.tempo.timing_inputs --verify-only`. Every stored pose was first reconstructed by repeating the original commands.
