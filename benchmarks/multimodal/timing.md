# Measuring predictive inference

[Timing code](../../experiments/multimodal/latency.py) · [Audit and table](../../experiments/multimodal/latency_report.py) · [Checkpoints in scope](protocol.md) · [Separate controller timings](../performance/README.md)

We measure what it costs to obtain embeddings and numeric predictions. Giving a real robot a command also requires sensing, preprocessing, decision rules, communication and a controller. A camera read in this study is already a 64 × 64 byte array. The reported prediction times exclude collecting an observation, reading files, resetting a simulator, moving the robot or checking the goal.

## Fixed workloads

The primary checkpoint is `unified_s0`. The first three sizes use the ten-source recipe. An [additional four sizes](scale.md) share the full mixture and seed 42. Every workload uses synthetic observations with identical data shapes and checksums across hardware. Binary fractions and byte arrays avoid platform-dependent differences in normal random number generation.

| Name | Data and request |
| --- | --- |
| `motion` | One 64-tick six-axis record. Forecast the sensor at three horizons and a text embedding at the present. |
| `speech` | One second of 16 kHz mono PCM. Compute the spectrogram, predict text and score 35 cached word embeddings. |
| `all` | Both cameras, two-plane microphone features, measurements, force, action history and text. Answer eight requests with eight proposed commands. This is a computational stress case. No dataset here supplies that entire combination. |
| `mixed` | Six rows with different sensor subsets and target lists. Include mask construction, padding, the joint model call and reordering the results. Microphone features are ready before timing. |
| `camera` | One RGB image, one measured position and one eight-command plan. Forecast the final state. |
| `reuse8`, `reuse64`, `reuse512` | Encode the image and position once and forecast every candidate, at most 64 plans at a time. Include the scene read. |
| `reencode64` | Feed the same image and position 64 times in a single vectorized batch, one per plan. Compare predictions to `reuse64`. |

Times start with on-device inputs. Use the ordinary, uncompiled PyTorch interface, FP32, one CPU thread and no TF32. The ten warm-ups and 100 timed repetitions per condition are interleaved in a fixed random order. Synchronize before and after each GPU call. Keep every wall-clock measurement in nanoseconds. Include the validation checks inside the public prediction path, including synchronization. Verify each result outside the timer. Show mean, median and 95th percentile. Model loading and calibration are excluded.

## How long histories are read

Measure the primary checkpoint again at 64, 1,024, 16,384 and 65,536 six-axis observations. Compute state at offset eight and text at the present. Compare reading all observations together to 256-tick blocks with the same fixed time origin. For this comparison the original sequence is on the **CPU**. Include moving data to the GPU as each block is needed. Use a warm-up and five samples per size and method. These longer sequences test storage and numerical equivalence, without establishing predictive skill beyond the training context.

GPU memory is an additional run measuring the change from live tensor allocation just before the call to PyTorch's recorded peak within it. It excludes persistent weights, input fixtures already on the accelerator, allocator reserves, host memory and external library workspaces. A blank CPU memory number means that metric was not measured.

```bash
# Set the hardware name to apple, rtx or a100. Choose an empty destination.
python -m experiments.multimodal.latency --host apple --out scratch/timing
```

The check fails if the difference exceeds 0.0001 in any latent or numeric coordinate in the tested pairs. The [frozen configuration audit](../../experiments/multimodal/freeze.py) links the raw measurements to the trained weights.

## Matched measurements on three devices

The [complete table](latency/calls.csv) contains 21,600 ordinary calls across eight checkpoints plus 120 long-history calls on the primary model. Times below are median / p95 in milliseconds, with `unified_s0` fixed. Use these as measurements of this PyTorch program on the named machines. Small calls include Python and validation overhead. They cannot predict training throughput or the cost of executing a plan.

| Workload | [M3 Max, one CPU thread](latency/apple/unified_s0.json) | [RTX PRO 6000](latency/rtx/unified_s0.json) | [A100 SXM4](latency/a100/unified_s0.json) |
| --- | ---: | ---: | ---: |
| Motion | 1.65 / 1.91 | 3.62 / 4.45 | 4.05 / 6.37 |
| Speech | 2.49 / 2.82 | 4.31 / 5.53 | 4.70 / 7.24 |
| All inputs | 6.17 / 6.64 | 9.24 / 11.91 | 10.29 / 18.23 |
| Mixed batch | 23.01 / 24.11 | 12.40 / 16.05 | 13.79 / 24.61 |
| Camera and plan | 2.38 / 2.63 | 5.46 / 6.72 | 5.94 / 9.82 |
| 8 plans, one scene | 2.64 / 3.01 | 5.30 / 6.80 | 6.03 / 9.84 |
| 64 plans, one scene | 3.60 / 4.03 | 5.50 / 6.97 | 5.99 / 10.72 |
| 64 plans, repeated scene | 106.89 / 111.53 | 5.59 / 7.22 | 6.19 / 10.82 |
| 512 plans, one scene | 15.02 / 15.62 | 19.25 / 24.60 | 23.31 / 31.32 |

Reusing a scene across 64 plans had a much larger time benefit on CPU. On the RTX it reduced additional tensor allocation from 39.78 to 3.89 MiB. On the A100 it reduced allocation from 47.82 to 2.72 MiB. The largest difference between the two ways of calculating the 64 forecasts was below 0.000001 on every machine.

### Storing a long sensor history

A dense read of 65,536 six-axis samples used 251.15 MiB of additional GPU tensor memory on both accelerators. Reading 256 at a time used **1.66 MiB**, about 151 times less. The cost was repeated small calls and transfers. Median times went from 10.00 to 356.96 ms on the RTX, 17.66 to 420.95 ms on the A100 and 139.59 to 198.00 ms on the CPU. The largest coordinate difference at this length was below 0.000004. Five trials per method give only a rough estimate. The [streaming implementation](rolling.md) is most useful when memory is tight or observations arrive over time.

Rebuild these numbers from the checked-in measurements with `python -m experiments.multimodal.latency_report`. The [retrieval experiment](predictor.md#search-cost-and-numerical-checks) measures a separate use of memory.
## Shared predictors

The same nine workloads and input digests also cover three continuations, each with a single shared memory. Times are **median / p95 in ms** over 100 warm calls. A camera forecast includes one proposed command sequence. It does not choose a trajectory. The six-example mixed batch is a single call. The measurements describe the recorded sessions. Use the full distributions to compare.

| Checkpoint | Parameters | Work | M3 Max CPU | RTX PRO 6000 | A100 |
| --- | ---: | --- | ---: | ---: | ---: |
| `shared12_s0` | 4,436,016 | All sensors | 6.29 / 6.80 | 8.37 / 11.09 | 9.99 / 12.22 |
| `integrated_s0` | 4,772,904 | All sensors | 6.95 / 7.54 | 12.80 / 13.72 | 15.24 / 18.66 |
| `fiber13_s0` | 4,998,714 | All sensors | 7.58 / 8.21 | 12.32 / 15.45 | 18.42 / 27.69 |
| `fiber13_s0` | 4,998,714 | Camera | 2.84 / 3.28 | 5.80 / 6.61 | 8.71 / 13.46 |
| `fiber13_s0` | 4,998,714 | Speech | 2.60 / 2.88 | 3.76 / 4.50 | 5.46 / 8.53 |
| `fiber13_s0` | 4,998,714 | Motion | 2.57 / 2.96 | 5.97 / 7.03 | 8.60 / 13.42 |
| `fiber13_s0` | 4,998,714 | Six mixed histories | 26.06 / 27.81 | 14.74 / 17.18 | 21.89 / 28.87 |
| `fiber13_s0` | 4,998,714 | 64 plans from one image | 7.19 / 7.80 | 6.05 / 7.25 | 8.72 / 13.41 |

[All 8,100 measurements summarized](latency/continuations/calls.csv) · [M3 Max calls](latency/continuations/apple/fiber13_s0.json) · [RTX calls](latency/continuations/rtx/fiber13_s0.json) · [A100 calls](latency/continuations/a100/fiber13_s0.json) · [Timer](../../experiments/multimodal/joint_latency.py)

## Motor forecasts

[One checkpoint](motor.md) contains the shared 4,998,714 parameters and a 245,536-parameter motor predictor, **5,244,250 total**. Use the cube data format, an eight-command path, current readings, touch and the previous two actions. The first two rows include a complete model call with the stated inputs. The reused rows encode the robot readings once and evaluate the candidate paths together. The last two rows begin with the encoded observation. The streamed operation checks the cumulative response against the full-path result. It returns state changes and omits the embedding readout.

| Work per call | M3 Max CPU | RTX PRO 6000 | A100 |
| --- | ---: | ---: | ---: |
| One path | 2.02 / 2.29 | 6.75 / 8.88 | 7.58 / 11.66 |
| One path with one RGB view | 3.02 / 3.24 | 8.00 / 10.08 | 8.75 / 14.39 |
| 25 independent readings and paths | 8.90 / 9.32 | 7.15 / 9.26 | 7.77 / 11.63 |
| 8 paths with one reading | 2.22 / 2.55 | 6.30 / 8.30 | 7.52 / 12.67 |
| 64 paths with one reading | 3.02 / 3.29 | 6.79 / 8.62 | 7.54 / 12.91 |
| 64 paths with repeated encoding | 19.51 / 20.32 | 7.32 / 9.04 | 7.78 / 12.42 |
| 512 paths with one reading | 9.36 / 9.88 | 6.92 / 8.84 | 7.99 / 11.05 |
| One path, motor predictor alone | 0.20 / 0.27 | 0.65 / 0.90 | 0.73 / 1.10 |
| Eight incremental motor steps | 0.41 / 0.58 | 1.50 / 1.94 | 1.89 / 3.24 |

Times are **median / p95 milliseconds per entire call**, excluding data transfer to the accelerator. The full [cube controller](../packing/kinetic.md#eight-action-planner-latency) also constructs commands and checks forecasts. One measurement cannot stand in for all these operations. Machine speed, library versions, other work on the host and Python dispatch can affect small calls.

[All 2,700 measurements summarized](latency/motor/timing.csv) · [M3 Max](latency/motor/apple.json) · [RTX](latency/motor/rtx.json) · [A100](latency/motor/a100.json) · [Timer](../../experiments/multimodal/path_latency.py)

In the unified environment, verify both sets of records and rebuild their tables from the raw calls in memory. To collect new measurements use the matching checkpoints and host name. Use an empty destination. The last two lines illustrate a CPU measurement.

```bash
python -m experiments.multimodal.joint_latency
python -m experiments.multimodal.path_latency
python -m experiments.multimodal.joint_latency --host apple --out scratch/joint
python -m experiments.multimodal.path_latency --host apple --root scratch/motor
```
