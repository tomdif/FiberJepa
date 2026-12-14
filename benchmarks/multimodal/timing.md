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
