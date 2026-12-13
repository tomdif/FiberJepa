# What one planning call costs

The [results table](../README.md#one-controller-across-tasks) covers four short tasks on three devices. It includes **19,000** synchronized batch-one calls. The [longer task comparison](../README.md#longer-public-h-jepa-tasks) uses different observations and control intervals.

## The short task measurements

Each stream uses the same [50 public starts](../../latency/README.md), sampling seed 42. The goal frame is 25 commands away. The first call receives zero previous commands. Later calls receive a new image and the last five recorded commands at offsets 5, 10, 15 and 20. These are archive replays for timing. The controller does not affect the later images. See the [closed-loop study](../../shared/README.md) for actual task success.

The [timer](../../../experiments/performance/shared.py) starts just before passing the two RGB frames, command history and recurrent state to the controller. Timing includes resizing, processing both views, receiving the result on the CPU and a final accelerator synchronization. It excludes reading the dataset, loading the model, starting the solver, rendering and waiting for a robot. Each method gets five complete warm-up streams. The first call produces a plan of length 25. The four later calls produce lengths 20, 15, 10 and 5. Compare the first and later columns separately.

Use two PyTorch threads, one OpenCV thread and full float32 matrix precision. The raw files give the call order, software versions, input hashes, durations in nanoseconds and SHA-256 of every returned plan. Methods timed in the same process rotate order. On the Apple and RTX devices the Unified runs were added in a new session. On the A100 all four standard Fiber methods ran together, followed by a separate graph process. E5 always uses a separate process for its [pinned deterministic runtime](../../shared/peer.md). CPU and GPU results can differ, even for nominally identical models.

## CUDA graphs

[Graph replay](../../../fiber/accelerated.py) is opt-in. The first use of a new clock phase captures a graph. Route finding stays on the CPU. A compiled instance handles one request at a time. The original and guided controllers cache 14 phases. Unified captures 10 and falls back to the regular controller on later retries. Full feedback state persists across the transition.

On each GPU every graph variant had to match all 1,000 timed plans of its ordinary version byte for byte. The [separate parity test](../../../experiments/performance/parity.py) also checks 1,060 further decisions per variant, including clocks up to 95, latent codes, the unused plan and route memory. This is equality within a device on tested inputs. We do not assume bitwise equality between different accelerators.

On the RTX PRO 6000, capturing all ten Unified phases took 5.08 seconds in total. The first five phases are sufficient for the short timed streams. The setup times in the [RTX](rtx/parity_unified.json) and [A100](a100/parity_unified.json) logs are separate from warm-call latency. The listed peak bytes are PyTorch allocation statistics for the parity process. They do not include every driver or library allocation.

## Reproduce

Build the [official archive cache](../../../docs/standard.md) and use a fresh destination for each experiment. Fetch project checkpoints from the source checkout. E5 requires its [own upstream environment and weights](../../shared/peer.md#verify-or-rerun). On CPU omit the GPU commands.

```bash
python tools/artifacts.py fetch shared-base shared-policy shared-routes shared-proposals
python -m experiments.performance.observations
python -m experiments.performance.shared --dest scratch/timing/cpu --device cpu --models paths shared guided unified
python -m experiments.performance.shared --dest scratch/timing/gpu --device cuda --models paths shared guided unified
python -m experiments.performance.shared --dest scratch/timing/gpu --device cuda --models captured route_graph unified_graph
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m experiments.performance.shared --dest scratch/timing/gpu --device cuda --models e5
for name in shared guided unified; do
    python -m experiments.performance.parity "$name" --dest scratch/timing/gpu
done
```

The [long task timers](../../../experiments/performance/first.py) use the [H-JEPA environment](../../hjepa/README.md). Download the native specialist weights, task files and reference checkpoints first. Each call creates a fresh plan with no opportunity to consume a previously buffered command. The subsequent [Unified timing](../../../experiments/performance/observed.py) verifies the exact observation and goal hashes for every task against the checked-in reference measurements. Its five-command and held-frame ten-command versions share the first action. Ant requires extra sensors and a different action space.

```bash
source scripts/hjepa_env.sh
for task in cube pusht fourroom ant; do
    python -m experiments.performance.first "$task" --dest scratch/timing/long
done
python -m experiments.performance.observed --dest scratch/timing/long
```

Run `python -m experiments.performance.catalog` to verify published tables and digests locally without archives, checkpoints or a GPU. The [input exporter](../../../experiments/performance/observations.py) and [validators](../../../experiments/performance/multitask.py) check order, dimensions, timestamps and cross-device input hashes.
