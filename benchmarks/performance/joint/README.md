# What does goal registration cost?

[Combined](../../shared/combined/README.md) and [Unified v2](../../shared/unified-v2/README.md) each have 3,588,993 neural parameters plus 1,464 calibration values. Each considers 641 paths. Unified v2 also checks for a rotated or shifted tabletop from the image of the goal. The learned weights differ too. The difference in time measures the two controllers as deployed.

## Fixed image streams

Use one current image and one goal from each of 50 starts on each task. Revisit the recording after 5 or 10 commanded actions, regardless of the choices made by the planner. Time each block through its return to the host. Both methods remember their own commands. Exclude controller setup, graph capture and five initial warm-up streams per method. Rotate method order. Test both eager and captured execution on each GPU and the ordinary two-thread implementation on CPU.

There are 3,200 measured calls on the [M3 Max](apple), 6,400 on the [RTX PRO 6000](rtx) and 6,400 on the [A100](a100). The [main table](../README.md#unified-v2-and-combined) includes medians and 95th percentiles for first and subsequent blocks at both rates. Here are the Cube medians with ten commands between images. The GPU rows use CUDA graphs.

| Device | Combined first, ms | Unified v2 first, ms | Combined later, ms | Unified v2 later, ms |
| --- | ---: | ---: | ---: | ---: |
| M3 Max | 89.51 | 89.88 | 45.26 | 45.30 |
| RTX PRO 6000 | 42.22 | 42.72 | 26.72 | 26.99 |
| A100 | 54.81 | 55.40 | 37.39 | 40.94 |

The byte hashes of eager and captured commands matched within device for every recorded stream. A separate 210-step replay exercised first and later plans on native and tilted camera streams at each rate. All 126 returned blocks matched on [RTX](rtx/parity.json) and all 126 on [A100](a100/parity.json). This equivalence is conditional on the tested recordings.

## Initial plans on public images

The public Cube, PushT and FourRoom comparison is separate from stream replay. Use the same initial image pairs as the [reference timers](../README.md#longer-public-h-jepa-tasks), rotating four methods on each of 50 starts per task after five warm-ups. All 600 calls are on A100. Check the image, goal, first action, first five actions and ten-command block digests. Each cell gives median / p95 ms with a CUDA graph.

| Task | Combined | Unified v2 |
| --- | ---: | ---: |
| [Cube](public/cube.json) | 54.29 / 55.76 | 54.51 / 56.08 |
| [PushT](public/pusht.json) | 54.68 / 61.68 | 56.85 / 67.65 |
| [FourRoom](public/fourroom.json) | 62.17 / 76.73 | 62.35 / 73.03 |

## Audit the tables

From a source checkout, the following commands validate archived measurements without a GPU. For fresh stream timing prepare the [same image data](../combined/README.md#reproduce) and fetch `unified-hindsight` and `unified-v2-models`. Run `python -m experiments.performance.joint measure --host apple --dest scratch/joint-apple`. Use `a100` or `rtx` for the corresponding GPU setup.

```bash
python -m experiments.performance.catalog
python -m experiments.performance.joint_first verify
python -m experiments.performance.joint_parity a100
python -m experiments.performance.joint_parity rtx
```

[Stream timer](../../../experiments/performance/joint.py) · [Initial plans](../../../experiments/performance/joint_first.py) · [Long parity test](../../../experiments/performance/joint_parity.py) · [Raw sources for every row](../calls.csv)
