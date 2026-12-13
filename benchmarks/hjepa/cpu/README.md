# Reproduce the Cube pickup score on CPU

A single command runs an existing policy through the [authors' simulator evaluator](https://github.com/kevinghst/H-JEPA/tree/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7/stable_worldmodel) on the 50 published Cube starts. It does real simulation from a fresh reset. The archived first-hit records are read for comparison only after the new run has finished.

## Run it

From the root of a clean checkout, use [uv](https://docs.astral.sh/uv/), Git and a working MuJoCo renderer. On a headless Linux machine the script defaults to OSMesa, for which Debian or Ubuntu typically needs `libosmesa6`. To use an existing EGL setup, set `MUJOCO_GL=egl`. On macOS, use the native renderer. The first invocation downloads Python dependencies, a pinned H-JEPA checkout, the public task panel and the standard Fiber model bundle. It verifies the source revision, data digest and weights.

```bash
uv run --python 3.11 tools/reproduce_cube.py
```

Look for **50/50 by 30**. The default is fit 0. To run all fits and save every action locally, use a new output directory. The script refuses to overwrite earlier transcripts. After a successful installation, `--offline` on the script disables project asset fetching. Use `uv run --offline` as well to disable package downloads.

```bash
uv run --python 3.11 tools/reproduce_cube.py --seed 0 42 3072 --report results/review-cube
```

The [runner](../../../tools/reproduce_cube.py) uses the [same adapter](../../../scripts/native_h.py), replans after ten commands and allows 30 total. It starts with no previous actions. It checks row, source episode and start offset for every trial. A change in any final outcome returns a nonzero exit code. The reference is the original 2,655,791-parameter single-task model. The [later timing study](../stride/protocol.md) and the pooled model use different controllers.

## Our check

| Fit | CPU by 30 | CPU by 15 | Identical first-hit command to A100 | Elapsed on M3 Max |
| --- | ---: | ---: | ---: | ---: |
| [0](cube-cpu-0.json) | 50 | 4 | 43 | 40.1 s |
| [42](cube-cpu-42.json) | 50 | 0 | 42 | 34.2 s |
| [3072](cube-cpu-3072.json) | 50 | 1 | 45 | 33.8 s |

**All 150 final grades agreed.** In 20 trials the first success moved by one command. At command 15, CPU recorded five successes against four in the [original A100 run](../native.csv). This is why a tight deadline should be compared in the same environment. Counts represent three fits on 50 distinct tasks. Times cover simulation and control, excluding downloads and setup. The [offline tests](../../../tests/test_reproduce_cube.py) verify every action digest using zero padding through command 30 and rebuild the comparison from the transcripts.
