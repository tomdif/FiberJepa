# Reproduce the object-count study

[Design and results](../benchmarks/packing/README.md) · [Fresh layouts](../benchmarks/packing/dense.md) · [Earlier camera experiments](manipulation.md)

## Recalculate the published results

The audit needs Python, NumPy, this repository and a 139.5 MB data download. It reads no upstream code and runs no neural network. To check a single size, fetch and verify just its archive and pass only its number to the analysis.

```bash
python tools/artifacts.py fetch packing-2 packing-4 packing-8 packing-12 packing-16
python tools/artifacts.py verify packing-2 packing-4 packing-8 packing-12 packing-16
python -m experiments.packing.reference
python -m experiments.packing.analysis 2 4 8 12 16
```

The [reference check](../experiments/packing/reference.py) recovers the counts, mean, and standard deviation from W0's published group and task aggregates. The [analysis](../experiments/packing/analysis.py) verifies each block against the original source lock, expected model, keyed start, goal, five-dimensional action stream, stop, terminal state and replay hashes. It checks pairing and recalculates the aggregate and episode tables. Results from this study use the state interface throughout. The image-based system uses [different input data](../benchmarks/multi/README.md).

## Replay physics independently

Use a separate environment for the object-count study. The recorded system ran CPU physics and single-thread CPU inference with Python 3.12 and PyTorch 2.8.0+cu128 on Linux. No GPU or external prediction server is required. The dependencies differ from those in the other simulation suites.

```bash
python3.12 -m venv .venv-packing
source .venv-packing/bin/activate
python -m pip install -r requirements/packing.txt -e .
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl
git clone https://github.com/Skalvv12/w0.git artifacts/w0/source
git -C artifacts/w0/source checkout --detach bc42ea1298456a30eeb7e9664aea786e4ac87869
python -m experiments.packing.reference --source
```

The last command checks the pinned upstream JSON. Only sizes twelve and sixteen require the [external environments](https://github.com/Skalvv12/w0/tree/bc42ea1298456a30eeb7e9664aea786e4ac87869/envs). The runner verifies both module hashes before importing them. W0's code and model weights are not distributed by this project. Check the upstream terms separately.

Use an empty working directory for fresh replay receipts. In the example below, run from the repository root after downloading `packing-16`. Python imports come from the checkout. The new result directory contains only copies of the episode files and original run receipts. The replay command will not overwrite existing receipts.

```bash
export PYTHONPATH="$PWD"
python - <<'PY'
from pathlib import Path
import shutil
dst = Path("artifacts/packing-replay")
dst.mkdir()
for name in ("experiments", "fiber", "benchmarks"):
    (dst / name).symlink_to(Path(name).resolve(), target_is_directory=True)
(dst / "artifacts").mkdir()
(dst / "artifacts/w0").symlink_to(Path("artifacts/w0").resolve(), target_is_directory=True)
for ext in ("npz", "json"):
    for f in Path("results/packing/evaluation").glob(f"*/cube16/*.{ext}"):
        (dst / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst / f)
PY
cd artifacts/packing-replay
python -m experiments.packing.trial replay --sizes 16 --workers 4
python -m experiments.packing.analysis 16
cd ../..
```

This runs over three million actions. To check ten episodes first, add `--groups 42 --tasks 3 --methods fiber` to the replay command. Then run the full replay before the analysis. Environment and simulator versions, architecture, floating-point settings and low-level numerical libraries can affect exact replay. A mismatch raises an error.

## Run the policy from scratch

Use a separate checkout with the same Python setup, no existing run receipts and, for the two larger environments, the pinned external checkout above. Download only the frozen model set. The study needs three small files inside it, `grip_0.pt`, `state_grip_0.pt` and `palm_affine.npz`. No camera model is called. [Offline fitting](manipulation.md#train-from-public-play) describes the three-cube play source.

```bash
python tools/artifacts.py fetch multi-models
python -m experiments.packing.trial run --sizes 16 --workers 4
python -m experiments.packing.trial replay --sizes 16 --workers 4
python -m experiments.packing.analysis 16
```

Replace `16` with any published size. To exercise only the new procedural environments, the corresponding runner is `python -m experiments.packing.dense run --sizes 32 --workers 4` followed by `python -m experiments.packing.dense replay --sizes 32 --workers 4`. Use `--split development --blocks 0 --families pairs --methods fiber` to try a short block. A new run with a different runtime can differ from the archived hashes even if its aggregates agree. Keep newly generated files separate.

## Files

Within a count and controller, a file pair covers ten consecutive reset indices. The NPZ stores initial and terminal observations, XYZ goals, successes, counts and concatenated arrays. Split `actions` and `selection` at the cumulative lengths in `length`. For the standard comparison, split `moves` at the cumulative `n_moves`. A move records its starting command index, object, temporary-placement flag, source XYZ, destination XYZ and the two wrist angles. The procedural tests also record error, wrist height and finger closure after each command. The JSON binds the run to the design and the data. A separate `.replay` receipt records an independently verified outcome.

## Lights Out

The [4 × 6 study](../benchmarks/packing/lights.md#results) uses the same simulation environment. Recompute from the fitted operators and logged actions with NumPy. With the pinned W0 repository above, add `--source` to verify the [upstream task aggregates](../benchmarks/packing/lights_reference.json).

```bash
python tools/artifacts.py fetch packing-lights
python tools/artifacts.py verify packing-lights
python -m experiments.packing.lights_fit
python -m experiments.packing.lights_report
```

To replay physics, work on a copy in an environment matching the original run. Execute `python -m experiments.packing.lights_study replay --workers 4`. To repeat the policies, also fetch `multi-models` and work in a clean directory with only `results/packing/lights/events.npz` and the corresponding `events.json` from the data archive. Run `python -m experiments.packing.lights_study run --workers 4` before replay.

Recreate the offline fit in its own checkout. Linear algebra implementations can produce different hashes, even when their predictions agree. Compare the ranks, held-out change counts and operator diagnostics. The registered runs require the original weights.

```bash
mkdir -p sources/board
curl -fL https://rail.eecs.berkeley.edu/datasets/ogbench/puzzle-4x6-play-v0.npz \
  -o sources/board/puzzle-4x6-play-v0.npz
python -m experiments.packing.lights_fit --fit
```

## Render one matched episode

The [offline replay](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-cubes.html) is an 18.6 MB HTML file with a synchronized H.264 video and two numeric timelines. Its SHA-256 is `5c05fbdadaf72cff30e6774b40afb449f1cd76f4a04273bc8c32f911b4327c05`. Requires an MP4-capable browser. No remote inference or downloads are needed after opening the file.

Use the environment above, including the pinned W0 checkout. Install FFmpeg with libx264 and ffprobe. This example uses a headless EGL renderer.

```bash
python tools/artifacts.py fetch packing-16
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl python -m experiments.packing.film fiber legacy
python -m experiments.packing.film_build
```

The [renderer](../experiments/packing/film.py) loads the first tight rearrangement from each controller, plays its commands through MuJoCo, and checks the exact stop and final observation. Every coordinate used by the overlay comes from the selected block and the planner's recorded destination. Target counts come from the task's normal success check. The camera differs from the default to keep nearby cubes visible. Only recorded states and actions were used. The [builder](../experiments/packing/film_build.py) repeats the last frame of the shorter run, retains one frame per command plus the initial state, and embeds the video into [the player](../experiments/packing/replay.html). The output is `output/visualizations/Fiber-JEPA-cubes.html`. Encoding and rendering details can affect the output hash.

## Eight-action bursts

Start in the repository root. Use the [sparse-feedback plan](../benchmarks/packing/chunks.md) and a published size. For two cubes the checks with NumPy alone are

```bash
python tools/artifacts.py fetch packing-chunks-2
python tools/artifacts.py verify packing-chunks-2
python -m experiments.packing.chunk_report 2
```

Every archive includes all seven conditions. Each row of `inputs` contains one real observation. The corresponding entry of `chunks` contains eight proposed actions including any unused suffix. The `prediction` array stores the controller's wrist and finger estimates after each inner step, held fixed across filler slots for the learned controller. Split these three arrays by cumulative `queries`. Split `actions` and `selection` by cumulative `length`. Single-step baselines use the original trial format without sparse observations.

For an independent check, follow the simulation setup above. Work on a separate copy of the data. Remove its `.replay` receipts to force a new physics replay. The `proposals` check needs only the model, recorded observations and simulation software dependencies. It reconstructs the proposed actions without advancing a simulator. The release uses group 42 for this check. Omit `--groups 42` to check every recorded proposal.

```bash
python tools/artifacts.py fetch multi-models
python -m experiments.packing.chunk_study replay --sizes 2 --workers 4
python -m experiments.packing.chunk_study proposals --sizes 2 --groups 42 --workers 4
python -m experiments.packing.chunk_report 2
```

For new policy runs, use a checkout with the models but no trial data. Start with `python -m experiments.packing.chunk_study run --sizes 2 --workers 4` before replay and reconstruction. To verify the fitted finite response independently, run `python scripts/get_multi.py --count 3` followed by `python -m experiments.packing.impulse`. The latter checks the saved coefficients within absolute tolerance `1e-9`.

## Tower and withdrawal runs

The [ordered columns](../benchmarks/packing/supports.md#whole-column-results) and [withdrawal](../benchmarks/packing/withdraw.md#results) studies have separate archives. Run the commands below to check the published scores. To execute new simulations, use a fresh checkout with `multi-models` and the matching simulator environment. For each of `support_study`, `column_study` and `withdraw` run `python -m experiments.packing.MODULE run --workers 4` and then replace `run` with `replay`. Check the results with the same analysis commands as the published runs.

```bash
python tools/artifacts.py fetch packing-supports packing-columns packing-withdraw
python -m experiments.packing.support_report
python -m experiments.packing.support_report --columns
python -m experiments.packing.dense_report 32 --withdraw
```

## One-centimetre placement

The [precision test](../benchmarks/packing/precision.md#results) uses 400 new 32-object scenes with four controllers. Rebuild the report from all 1,600 records with

```bash
python tools/artifacts.py fetch packing-precision
python -m experiments.packing.precision_report
```

In a fresh simulation checkout with `multi-models`, run `python -m experiments.packing.precision run --workers 4` and then `python -m experiments.packing.precision replay --workers 4` before the report. To replay existing trajectories anew in a separate checkout, omit the `.replay` receipts from that copy of the downloaded data. Do not overwrite the model or the protocol hashes.

## Shared motor transfer

The [five-size study](../benchmarks/packing/kinetic.md) uses a single motor file from the seven-system experiment. For the eight-cube report, including the comparison with published linear and specialist trajectories, run the following commands in the packing environment. Substitute another available size in both commands to check it.

```bash
python tools/artifacts.py fetch packing-kinetic-8
python -m experiments.packing.kinetic_report 8
```

To regenerate the original actions in a fresh checkout, follow the simulator setup above. Download the weights but omit the trial archive. Use `python tools/artifacts.py fetch multimodal-motor multimodal-motor-training` followed by `python -m experiments.packing.kinetic_study run --sizes 8 --workers 4`. Then repeat with `replay` and `proposals` in place of `run`. To replay just the released trajectories in a separate checkout use both weight archives, the recorded data and a copy without `.replay` or `.reconstructed` files. The last command checks group 42 for every task and method.

## Displaced cubes

Use the same environment. The [intervention](../benchmarks/packing/recovery.md#results) depends on the undisturbed eight-cube trajectories. Its report verifies the weights, source and episode hashes. No physics or external repository is needed to recalculate the summary.

```bash
python tools/artifacts.py fetch multimodal-motor multimodal-motor-training packing-kinetic-8 packing-recovery
python -m experiments.packing.recovery_report
```

For physics replay, check out the pinned W0 source as above. Use `python -m experiments.packing.recovery replay --workers 4`. For a fresh policy execution omit `packing-recovery` in a separate checkout and run `python -m experiments.packing.recovery run --workers 4` before replay. The first 200 actions come from the original Joint trial. The intervention archive records every subsequent action, the new initial state, the selected cube and its distance to the scoring goal after every command.

## Temporary placements

For the [new 32-object study](../benchmarks/packing/parking.md#results), the following audit uses the trial archive and the original code. To run new simulations use the physics environment and `multi-models` without the trials. Execute `python -m experiments.packing.parking_study run --workers 4` and then `python -m experiments.packing.parking_study replay --workers 4` before the report.

```bash
python tools/artifacts.py fetch packing-parking
python -m experiments.packing.parking_report
```

## Camera inputs

Use the packing environment for [the visual comparison](../benchmarks/packing/cameras.md). To check eight cubes, fetch the archive below. It includes three conditions and the report compares them against the numerical baselines in the repository. Each `frames/taskT/000.png` is a goal. Later images hold all subsequent scans from the first episode on task T, group 42, with four 448 × 448 views stacked vertically.

```bash
python tools/artifacts.py fetch packing-cameras-8
python -m experiments.packing.visual_report 8
```

For [twelve cubes](../benchmarks/packing/cameras.md#twelve-cubes) use `packing-cameras-12` and replace the size with `12`. For [sixteen cubes](../benchmarks/packing/cameras.md#sixteen-cubes), use `packing-cameras-16` and replace `8` by `16` in the report and the `--sizes` argument below. For the two-camera timeout diagnostic first verify the upstream environment and renderer, then fetch `packing-cameras-16` and `multimodal-motor`. Run `python -m experiments.packing.seam_transfer`. It checks the exact start, goal, action digest and replay. The extra run uses a filter chosen on eight-cube development data after observing the original results. It leaves the first score unchanged.

The report matches the initial state, settled goal and camera views across conditions. It also checks physical scoring sites and sample image estimates. The [calibration script](../experiments/packing/camera_calibration.py) uses only the development stream. To regenerate the original frames from the stored actions, use the pinned upstream environments, NVIDIA EGL and the documented renderer versions. Exact pixel hashes can vary across graphics implementations. `visual_study replay` renders and checks each frame. Use the Python example below to save the frames as separate RGB strips for any recorded trial.

```bash
python -m experiments.packing.camera_calibration
python -m experiments.packing.score_sites 8 12 16 --workers 3
python -m experiments.packing.visual_study replay --sizes 8 --workers 4
python tools/artifacts.py fetch multimodal-motor
python -m experiments.packing.visual_study proposals --sizes 8 --workers 4
```

```python
from pathlib import Path
import cv2
import numpy as np
from experiments.packing import visual_study as v

key = "pictures", 8, 2024, 2
i = 3
env, cam = v.fixture(key[1])
out = Path("artifacts/frames")
out.mkdir(parents=True, exist_ok=False)
tape = v.unpack(v.read(key))[i]
def save():
    x = cam()
    index = len(list(out.glob("*.png")))
    assert cv2.imwrite(str(out / f"{index:03}.png"), np.vstack(x)[:, :, ::-1])
    return x

try:
    replay = v.episode(env, save, *key, i, tape)
    for k in replay:
        np.testing.assert_array_equal(replay[k], tape[k])
finally:
    cam.close()
    env.close()
```

The first saved frame always shows the settled target. This records all four views before the two-view mask. The Coordinates run discards the target image. For fresh actions use a clean checkout with `multimodal-motor` and no camera archive. Run `python -m experiments.packing.visual_study run --sizes 8 --workers 4`, then replay, reconstruct and check the report as above.

## Timing the state planner

In the packing environment, check the [summaries](../benchmarks/packing/kinetic.md#eight-action-planner-latency) and measure on your CPU with the recorded state inputs. Use a new output path for each run.

```bash
python tools/artifacts.py fetch multimodal-motor packing-kinetic-8 packing-kinetic-16
python -m experiments.packing.planner_latency
python -m experiments.packing.planner_latency --measure local-times.json
```

## Filtering thin markings

Check the [fresh two- and four-view test](../benchmarks/packing/seams.md#fresh-results) with the packing dependencies.

```bash
python tools/artifacts.py fetch packing-seams
python -m experiments.packing.seam_report
```

To replay the recorded commands, fetch `multimodal-motor`, follow the simulator and renderer setup above, and run `python -m experiments.packing.seam_study replay --workers 4`. That step checks optical estimates on every scan and action generation on group 42. Use `python -m experiments.packing.seam_contact` to audit the four-way failure, including a comparison of ordinary and single-substep runs. Use `python -m experiments.packing.seam_pilot --workers 4` for the 23 previously known timeouts. To run the 400 new starts with fresh actions, use a clean checkout with the motor weights alone. Run `python -m experiments.packing.seam_study run --workers 4` before replay.
## Cross-camera switches

The [event test](../benchmarks/packing/sensors.md#results) uses two independently fitted optical sensors. The public files contain their fitted pixels, sign tables, training votes, held-out votes, contact positions, evaluation references and hashes. Verify the complete rank and action results without MuJoCo, CUDA or the source images in the packing environment.

```bash
python tools/artifacts.py fetch packing-lights packing-sensors
python -m experiments.packing.event_fit
python -m experiments.packing.event_report
python -m experiments.packing.event_errors
```

In `sensors_results.csv` each method has 1,835 comparisons. Columns `a` and `b` are event row indices in the source archive. Bit `j` in the unsigned integers `required` and `predicted` marks press `j` in the evaluation order. The ordering used in the prediction comes from nearest wrist centers. Only the evaluator converts the plan to numerical reference order.

To regenerate the pixels use [the source play log](https://rail.eecs.berkeley.edu/datasets/ogbench/puzzle-4x6-play-v0.npz) in `sources/board/`. Its SHA-256 is `8d3de9cad77874484367d492540baac385cb487cf94b2649547770bf7d0b6c9f`. Use the pinned Linux rendering environment with EGL described above. Byte-exact RGB checks can depend on the GPU and graphics driver. To check in place, keep the published sensor archive. To refit in a fresh directory, fetch only `packing-lights` and use the same commands.

```bash
python -m experiments.packing.event_frames extract a b dev_a dev_b
python -m experiments.packing.event_fit --fit
python -m experiments.packing.event_capture development
python -m experiments.packing.event_capture test
python -m experiments.packing.event_report
python -m experiments.packing.event_errors
```
## Visual press execution

For [the closed-loop trial](../benchmarks/packing/press.md#results) the numeric switch data are an evaluation reference. The policy reads two camera votes and arm channels. The first report checks rollout logs, counterpart starting states, state changes, planned presses and both receipts. The second compares phases after scoring.

```bash
python tools/artifacts.py fetch packing-lights packing-sensors packing-press
python -m experiments.packing.press_report
python -m experiments.packing.press_motion
```

Use the pinned Linux simulator stack, EGL and PyTorch for complete reconstruction. The physics replay uses the recorded actions and the two learned visual sensors. The proposal reconstruction uses the arm inputs and observed pixel votes only, and does not open the simulator. With a fresh `results/packing/press` directory and published protocol, insert `python -m experiments.packing.press_study run --workers 4` after fetching the motor weights below to regenerate the runs. Retain `packing-sensors` and `packing-lights`.

```bash
python tools/artifacts.py fetch multimodal-motor
python -m experiments.packing.press_study replay --workers 4
python -m experiments.packing.press_study proposals --workers 4
python -m experiments.packing.press_report
```

## Larger scenes

For [the larger visual replication](../benchmarks/packing/seam_counts.md) the scoring script first checks the registered program, seeds, actual pose targets, scan masks and replay receipts. Each size can be verified separately.

```bash
python tools/artifacts.py fetch packing-seams-12 packing-seams-16
python -m experiments.packing.seam_comparison 12 16
```

To regenerate from an empty results directory on the same simulator stack, retain the locks, fetch `multimodal-motor`, then run the following. The `--sizes` option accepts 12 and 16.

```bash
python -m experiments.packing.seam_counts run --workers 4 --sizes 12
python -m experiments.packing.seam_counts replay --workers 4 --sizes 12
python -m experiments.packing.seam_comparison 12
```

## Simulated button loads

To audit the [contact experiment](../benchmarks/packing/contact_switch.md#results) without running a simulator, install the packing dependencies, then run the commands below. The report reads both arms' recorded observations, change times, command traces, independent receipts and 2 ms contact loads.

```bash
python tools/artifacts.py fetch packing-lights packing-sensors packing-contact-official packing-contact-random
python -m experiments.packing.contact_report
python -m experiments.packing.contact_tail
```

Use the pinned simulator stack and fetch `multimodal-motor` to reconstruct each proposal and replay each command under the load instrument. Start in an empty `results/packing/contact_switch` directory for a complete rerun. To recheck only physics and decisions from the release, skip `run`.

```bash
python -m experiments.packing.contact_switch run --workers 4
python -m experiments.packing.contact_switch replay --workers 4
python -m experiments.packing.contact_switch proposals --workers 4
python -m experiments.packing.contact_report
python -m experiments.packing.contact_tail
```

## Missing camera observations

For the [sparse-camera study](../benchmarks/packing/memory.md), fetch the motion weights and the complete trial archive for the size of interest. The first command after download checks the protocol, disjoint starts, matching initial inputs, camera schedule, replay receipts and reported results. The next scores the same recorded movements with every estimator, including the learned one, before any optical correction.

```bash
python tools/artifacts.py fetch packing-coupling packing-memory-12
python -m experiments.packing.memory_report 12
python -m experiments.packing.common_updates 12
```

For sixteen cubes, fetch `packing-memory-16` instead of `packing-memory-12` and use `16` for both analyses.

To regenerate, use the simulator and renderer from the camera section. Keep the published registration and fetch `multimodal-motor` and `packing-coupling` into a checkout with no existing sparse-camera trial data. Retain the earlier camera and filter result CSVs from Git for overlap checks. Each invocation accepts `--sizes 12` or `--sizes 16`.

```bash
python -m experiments.packing.memory_study run --sizes 12 --workers 4
python -m experiments.packing.memory_study replay --sizes 12 --workers 4
python -m experiments.packing.memory_report 12
python -m experiments.packing.common_updates 12
```

For a renderer and physics audit of an existing trial archive, run only the replay stage with the motor and motion weights available. Use the reports directly to check the stored receipts without regenerating observations.
