# Can the same JEPA respond to a change in robot dynamics?

We test [Fiber Transport](../../../experiments/paarbench/fiber_transport/README.md) on all four point-maze settings in [PAARBench at 0695d8e0](https://github.com/ThomasWalker1/PAARBench/tree/0695d8e0649575ecc025a802a4ba0c9de0da4824). We know the upstream reference scores and have seen the target format and counts. Development so far covers robust fitting on the source training states, a rendering check at a synthetic start, algebra tests and a 50-row gradient check with generated inputs. There has been no scored run of this method. These will be local measurements with no external submission.

## Protocol

1. Retain the original model, immutable target corpora, optimizer, cost, budgets and unmodified MuJoCo environments. Use the standard batched planner. It sees the observation stream and replans every five commands up to 20 times. Success is the first checkpoint with Euclidean position error strictly below 0.5. The benchmark logs distance over the larger state as well. That quantity is a separate metric.
2. Estimate two linear moments using the public source trajectories, as implemented in [maze_response.py](../../../experiments/paarbench/maze_response.py). Fit the change in free motion independently from each episode's executed substeps. Map copies of both observed and hypothetical commands to the corresponding inputs of the pretrained predictor. The underlying planner issues its original actions. The unknown dynamics setting, grid, future observations, success flag and endpoint error are unavailable to the adaptation code.
3. Use the [registered method configuration](../../../experiments/paarbench/fiber_transport/method.yaml). Select the online learning rate with the official rule on the 50 `maze_medium` selection episodes at seed 0, including any boundary expansion. No other axes. Freeze the choice for the original medium maze and all three shifts. Each setting uses all 50 starts for each of seeds 100, 200 and 300. Report the sweep cost, every selected and test result, and any interrupted cells.
4. For the two dynamics shifts, disable the action correction alone at the same selected learning rate. Use the [upstream column API](../../../experiments/paarbench/maze_control.py) with the same batching and environment. This is a conditional comparison. There is no independent tuning of this control.
5. The primary estimate is the paired change in success versus that control, averaged over low density and high damping. These two settings and the nominal medium maze reuse the same 150 start–goal pairs. For a two-sided 95% percentile interval, average the two differences per pair, resample 150 pairs with replacement, and repeat 20,000 times with NumPy PCG64 seed 1653201. A positive lower bound supports the contribution of action transport on these cohorts. The unit of analysis is a matched puzzle, conditional on the particular medium maze and fitted base model.
6. Also report the individual conditions and comparisons to the published batched Frozen and isolated AdaJEPA v2 runs. The layout-shift experiment uses a different target corpus and some layouts may repeat. These comparisons are descriptive. Success here cannot establish performance on the pushing environments or a physical robot.

## Setup

Follow the [upstream maze instructions](https://github.com/ThomasWalker1/PAARBench/blob/0695d8e0649575ecc025a802a4ba0c9de0da4824/docs/MAZE.md). We use the [MuJoCo 2.1.0 Linux archive](https://github.com/google-deepmind/mujoco/releases/tag/2.1.0) checked against the release SHA-256, the repository's locked `maze` and `dev` extras and the OSMesa CPU renderer. Our runtime uses local Ubuntu development libraries with `MUJOCO_PY_FORCE_CPU=1`, `LP_NUM_THREADS=1` and CUDA for the predictor and optimization. We stage only the motion records and layout metadata required in the [maze manifest](https://github.com/ThomasWalker1/PAARBench/blob/0695d8e0649575ecc025a802a4ba0c9de0da4824/MAZE_ARTIFACTS.sha256). The original data links are in [AdaJEPA](https://github.com/agentic-learning-ai-lab/adajepa/blob/a29975964f966f2836a2c7e26f464367c795c333/README.md).

From the FiberJepa checkout with PAARBench at `research/PAARBench` and its environment activated, install in a fresh upstream directory and run the following commands.

```bash
cp -R experiments/paarbench/fiber_transport research/PAARBench/methods/
cp experiments/paarbench/fiber_bridge/adapter.py research/PAARBench/methods/fiber_transport/fiber_bridge_core.py
cd research/PAARBench
python scripts/download_checkpoints.py settings
python scripts/verify_maze_artifacts.py --manifest MAZE_ARTIFACTS.sha256
python ../../experiments/paarbench/maze_response.py
python scripts/validate_method.py fiber_transport
for setting in maze_medium maze_medium_low_density maze_medium_high_damping maze_diverse
do
  python scripts/evaluate.py fiber_transport --setting "$setting" --gpus 0
done
PYTHONPATH=. python ../../experiments/paarbench/maze_control.py
```
