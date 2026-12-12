# Train, evaluate and replay Push-T Pro

This guide separates three questions. Can the policy emit a valid command? Do the saved actions reproduce the reported scores? Can a new model learn the behavior from play? The first works on CPU. The latter two use Linux and CUDA.

Run commands from the repository root. Use distinct checkouts for archived replays and for training new models. This protects the original files and keeps the evaluation records unambiguous.

## 1. Use the released checkpoints

Install the package using the [quick start](../README.md#try-it-on-cpu). Authenticate GitHub CLI to an account with access to this private repository. The download helper verifies every model against the SHA-256 registry before installation. It refuses to replace a conflicting local file.

```bash
python tools/fetch_pro.py
python examples/pusht_pro.py
python -m pytest -q
```

The example creates two synthetic RGB arrays and asks the seed-0 model for its first action. A valid action has two finite elements in [−1, 1]. The [model card](../MODEL_CARD.md) describes the exact camera contract. For real benchmark frames saved as RGB PNGs, use the image extra.

```bash
python -m pip install -e '.[images]'
fiber-jepa plan --checkpoint models/pro_0.pt --current current.png --goal goal.png
```

For sequential control, retain one controller across steps so that command history and previously successful paths remain available.

```python
from examples.pusht_pro import scene
from fiberjepa import PushTProController

agent = PushTProController("models/pro_0.pt", device="cpu")
agent.reset(scene((144, 91), (82, 42)))
action = agent.act(scene((99, 91), (57, 110)))
print(action)
```

Pass a fresh observation after applying each action. Call `reset` again when the goal changes. An eager, single-scene controller samples a different stream of candidates from the full batched CUDA evaluation.

## 2. Prepare a Linux environment

The reference runs used Linux x86-64, Python 3.12, PyTorch 2.8.0 with CUDA 12.8, NumPy 2.2.6, Warp 1.19.0 and an NVIDIA A100 with 80 GB. These describe the measured system. We have not established a minimum GPU memory requirement. Git and a CUDA-compatible driver must be available.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements/pro.txt -e .
bash scripts/pro_setup.sh --code-only
source scripts/pro_env.sh
python tools/check_pro.py --upstream
```

The setup script checks out [jepa-dojo at a fixed revision](https://github.com/halcdev/jepa-dojo/tree/24f06e93ef572a6c72ff5e7ee66b9609aec57e1b). It verifies the exact upstream source hashes in the registry. The policy runs in the isolated process created by that grader. Use a normal Python interpreter with assertions enabled for all research scripts.

## 3. Replay archived actions

In the replay checkout, download the [private release](https://github.com/tomdif/FiberJepa/releases/tag/pusht-pro-v1) and its action traces.

```bash
python tools/fetch_pro.py --with-traces
python tools/check_pro.py --weights --upstream --traces results/pro
for run in test0 test42 test3072; do
  python scripts/pro_replay.py "$run" --split test
done
```

This runs the judge on the saved commands. It never asks the model to plan a new test trajectory. The replay module recomputes first-hit steps, solution counts, confidence intervals, median command counts and difficulty groups. The archived records remain in `benchmarks/pusht-pro/`. New audits go under `results/pro/`. The same command with `--split dev` supports `dev0`, `trim0`, `trim42` and `trim3072`.

The [trace bundle](../benchmarks/pusht-pro/traces.json) contains only the controller's own numeric records and estimated goal features. There are no raw images, simulator snapshots or training examples in the bundle. Each NPZ holds `goal[500, 6]` and `records[steps, 500, 21]`. The 21 channels concatenate the 15-element history-augmented observation, two proposed actions, distance, angular error in radians, recovery countdown and predicted cost. The judge zeros actions for tasks that are already solved.

## 4. Train from play

Start with a fresh training checkout and follow section 2. The next command generates the official play data using the upstream default parameters. It can take several minutes. An incompatible play digest stops preparation.

```bash
bash scripts/pro_setup.sh
source scripts/pro_env.sh
python -u scripts/pro_cache.py
for seed in 0 42 3072; do
  python -u scripts/train_pro.py --seed "$seed"
done
python -u scripts/pro_panel.py develop
```

The cache builder renders 2,000 goal-free episodes, each with 200 transitions. The renderer receives stored poses. The model trains on actions and six visual measurements extracted from the rendered images. Only episodes 0–1,899 contribute to kernel fitting and parameter updates. The final 100 episodes supply validation windows. The digest of the entire play array collection is `8d3a37dad7a5`.

The trainer uses 20,000 AdamW updates with batch size 1,536. A quarter of the schedule is spent at each prediction horizon of 1, 2, 4 and 6 actions. A batch mixes uniform, moving-contact and high-motion or wall-adjacent examples in equal parts. The schedule uses a peak learning rate of 0.0018, weight decay 0.008 and gradient norm clipping at 1. Saved weights are an exponential moving average of the online network. Selection uses the final step, indexed 19,999.

An optional short training check writes to a different name. It tests the code path only. The grader requires a full fit.

```bash
python scripts/train_pro.py --steps 80 --bs 48 --save models/smoke.pt --no-graph
```

## 5. Isolate the predictive embedding loss

Train the matched control with its own filename. It keeps the visual measurements, pose prediction, variance floor, architecture and planner. The direct latent matching coefficient changes from 0.55 to zero. Use development tasks for this comparison.

```bash
for seed in 0 42 3072; do
  python scripts/train_pro.py --seed "$seed" --no-match --save "models/pro_control_$seed.pt"
done
python scripts/pro_panel.py control
```

## 6. Record a new evaluation

The reported public test panel has already been used. Reserve any genuinely new claim for independent tasks. For a replica of the historical protocol in a clean training checkout, first freeze the new files and only then invoke the isolated grader.

```bash
python scripts/pro_panel.py freeze
python scripts/pro_panel.py test
```

The new lock goes in `reports/pro_lock.json`. It must remain distinct from the [historical lock](../benchmarks/pusht-pro/lock.json). The script refuses a second run into an existing result path and checks the source files, grader, data and weights against the new lock. Preserve the first output, including any failed run. Follow the [benchmark rules](https://github.com/halcdev/jepa-dojo/blob/24f06e93ef572a6c72ff5e7ee66b9609aec57e1b/jepa_dojo/pusht_pro/README.md#rules).

Different CUDA versions, kernels, numerical settings, active task counts and batch sizes can change the random candidates selected. A fresh training run also embeds timing information in its checkpoint. Expect new hashes. The recorded hashes identify specific artifacts and protect against silent substitution.

## 7. Compare action proposals on development tasks

The [development study](../benchmarks/pusht-pro/controls/README.md) uses the final fits from section 4 and a registry from section 6. Only the freeze step is required to run this study. You can leave the public test untouched. The runner refuses to overwrite earlier files.

```bash
python scripts/pro_study.py --methods uniform smooth static
python tools/check_ablations.py
```

The first command runs and replays nine evaluations on the development split. The second command checks the historical results under `benchmarks/`. For a fresh experiment, use the hit arrays under `results/pro/dev/` with the `outcomes` and `paired` functions in the [analysis script](../tools/check_ablations.py). Each array must follow the same task order.
