# R1Pro and BEHAVIOR-1K

**How far does the idea of a control response carry from a planar pusher to a mobile manipulator?** This is a task-specific experiment on `turning_on_radio`, one of the [2026 BEHAVIOR Challenge](https://github.com/StanfordVL/BEHAVIOR-1K/blob/main/docs/challenge/evaluation.md) tasks. Neither recorded-data prediction nor loading a household scene counts as completing the task.

[Public data manifest](radio.json) · [Fitted geometry](response.json) · [Prediction errors](errors.json) · [Weights](https://github.com/tomdif/FiberJepa/releases/download/research-v1/radio-models.zip) · [Checksums](../artifacts/radio-models.json)

**Live result.** On [ten public radio instances](public.md), Fiber, Linear and Direct each achieved 10 / 10. Their arm paths differed. All reached the switch on the first approach. See the [simulator setup and verification guide](environment.md) for this unofficial compatibility run.

## Can we predict the hand's position?

The predictor receives the measured joints and a proposed sequence of commands. On held-out demonstrations the commands are the human operator's actions. We measure Euclidean error between the predicted and measured end effector in the robot's coordinate frame. Smaller is better. A base moving through the room can keep both hands fixed in this frame.

| Arm | Commands | Windows | Hold position | Last command | Linear response | Fiber residual | Fiber 95th percentile |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Left | 1 | 78,978 | 1.852 | 2.717 | **0.916** | 0.993 | 3.191 |
| Right | 1 | 78,978 | 1.897 | 2.594 | **0.949** | 1.110 | 4.140 |
| Left | 16 | 4,921 | 25.740 | 2.814 | 1.851 | **0.900** | 2.133 |
| Right | 16 | 4,921 | 25.904 | 2.690 | 1.853 | **0.985** | 2.647 |
| Left | 32 | 2,448 | 48.043 | 3.061 | 1.948 | **1.016** | 2.096 |
| Right | 32 | 2,448 | 47.613 | 2.902 | 1.986 | **1.125** | 2.922 |

Errors are **millimeters**. All columns except the last are means. At 30 Hz, 16 commands span 0.533 seconds. Windows use nonoverlapping action sequences inside an episode. Adjacent windows share a boundary state. Both arms, all horizons and all four methods share the same 40 episodes. Treat this as descriptive, exploratory validation. We used the split while developing the method. Many recorded windows contain very little arm motion.

Holding keeps the current estimated position. The last-command control treats commanded joint positions as achieved. Linear response smooths commands with a fitted gain per joint. The nonlinear correction improves the 16- and 32-action forecasts on both arms. **At one action the linear response wins on mean positional error.** An improvement in forecasting given the actions says little about selecting a good action in a new room.

## Data and method

1. Fetch the [public demonstration dataset](https://huggingface.co/datasets/behavior-1k/2026-challenge-demos/tree/4f50b44796641a4d526a19d9aeadc8aa51e2f2c2), restricted to task 0. We verified 32 files totaling 5,226,352,865 bytes. Of 429,928 frames, the first 160 episodes contribute 350,910 frames to fitting. We reserve episodes 160–199 for offline validation. No simulator assets or public evaluation instances enter these fits.
2. Identify link vectors and rotations from training observations. Use three moving torso joints and seven arm joints on each side. The [link fit](../../experiments/behavior/response.py) also learns a head camera transform. On 79,018 validation frames, converting **measured** joints to the same frame's pose gives median errors of 0.026 mm at the head, 0.179 mm on the left and 0.193 mm on the right. That is a check of the coordinate system, separate from future prediction.
3. Fit the per-joint response $q_{t+1}=q_t+a(u_t-q_t)$. Learn a correction to this rollout from the filtered joint angles and the current and two preceding commands. The [training objective](../../experiments/behavior/train.py) compares a shared frozen embedding of the predicted and recorded future state at each step. It contains the learned end-effector position, scaled rotation matrix and sine and cosine joint coordinates. It was learned with explicit pose supervision. Each of the two 50–96–96–10 predictors has 15,178 trainable parameters. Gains and geometry are additional fitted parameters.
4. The [inference code](../../experiments/behavior/forecast.py) also projects alternative action sequences onto a shared endpoint of the linear response. The nonlinear forecast and a real contact can change this endpoint. The arm model does not predict where an unsecured radio will slide. Appearance and tabletop geometry enter through a separate, hand-designed [RGB-D detector](../../experiments/behavior/perception.py).

## Verify or retrain

The policy environment uses Python 3.12, separate from the simulator. On the training machine we used PyTorch 2.8.0 with CUDA 12.8. The weight, geometry and demo verification works on CPU. The [download](../../experiments/behavior/demos.py) includes all three cameras for the 200 demonstrations, including unused wrists. The file list includes dataset-level metadata. It checks the pinned upstream hashes before parsing.

```bash
python3.12 -m venv .venv-radio
source .venv-radio/bin/activate
python -m pip install torch==2.8.0 -r experiments/behavior/requirements.txt
python tools/artifacts.py fetch radio-models
python -m experiments.behavior.demos
cmp demos/radio.json benchmarks/behavior/radio.json
python -m experiments.behavior.verify
```

Train into a new directory. The model uses 21,847 full 16-action windows per arm and 6,000 optimization steps with 1,024 sampled time points per step. It saves the final parameters without checkpoint selection. The verifier above checks the **released** files. Compare a retrained model using its own `errors.json` since floating-point results can vary.

```bash
python -m experiments.behavior.response --out runs/radio/response.json
python -m experiments.behavior.train --geometry runs/radio/response.json --out runs/radio
```

## Live simulation

See the [14 training pilots](training.md), including timeouts and early versions that never pressed the switch. The [public test protocol](public-protocol.md) and [code and evaluator hashes](public-lock.json) cover a separate comparison of three planners on ten public instances.

This is a local research pilot. Isaac Sim 5.1 in the recommended release family crashed on this host during RTX initialization. We reproduced that failure independently of OmniGibson. [Stanford's Isaac Sim 6.2 migration](https://github.com/StanfordVL/BEHAVIOR-1K/commit/cd28eb2f978d3120c9ef8fd6ec0d4e3b25741def) loaded the training scene and accepted the evaluator's zero-action policy. The simulator version can affect physics, rendering and success. Keep this compatibility run separate from official results.

The [demonstrations](https://huggingface.co/datasets/behavior-1k/2026-challenge-demos#license) are public under MIT. Get the simulator, robot assets and BEHAVIOR Data Bundle separately through the [Stanford project](https://github.com/StanfordVL/BEHAVIOR-1K) under their respective terms. Our release contains our own fitted parameters, code and numeric findings. It contains no household assets, videos or simulator binaries. This is not a policy for physical deployment.
