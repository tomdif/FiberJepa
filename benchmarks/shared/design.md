# One image model for four simulators

The [standard controllers](../standard/README.md) change both the weights and parts of the controller for each environment. The question here is whether one fixed policy can do well across TwoRoom, Reacher, Cube and PushT. They test navigation, an arm with angular motion, a robot manipulating a cube and contact with a planar object. The tasks were chosen because all four accept bounded continuous commands and offer goal images. This is a study of a known mixture. A new robot or object class needs its own transfer test.

[Observation contract](../../fiber/shared/interface.py) · [Encoder and dynamics](../../fiber/shared/model.py) · [Planner](../../fiber/shared/planner.py) · [Training](../../experiments/shared/fit.py) · [Splits](../../experiments/shared/partition.py) · [Tests](../../tests/test_shared_model.py)

## What must stay the same?

* A single checkpoint includes one image encoder, one dynamics predictor and one proposal policy. Every observation uses 112 × 112 RGB from the current and desired scene. The policy never receives a task name or number, success flag, state coordinates or a reference action sequence. It can infer the scene type from the images.
* Each incoming history has five time steps. The adapter pads controls to five coordinates with zeros and drops unused outputs **after** planning. The model always computes all five. The primary run starts with a zero history. Any run with real pre-reset actions is reported separately. The same control scale applies everywhere. The input width and past commands can reveal properties of the system.
* No switching between specialists, per-task heads, lookup of saved plans or private simulator calls. All arms use the same start and goal selection, native reset and grading. In the matched study each rule has one command schedule across all tasks. Any sensitivity test is run across the mixture too.
* In the first training stage every fit samples equal numbers of windows from the four sources in each batch. Training uses only images and controls from demonstrations. Data selection and evaluation may use episode identity and the simulator, outside the model. In this first stage all weights are trained jointly from scratch. The [FiberOne extension](one.md) continues training with paired simulator interventions from the same training sources. It shares both the model and control rule across tasks.

## What is being combined?

A convolutional encoder learns soft visual landmarks and their spatial spread as well as whole-image features. Five coordinates are encouraged to move with the accumulated control. The other 128 encode features that change through interaction. An action-conditioned predictor learns the change in both parts after five commands. The inverse model predicts commands at several remaining horizons. A second head estimates how much total control remains. The [training losses](../../experiments/shared/loss.py) supervise both short predictions and longer rollouts.

The next real image lets the model compare the observed change with a forecast made from the previous image and the completed move. During planning it has only synthetic predictions of future changes. Candidate paths bend the proposal in different directions. A bounded projection gives each bend the same summed control, up to numerical tolerance. This preserves a linear prediction of the endpoint. The true endpoint can change with inertia, rotation or contact. The model ranks paths using the predicted final representation and, in one variant, the predicted control still needed. The controller executes a short prefix and checks again.

These choices borrow ideas from the task-specific pilots. The shared policy has no explicit wall detector, silhouette catalog, angle calculation, force labels, object masks or surface coefficients. An estimated amount of control is a proxy for the follow-up problem. It is a different training target from [Branch](../paarbench/branch/README.md).

## Development and held-out scoring

The initial feasibility run uses the original training split and 24,000 updates. Its simpler pooled model and the separate reference models are useful for diagnosis on 64 validation episodes per task. The [initial source](https://github.com/tomdif/FiberJepa/tree/088c6eb/experiments/shared) precedes the optional training-subset hook. Its training set included some sources reserved for later tests. Never report these feasibility fits on the new holdout.

The matched experiment begins with the [restricted split files](../artifacts/clear-models.json). Check their digests against the catalog and verify exclusions against the original archive. For each task sort the remaining training episode IDs, permute with NumPy PCG64 seed 155913 and remove the first 64 complete episodes. Only the remaining sources enter the image and command cache. No window can cross a source boundary.

| Environment | Restricted sources | Reserved | Remaining for fitting | Actuator width |
| --- | ---: | ---: | ---: | ---: |
| TwoRoom | 7,706 | 64 | 7,642 | 2 |
| Reacher | 318 | 64 | 254 | 2 |
| Cube | 1,178 | 64 | 1,114 | 5 |
| PushT | 3,047 | 64 | 2,983 | 2 |

Use 32,000 updates of 128 windows for the matched initial variants. A window contains five actions of optional past context, the current image and 25 commands with a new observation every five commands. Half the histories are hidden at the first observation. We keep native recorded values in the training data and constrain output moves to [−1, 1].

Use the validation episodes to choose settings and improve the design. Evaluate the four tasks with equal weight and inspect the weakest task. Never assemble a row by taking the best version on each task. Report the full deadline curve and capped command cost as well as 50-command success. Freeze the final rule, models, draws and comparison before scoring the newly reserved set. Distinguish these episodes from public reference starts and any unfamiliar environments. Sharing parameters across tasks is a different test from learning to act in an environment missing from training.
