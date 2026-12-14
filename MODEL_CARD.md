# Fiber-JEPA model cards

**[Fiber-JEPA Multimodal, thirteen sources](benchmarks/multimodal/thirteen.md)** is the default for local file prediction. The [same 4,998,714 parameters](benchmarks/multimodal/integration.md) serve robot and sensor forecasting, spoken and written retrieval and image-goal simulation.

**[Fiber-JEPA Multimodal Small](benchmarks/multimodal/model-card.md)** is the shared predictive model for speech, images, text, actions, motion and contact. Its 4,436,016 parameters serve all eleven training sources. See [inputs and outputs](benchmarks/multimodal/model-card.md#observation-and-prediction-contract), [training and limitations](benchmarks/multimodal/model-card.md#learning-and-evaluation) and [held-out results](benchmarks/multimodal/results.md).

The rest of this page covers the earlier visual pushing models, which have separate checkpoints, planners and evaluation protocols.

## Fiber-JEPA for Push-T Pro

**Release** [pusht-pro-v1](https://github.com/tomdif/FiberJepa/releases/tag/pusht-pro-v1) · **Code** [SurfaceJEPA](fiber/pro/model.py) · **Policy** [ArcSearch](fiber/pro/search.py) · **Recipe** [training and replay](docs/push-t-pro.md)

## Intended use

These three checkpoints support research on goal-conditioned, closed-loop pushing in the Push-T Pro simulator. They share the same architecture, data partition and planner. Training seeds 0, 42 and 3072 identify distinct fits. Seed 0 is the designated primary model.

The inputs, dynamics and action conventions are specific to the simulator. The policy has no calibrated behavior for physical hardware, people in the workspace, unexpected obstacles, camera motion, changing lighting, different geometries or different dynamics. No physical robot deployment was evaluated.

## Input and output contract

| Interface | Shape | Meaning |
| --- | --- | --- |
| Goal and current frame | `[B, 224, 224, 3]` | RGB, uint8, fixed camera, benchmark palette |
| Optical code | `[B, 6]` | Pusher center, block center, orientation cosine and sine |
| Controller state | `[B, 15]` | Optical code, last two commands and estimated motion |
| Embedding | `[B, 32]` | Learned projection of 66 geometric and temporal features |
| Command | `[B, 2]` | Relative target movement in [−1, 1]², executed by the benchmark controller |

The policy sees images and retains its own action and observation history. It does not receive the simulator pose, contacts, reward, task identifier or solved flag. Post-run replay uses the simulator to measure accuracy.

## Model and search

There are **112,869 trainable parameters** in one SurfaceJEPA network. A fitted three-tap impulse response, shape constants, a color detector, a search procedure and recovery logic sit outside this count. A parameter count alone is a poor proxy for system latency.

The joint encoder maps features to an embedding. An action-conditioned network predicts departures from free pusher motion, block translation, rotation and a change in the embedding. Training combines multi-step motion error, predicted embedding agreement and a variance floor. The motion targets are derived from the camera images. This is a hybrid objective. The planner scores predicted physical features and action costs.

The planner samples 192 candidates for a 14-step horizon. It performs two rounds, keeps eight plans, executes one command and repeats. The first round combines approach-and-stroke proposals with perturbed plans from the previous step. Eight steps of recovery can be triggered after 17 steps without sufficient improvement. When the block appears close enough, the policy counteracts pusher momentum while the grader checks its settling condition.

## Training data and evaluation

The upstream generator provides 400,000 transitions of goal-free simulated play. Its scripted explorer uses state to generate actions. Training consumes 380,000 transitions and the remaining 20,000 provide validation. The training code renders stored simulator poses into RGB. Geometric features from these images and recorded actions form the model inputs.

The [frozen registry](benchmarks/pusht-pro/lock.json) lists all three original checkpoint hashes. Each final model solved all 500 public test tasks. Median commands were 26, 25 and 26. The three models faced the same tasks. The [first development failure](benchmarks/pusht-pro/README.md#how-the-detector-changed) led to a detector revision before the test runs.

These measurements evaluate the entire controller. Matching an unseen representation is one training signal. A [matched training control](benchmarks/pusht-pro/controls/README.md) also solved every development task with a similar mean cost. A solved panel does not establish a zero failure probability.

## Contour checkpoints

The [Contour study](benchmarks/contour/README.md) covers a family of asymmetric two-rectangle objects and fixed oblique views. The new [FrameJEPA](fiber/contour/model.py) has **80,741 parameters**, including a 32-dimensional representation. Estimated shape, camera mapping, response calibration and planner state sit outside this count. Input and output tensors use the same shapes as Pro. Use `python examples/contour.py` after installing the contour extra and fetching `contour-models`.

The twelve checkpoints cover three seeds for each of four training conditions. `radial` uses the original T play, `fixed` uses short pursuit episodes with a T, and `contour` and `unmatched` use the same pursuit episodes with varied shapes. Only `unmatched` disables future embedding agreement. Each condition fits 380,000 training transitions and reserves 20,000. Validation errors do not select the checkpoint. Use `models/contour_0.pt` for the first full fit.

All 2,400 fresh tasks in the custom transfer test were run with each fit. Contour solved 5,416 of 7,200 attempts in the 25-command test. The controller assumes a visible square board, known palette, rigid joined rectangles, familiar dynamics and a static viewpoint. Its deadline and visual assumptions are specific to this experiment.

## Known limits

- The detector assumes the colors, scale and outline of the benchmark. A missing mask is not a reliable abstention signal.
- An estimated endpoint is exact only under the fitted free response and appropriate rank and feasibility conditions. Contacts and clipping can change the realized endpoint.
- Pro scores only block pose. Standard PushT also constrains the pusher. Their numbers are not interchangeable.
- Public task files allow adaptive reuse. We preserve original records and recommend separate tasks for further development.
- The controller wrapper uses the research policy's PyTorch seeding, thread and precision settings. Isolate the process if other code in the same process depends on those settings.

The original weights and source code use the [MIT license](LICENSE). See the [rights notice](NOTICE). External tools and data remain subject to their own terms.
