# Learning effects before planning a sequence of presses

[W0](https://github.com/Skalvv12/w0/blob/bc42ea1298456a30eeb7e9664aea786e4ac87869/results/puzzle_4x6_5m_8seed.json) reports 370 successes on 400 official 4 × 6 Lights Out trials. Can a physical controller trained on cube play also operate a bank of buttons? One press changes several lights. Reaching the right switch is only half the problem.

## A geometric hypothesis

Suppose an event is its own inverse and preserves distances. In a suitable coordinate system it reflects a subspace. Let `x` and `y` be vectors before and after the event. The change `y − x` lies in the subspace that changes sign. Collect those differences, take an orthonormal basis of their span, and flip only the component of a new input inside that span. If the observed differences cover that subspace, the effect on any state is determined.

Apply this hypothesis to the ordinary state observations. Encode off and on as opposite signs. Apply a single dense orthogonal mixing to the 24 entries, independent of the board geometry. The encoder here is fixed. The [fitted linear operators](../../fiberjepa/reflections.py) act on the entire mixed state. They are a separate structured predictive model, not a neural JEPA trained end to end. They need no grid adjacency, goal index, reward or simulator access. Binary switching makes this a particularly favorable problem.

Use [official offline play](https://rail.eecs.berkeley.edu/datasets/ogbench/puzzle-4x6-play-v0.npz). Detect changes without crossing episode boundaries. Label the event by the largest observed button depression at that instant. Estimate a typical XYZ contact pose and wrist direction for each event from the arm state. This is supervision from public state channels, including button depths. No simulator-private coordinates, task labels or rendered inputs are supplied.

## Development and data exposure

We inspected the first 100 play episodes. In the first 16 episodes every switch was represented and the combined rank of the change spans reached a plateau. Use these 16 episodes, 16,000 transitions and 463 change events, for the controller. No claim that this is a minimum. The fits and comparisons at 4 to 100 episodes are exploratory. On the next 200 episodes, reflection predicted every one of 5,814 observed changes exactly. Unrestricted least squares on displacement predicted 2,920 and an orthogonal fit 2,182. A simple bit-change table also predicted all 5,814. Both matrix alternatives caught up by 32 episodes. The original GripJEPA arm and control baselines additionally use earlier cube data.

[Offline fit](../../experiments/packing/lights_fit.py) · [Controller](../../experiments/packing/lights.py) · [Execution](../../experiments/packing/lights_study.py) · [Lock](lights.json)

## Protocol fixed before the full board evaluation

Find a short subset of presses by enumerating the first half from the start and the other half in reverse from the goal. Compare full latent vectors at the meeting point. This assumes the effects commute, so each press is needed at most once and the closest available button can be served first. Verify this structure on the fitted operators. Search is exponential in half the switch count. The physical procedure closes the fingers, moves above each estimated contact site, presses and withdraws. Replan on an unexpected observed change.

Use the official OGBench 1.2.2 task, 1,000-action deadline, current state, binary oracle goal and first simultaneous success. Keep all five fixed boards. Run 80 arm initializations each with identical episodes for each method. As in the cube study, initialize the otherwise unseeded random generators for the five actions used during goal settling. The frozen arm models are the same ones used in the [count study](README.md). A development run of one reset per task solved 5/5 with GripJEPA and 5/5 with affine feedback. Exclude these starts.

Compare the following methods on identical starts. Primary outcomes are full-board success and actions saved by the neural controller versus affine feedback, charging failures the full deadline. Use 20,000 paired draws stratified by task. Record every unexpected event, failed press attempt and action. Replay each trace without the policy. Report the upstream rates separately. Our differences in data selection, state structure, feedback and planning prevent a controlled comparison to W0.

| Run | Event prediction and search | Arm control |
| --- | --- | --- |
| Fiber | Learned reflections and two-sided search | GripJEPA |
| Affine | Same | Linear regression with lag |
| Linear | Same | Static gain |
| Bits | Empirical flip table and binary elimination | GripJEPA |

## Results

Every controller solved every board. Each executed 5,280 intended changes. No press missed or changed an unexpected light pattern. The hardest task required 24 presses. The four controllers all got 80/80 there. [W0's published breakdown](lights_reference.json) gives 60/80 on that task and 370/400 overall. Those are reported results on a different evaluation stream.

| Planner and controller | Solved | Mean commands | Worst | Commands saved by Fiber, 95% paired interval |
| --- | ---: | ---: | ---: | ---: |
| Reflections with GripJEPA | 400/400 | 205.69 | 355 | — |
| Reflections with affine control | 400/400 | 213.96 | 371 | 8.27 [7.86, 8.67] |
| Reflections with static gain | 400/400 | 211.64 | 362 | 5.95 [5.26, 6.65] |
| Binary elimination with GripJEPA | 400/400 | 205.69 | 355 | 0 [0, 0] |

GripJEPA used fewer actions than affine control on 393 starts and more on seven. The two planners with GripJEPA issued **identical actions on all 400 starts**. In the learned coordinate system, conjugating each bit-flip table by the mixing matrix recovers its fitted reflection to absolute tolerance `1e-10`. The geometric model recovered the switch algebra. The command savings came from controlling the arm.

| Task | Presses per episode | Mean commands with GripJEPA | All local methods, each | W0 reported |
| --- | ---: | ---: | ---: | ---: |
| 1 | 6 | 106.48 | 80/80 | 80/80 |
| 2 | 8 | 153.84 | 80/80 | 80/80 |
| 3 | 12 | 189.23 | 80/80 | 76/80 |
| 4 | 16 | 236.06 | 80/80 | 74/80 |
| 5 | 24 | 342.84 | 80/80 | 60/80 |

The 400 distinct starts contain only **five distinct board and goal pairs**. The intervals measure sensitivity to resets within those five tasks. They say little about a new wiring pattern, noisy sensing or a different puzzle. All 334,786 simulator commands were replayed independently.

[1,600 trials](lights.csv) · [Fit, actions and receipts](https://github.com/tomdif/FiberJepa/releases/download/research-v1/packing-lights.zip) · [Detailed results](lights_results.json) · [Reproduction](../../docs/packing.md#lights-out)

The [exhaustive follow-up](distance.md#results) recovers the exact shortest set for every 4 × 6 relative board directly from these operators. The bit table also succeeds on all 16,777,216. This calculation covers logical changes only.
