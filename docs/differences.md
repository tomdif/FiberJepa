# What distinguishes Fiber-JEPA?

**A robot can put its hand in the right place and still do the wrong thing.** Reaching around a mug and reaching through it can give the hand the same final position. Only one path leaves the mug where it started. That difference is the planning problem at the center of Fiber-JEPA.

## What changed in the multimodal model?

The [shared prediction network](../benchmarks/multimodal/model-card.md) applies the path idea inside a model that also handles speech, text, movement and force. The model uses the same weights to supply a goal from an utterance, read a camera and assess the effects of motor programs. Different sensors have different input formats. They use one set of scene slots and the same predictor for missing observations and future effects. The model has no task selector.

The definition of the fiber depends on the experiment. The visual planner below groups paths using a fitted free-motion response. The multimodal model groups command prefixes by their **mean and duration**. It preserves both the mean and the part left after subtracting it. Seven cosine coefficients per actuator retain this residual completely for the trained horizons. Signed area records the relative order of movement along different axes. None of these statistics guarantees identical physical endpoints after contact.

On [paired rooms](../benchmarks/multimodal/results.md) a separately trained mean-only model chose 746 correct programs in 1,024 spoken decisions. Preserving order raised that to 1,006. The room design requires different answers for identical command means. An ordinary time-ordered sequence also preserves the missing information. In the [matched comparison](../benchmarks/multimodal/order.md), ordinary chronological input solved 1,005 of the same decisions. The benefit of retaining order is clear. The best choice of coordinates depends on the measurement.

### How this fits with other multimodal JEPAs

Several research groups already train predictive models across modalities. Their supervision, datasets and evaluation targets differ.

| Work | What it predicts or constrains |
| --- | --- |
| [VL-JEPA](https://arxiv.org/abs/2512.10942) | Predicts text representations from visual context and can decode those representations into language. |
| [MJEPA](https://arxiv.org/abs/2606.25225) | Uses an audio-visual encoder with prediction both within and between modalities. |
| [U-JEPA](https://arxiv.org/abs/2611.41048) | Uses an exponential moving average teacher and pair-specific targets to align image and text without negative examples. |
| [LeJEPA](https://arxiv.org/abs/2511.08544) | Constrains the distribution of embeddings through random projections. A [Fiber training experiment](../benchmarks/multimodal/sphere.md) adapts that idea to unit-length vectors. |
| [Fiber-JEPA Multimodal](../benchmarks/multimodal/README.md) | Asks for a sensor and a time, optionally with a proposed sequence of commands or a goal. It predicts an embedding and can estimate numeric measurements. |

What makes this version worth testing is the combination. One can encode a word from a real recording, use it with the camera to score the effects of moving left or right, and use the very same predictor to estimate arm motion with stereo microphones. There are distinct input layers and explicit sensor conventions. Word and instruction pairings and physical measurements supervise the model. The released demonstration selects among supplied options. It has no free-form language generator. We have no matched performance comparison with the papers above.

## What stays fixed, and what can change?

Consider 25 commands that each move a pusher in two directions. There are 50 numbers to choose. Specifying where the pusher should finish imposes two equations in a simple linear model. If both equations are independent, 48 directions of variation remain. These choices determine where and when the pusher touches the object.

We fit a response to commands using motion observed away from contact. For a given start and recent history, the family of action sequences that reach a common predicted endpoint under this response is a **fiber**. Projection moves a candidate onto that family. A learned transition model estimates the additional changes during interaction. The [method guide](method.md) gives the equations and conditions under which the endpoint is exact.

![Three action sequences sharing a free-motion endpoint, evaluated by the same contact predictor](assets/paths.svg)

In this [seed-0 example](../tools/plot_paths.py), all three sequences move from (42, 112) to (134, 112) under the free-motion model. The contact predictor estimates 11.3, 43.0 and 20.5 pixels of block travel. The two curved paths produce predicted rotations of opposite signs. These values are model outputs from one synthetic image. Actual contact can change both the block and the pusher endpoint.

[Replay those same commands in the simulator](../benchmarks/illustration/README.md). With the block in the way, only the upper arc turns it clockwise. Contact also pushes the straight route about 8.4 table pixels away from the free-motion target.

## How the planners differ

The following comparisons describe the methods in the cited work. They do not establish a performance ranking.

| Method | Central question | How it chooses or evaluates an action |
| --- | --- | --- |
| [V-JEPA 2-AC](https://arxiv.org/abs/2506.09985) | Can video pretraining transfer to physical manipulation? | Post-train an action-conditioned predictor on robot trajectories and plan toward image goals in feature space. |
| [LeWorldModel](https://arxiv.org/abs/2603.19312) | Can a stable predictive representation be learned directly from pixels with a simple loss? | Roll out candidate commands in learned features and use the predicted distance to the goal to guide search. |
| [Hierarchical H-JEPA](https://arxiv.org/abs/2610.06805) | Can a model plan on longer time scales? | Higher levels predict farther ahead. Their plans give the lower levels intermediate targets. |
| [CF-JEPA](https://arxiv.org/abs/2610.00727) | Can the model separate changes it can control from distracting variations in the background? | Factor the latent representation by controllability. Fiber instead groups command sequences using a predicted displacement and still models indirect effects such as moving a block. |
| [Hamiltonian JEPA](https://arxiv.org/abs/2609.33497) | Can the dynamics of a controllable part of the representation be constrained by design? | Evolve an inherited control state with structured, action-driven dynamics. This and hierarchical H-JEPA are separate papers. |
| [INTACT Direct](https://arxiv.org/abs/2607.26056) | Can the model learn the inverse from a goal to commands? | Train a shared intent-to-action mapping so a goal yields a plan in one pass. A separate guarded variant verifies candidates. |
| [Fast-JEPA](https://arxiv.org/abs/2611.25927) | Can the planner compare candidate sequences more cheaply? | Initialize a goal-directed plan and directly predict outcomes of whole candidate sequences during refinement. |
| [JEPA4R](https://arxiv.org/abs/2611.19771) | Does depth provide useful geometric structure? | Learn from point clouds and use a policy head operating on the learned representation. |
| [Counterfactual World Models](https://arxiv.org/abs/2611.24778) | Given an observed transition, what would a different action have done under the same disturbance? | Combine the observed outcome with the difference between model predictions for two actions. |
| **Fiber-JEPA** | Which paths achieve the same controllable motion, and what else does each path change? | Fit the effect of commands, use it to construct feasible candidates under the approximation, then predict their effects on the rest of the scene. |

Action-conditioned prediction, inverse dynamics, goal-directed proposals and trajectory constraints all have precedent. For example, [CHOMP](https://www.ri.cmu.edu/pub_files/2013/5/CHOMP_IJRR.pdf) already treats motion as optimization over constrained trajectories. Our research contribution is the combination of an estimated command response, an explicit way to construct related candidate paths and learned predictions of their interaction effects. We do not claim priority for projection, null spaces, or all uses of control structure in representation learning.

## What the implementations actually do

1. **Explicit endpoint constraint.** The [small example](../examples/paths.py) and [matched standard PushT comparison](../scripts/anchor_test.py) use a projected endpoint. The unconstrained equation is exact in the fitted model when the requested displacement is reachable. Actuator clipping can leave a residual.
2. **Approach paths for contact.** Push-T Pro specifies a block goal and leaves the pusher free at the end. The [planner](../fiber/pro/search.py) samples ways around and into the block and converts *entire paths* into controls. Refinement may change the endpoint. The full Pro score cannot be attributed to fixing an endpoint.
3. **Multiple learned components.** Standard PushT uses a learned path proposal, contact verification and a prior for hidden pusher goals. Single Cube [learns features from RGB](../fiber/neural.py). The [multi-object system](../fiber/multi/bench.py) combines supervised visual estimation, arm inputs, goal coordinates and an explicit move order. Their results answer different questions.

## What the evidence says

| Hypothesis | Strongest relevant comparison | Reading |
| --- | --- | --- |
| Contact-aware initial paths shorten execution. | [Push-T Pro development](../benchmarks/pusht-pro/controls/README.md). Same forecast model and candidate budget. | The full planner saved 2.94 commands on average over smooth random proposals. The paired 95% interval ranges from 2.41 to 3.53. |
| The history-aware inverse is essential for these paths. | [Push-T Pro static gain](../benchmarks/pusht-pro/controls/summary.json). Same geometry, simpler path conversion. | The observed saving was 0.05 commands. The interval includes zero. |
| Constraining the endpoint always helps. | [Standard PushT reserve](../benchmarks/standard/anchor.json). Same model and 16 candidates over two iterations. | Fixed solved 5,821 of 6,000. A calibrated free search solved 5,826. |
| Direct embedding agreement explains the high scores. | [Pro training control](../benchmarks/pusht-pro/controls/README.md) and [independent eight-cube starts](../benchmarks/multi/paired.json). | Both controls matched final success. A simple affine response even used slightly fewer commands on eight cubes. |

What survives transfer depends on sensing. On the [initial 25-command test](../benchmarks/transfer/README.md), Fiber solved just 125 of 4,320 attempts on changed shapes and views. A small raw-image advantage over smooth proposals disappeared in the [replication](../benchmarks/replication/README.md). Correcting the camera from the board edges helped every pair, and aligned contact proposals beat smooth ones.

The [next 60 pairs](../benchmarks/contour/README.md) separated changes in visual measurement, planning, contact prediction and training data. With a shared contact predictor and identical scoring, the curved proposals solved 75.22%, a straightened prefix solved 64.42% and smooth proposals solved 65.13%. Simpler conversion of the same paths reached 75.03%. These results favor the choice of paths. They leave open whether inverting a delayed response improves on a simpler gain. A training control without explicit future embedding agreement reached 75.97%, leaving the benefit of that loss unresolved.
