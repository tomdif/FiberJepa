# Does a local controller scale from three cubes to sixteen?

[W0](https://w0-world-model.pages.dev/) reports 87% on eight cubes and 27% when the same weights control sixteen. The [public evaluations](https://github.com/Skalvv12/w0/tree/bc42ea1298456a30eeb7e9664aea786e4ac87869/results) show a particularly hard case. W0 solved 35 of 320 full sixteen-cube scrambles, including zero of 80 tightly packed permutations. Its author released the two [larger environments](https://github.com/Skalvv12/w0/tree/bc42ea1298456a30eeb7e9664aea786e4ac87869/envs) and aggregated evaluation logs. The training code, weights and rollout-level reset stream were unavailable when we designed this experiment.

## What is learned?

Reuse the existing [199,032-parameter motion predictor](../../fiber/multi/grip.py) from three-cube offline state trajectories, training seed 0. It predicts the effect of motor commands in a local frame. Iterate the correction three times before sending each command. The neural network receives one selected object and the arm, regardless of how many other objects are present. This specialist is separate from the [multimodal predictor](../multimodal/integration.md).

The new part is an **engineered planner**. [Routing](../../experiments/packing/routes.py) prioritizes moves that clear other goals, directs temporary placements at blockages and chooses approaches and exits independently. [Transport](../../experiments/packing/transport.py) adjusts the jaw opening during descent and withdrawal so the fingers can pass between neighbors. It checks the observed scene after placing each object. No fitted parameter, policy rule or horizon-dependent behavior changes with cube count. We developed these rules with knowledge of the larger environments and a few pilot resets. The weights transfer without training on twelve or sixteen cubes. The layouts were seen during planner development.

## Commitments before the evaluation

The [lock](protocol.json) binds the code, model manifest, environment source revision and reset schedule. The primary comparison is simultaneous success on the **320 full sixteen-cube scrambles** with the new planner versus the earlier basic state-adapted planner. The main check on neural control is the same planner with affine feedback. Report both differences with task-stratified paired 95% bootstrap intervals, all tasks, the number of missed grasps and mean commands charging timeouts in full. Keep zeros and ties. Include a binomial bound at the ceiling. These intervals describe reset variation for fixed layouts and weights. They cannot estimate transfer to new layouts or training runs.

| Run | Planner | Response |
| --- | --- | --- |
| `fiber` | New | Frozen GripJEPA with the embedding loss |
| `legacy` | [Original basic rule](../../fiber/multi/policy.py) with a state reader | Same GripJEPA |
| `affine` | New | Existing 100-coefficient fit with velocity and previous actions |
| `state` | New | Predict physical change without the direct embedding loss |
| `linear` | New | Static command gain from the motion model |

The legacy comparison changes several planning and execution choices together. It does not isolate any single rule. It also differs from the [earlier eight-cube image system](../multi/README.md), which used visual memory and alternative pose estimates.

## Protocol

* Use OGBench 1.2.2 for two, four and eight objects. Use the exact W0 environment files for twelve and sixteen. Caps are 500, 1,000, 1,500, 2,500 and 3,000 actions. No object search or lookahead in the simulator.
* Inputs are the current official state, including block poses, and the official XYZ-only goal vector. The controller gets no task or seed, reward, simulator handles or private physics. Stop at the first `info["success"] > 0.5` or the time limit. A hit can occur before withdrawal. There is no settling requirement.
* For each size, use five tasks with ten resets per task and eight seed groups, 400 starts. Each method sees the same 400 starts. The groups use W0's published seed labels. The [per-episode streams](../../experiments/packing/protocol.py) are ours. The environments sample two additional actions while settling a goal. Supply seeds for the two fresh Gymnasium random generators, retaining their ordinary sampling distributions and unmodified physics. Check exact state and goal hashes across methods.
* Keep all actions. Independently replay them through the simulator with the controller absent. Require identical starting and final observations, targets, first success and elapsed actions. Preserve complete timeouts.
* W0 reports a learned offline world model and value model, around 20 million parameters and 5 million training transitions per benchmark. It acts in chunks. Our controller uses an explicit rearrangement algorithm and receives feedback every step. W0 numbers are descriptive references. There is no paired test against it, controlled budget comparison or claim that the JEPA objective outperforms W0.

## Development observations

An initial state-adapted rule repeatedly grasped the same block and sometimes moved it between two buffers. In a small development check after revising the planner, both neural and affine feedback solved all 15 twelve-cube and 15 sixteen-cube episodes (three resets for each task). The pilot inspired this evaluation and is excluded from all evaluation totals.
