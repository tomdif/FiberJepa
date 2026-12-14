# From two cubes to sixteen with one local controller

**The full system solved 1,999 of 2,000 simulator starts.** The same learned motion model with the earlier basic planner solved 1,850. A fitted affine model and a static gain each tied 1,999 with the new planner. These results support changes to planning and execution. They do not establish that a JEPA is necessary for success.

[Sixteen cubes](#sixteen-cube-results) · [Twelve cubes](#twelve-cube-results) · [The timeout](supports.md) · [Eight actions per observation](chunks.md) · [Independent replay](../../docs/packing.md) · [Beyond first placement](dense.md) · [One-centimetre placement](precision.md#results) · [Lights Out](lights.md#results) · [Plans across camera rigs](sensors.md#results) · [Executing presses](press.md#results)

**[Eight commands between observations](chunks.md#sixteen-cubes)** · On a separate reset stream the specialist and its direct state control each reached 2,000 of 2,000 goals. Forecasting motion between measurements saved 581 commands per full sixteen-cube rearrangement. The [embedding loss had mixed effects](forecast.md#results). The [shared multimodal model](kinetic.md) uses the same planner with a different learned response.

**[Sixteen cubes from four cameras](cameras.md#sixteen-cubes)** · With arm measurements and RGB goals the shared motor model, detector and planner solved all 320 full scrambles. Using only two cameras missed one. [An optical repair on eight cubes](seams.md#fresh-results) also helped on that start when tried after scoring.

[Fresh starts with twelve and sixteen cubes](seam_counts.md#twelve-cubes) · [What to remember when an image goes missing](memory.md#sixteen-cubes) · [Precision at contact](contact_switch.md#results)

## All five sizes

The cells count successes in **400 starts per column and controller**. Each row uses one motion model at every size. The test stops on the first simultaneous placement, which can precede release. The four new-planner controllers used the same decision logic.

| System | 2 | 4 | 8 | 12 | 16 | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GripJEPA with new planner | 400 | 399 | 400 | 400 | 400 | **1,999** |
| Affine with new planner | 400 | 399 | 400 | 400 | 400 | 1,999 |
| Physical prediction with new planner | 400 | 399 | 399 | 400 | 400 | 1,998 |
| Static gain with new planner | 400 | 399 | 400 | 400 | 400 | 1,999 |
| GripJEPA with basic planner | 400 | 398 | 398 | 389 | 265 | 1,850 |
| [W0 eight-cube checkpoint](reference.json), reported | 382 | 375 | 348 | 248 | 108 | — |

The last row uses the author's [published logs](https://github.com/Skalvv12/w0/tree/bc42ea1298456a30eeb7e9664aea786e4ac87869/results). Four cubes here uses the eight-cube checkpoint transferred to four (93.75%). W0 also reports a distinct [dedicated four-cube model](https://github.com/Skalvv12/w0/blob/bc42ea1298456a30eeb7e9664aea786e4ac87869/README.md) at 92.25%. There is no shared per-episode stream with W0. The systems differ in training data, feedback frequency and task-specific engineering. The table does not isolate the quality of the two world models.

### Actions and complete records

All **7,252,889 commands** across all 10,000 episodes were replayed in the simulator without the policies. For the new planner, GripJEPA used 1,270,005 commands versus 1,273,767 for affine feedback across the five sizes. The saving was 0.30%. With the basic planner GripJEPA used 2,006,905.

| Cubes | Limit | GripJEPA mean | Basic planner mean | Episodes | Breakdown | Download actions |
| ---: | ---: | ---: | ---: | --- | --- | --- |
| 2 | 500 | 128.66 | 195.18 | [CSV](cube2.csv) | [JSON](cube2.json) | [ZIP](https://github.com/tomdif/FiberJepa/releases/download/research-v1/packing-2.zip) |
| 4 | 1,000 | 273.41 | 400.80 | [CSV](cube4.csv) | [JSON](cube4.json) | [ZIP](https://github.com/tomdif/FiberJepa/releases/download/research-v1/packing-4.zip) |
| 8 | 1,500 | 512.31 | 792.16 | [CSV](cube8.csv) | [JSON](cube8.json) | [ZIP](https://github.com/tomdif/FiberJepa/releases/download/research-v1/packing-8.zip) |
| 12 | 2,500 | 884.39 | 1,430.59 | [CSV](cube12.csv) | [JSON](cube12.json) | [ZIP](https://github.com/tomdif/FiberJepa/releases/download/research-v1/packing-12.zip) |
| 16 | 3,000 | 1,376.24 | 2,198.54 | [CSV](cube16.csv) | [JSON](cube16.json) | [ZIP](https://github.com/tomdif/FiberJepa/releases/download/research-v1/packing-16.zip) |

All 400 eight-cube starts with the new GripJEPA planner finished by action 750. The full logs preserve timeouts at the official cap. The [four-cube miss](supports.md) remains in the table after diagnosis. There was only one unsupported top block in the supplied goals under the original geometry check and it occurred on this start.

## Watch one matched episode

[![The revised planner has reached all sixteen targets. The earlier planner detects its first empty grasp at command 1,472 with ten cubes placed.](../../docs/assets/packing.jpg)](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-cubes.html)

[Download the interactive replay](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-cubes.html) · [How to rebuild it](../../docs/packing.md#render-one-matched-episode)

Open the downloaded HTML in a browser. Pause, advance one action, or jump directly to a transfer. The solid circle marks the selected cube. The dashed circle marks the planned destination, which may be a temporary clearing.

This is the first tight permutation, task 3, group 42, reset 0. The revised planner had placed four cubes by command 375, when the earlier one had placed two. It finished at 1,465. The earlier controller detected its **first** missed grasp at 1,472 and finished with 12 cubes placed at the 3,000-command deadline. The early speed difference preceded every detected miss. Both trajectories use the same neural response model. Neither is a video of W0. The [full results](#sixteen-cube-results) cover all 80 starts on this task.

## Why use these environments?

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

## Sixteen-cube results

The new controller placed all sixteen cubes simultaneously on **400 of 400 starts**, including the 320 full scrambles. So did all three alternatives using the new planner. The same motion network with the earlier basic planner solved **265 of 400**. This is an improvement in how the system rearranges objects. The data do not identify an advantage in success for the learned motion model.

| Planner and response | All 400 | Full 320 | Mean commands | Missed grasps |
| --- | ---: | ---: | ---: | ---: |
| New, GripJEPA | 400 | 320 | 1,376.24 | 4 |
| New, affine | 400 | 320 | 1,378.85 | 2 |
| New, physical prediction only | 400 | 320 | 1,377.05 | 2 |
| New, static gain | 400 | 320 | 1,581.23 | 5 |
| Original basic rule, GripJEPA | 265 | 186 | 2,198.54 | 1,348 |

The full-scramble gain over the basic rule was **41.88 points** (95% paired interval +37.50 to +46.56). The new planner saved 980.27 commands on average on these same scrambles. Among all 400 starts it used 2.60 fewer commands than affine feedback (+1.40 to +3.77 saved). That is about 0.19%. The 0.81-command difference from the physical prediction control was inconclusive (−0.28 to +1.87 saved).

At 320 successes in 320 full scrambles, the one-sided 95% binomial lower bound is 99.07% under independent draws of this type. Zero failures in this sample do not imply universal reliability. The standard task evaluates first simultaneous placement. A shorter deadline matters. Only **232 of 400** GripJEPA trials had succeeded by step 1,500.

### Which arrangements changed?

| W0 custom task | GripJEPA, new planner | GripJEPA, basic planner | W0, reported |
| --- | ---: | ---: | ---: |
| Four displaced | 80 / 80 | 79 / 80 | 73 / 80 |
| Flat scramble | 80 / 80 | 77 / 80 | 28 / 80 |
| Tight permutation | 80 / 80 | 41 / 80 | 0 / 80 |
| Rearrange towers | 80 / 80 | 49 / 80 | 1 / 80 |
| Build eight towers | 80 / 80 | 19 / 80 | 6 / 80 |

W0's column is computed from the author's [public log](https://github.com/Skalvv12/w0/blob/bc42ea1298456a30eeb7e9664aea786e4ac87869/results/zeroshot_8c_on_cube_16_custom_8seed.json). The state interface, task definitions and 3,000-step limit are comparable. The per-episode seeds, action frequency, planner development and training recipes differ. W0's neural system transfers its eight-cube weights. We tuned a task-specific rearrangement procedure on development cases and kept a three-cube local network fixed. A direct ranking of learned world models would require more controls.

All **3,164,765 commands** in these 2,000 runs were independently replayed without the controller. Every initial observation, goal, terminal observation, first hit and episode length matched. The [next study](dense.md) uses fresh layouts and checks the hand and the blocks after release.

[Episode data](cube16.csv) · [Per-task and per-seed results](cube16.json) · [Upstream counts](reference.json) · [Download all actions](https://github.com/tomdif/FiberJepa/releases/download/research-v1/packing-16.zip) · [Checksums](../artifacts/packing-16.json) · [Reproduce](../../docs/packing.md)

## Twelve-cube results

The same controller reached simultaneous placement on **400 of 400** starts. Its earlier basic version solved 389. The difference is +2.75 points (paired interval +1.25 to +4.50). All three other responses with the new planner also reached 400. Over these 400 starts, GripJEPA used fewer commands than its basic version every time. The mean saving was 546.19 commands (+522.93 to +571.88). The difference from affine feedback was much smaller at 3.73 commands (+1.93 to +5.94).

| Response with new planner | Success | Mean commands | Missed grasps |
| --- | ---: | ---: | ---: |
| GripJEPA | 400 / 400 | 884.39 | 0 |
| Affine | 400 / 400 | 888.12 | 3 |
| Physical prediction | 400 / 400 | 886.10 | 0 |
| Static gain | 400 / 400 | 979.87 | 0 |

The [upstream twelve-cube evaluation](https://github.com/Skalvv12/w0/blob/bc42ea1298456a30eeb7e9664aea786e4ac87869/results/zeroshot_8c_on_cube_12_custom_8seed.json) reports 248 of 400 overall and 172 of 320 on full scrambles. The comparison limits above apply. We independently replayed all 2,027,629 actions from our five controllers.

[Episode data](cube12.csv) · [Per-task and per-seed results](cube12.json) · [Action archive](https://github.com/tomdif/FiberJepa/releases/download/research-v1/packing-12.zip) · [Checksums](../artifacts/packing-12.json)
