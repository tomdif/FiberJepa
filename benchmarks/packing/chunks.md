# Eight actions before the next observation

The [earlier comparison](README.md) let the local controller see the state at every step. W0 reports [eight-step action chunks](https://w0-world-model.pages.dev/technical-note.html). Its [public verifier](https://github.com/Skalvv12/w0/blob/bc42ea1298456a30eeb7e9664aea786e4ac87869/verify_remote.py) executes a complete response unless the episode ends. We now remove seven out of eight observations and ask whether a learned prediction is worth using between them.

## Information available

The [planner](../../experiments/packing/chunk.py) gets one state and one requested XYZ table, with no simulator handle or task identifier. It commits to eight five-dimensional actions before any of them is executed. Termination and success are checked after each action. Stop on the first simultaneous hit, even before release. Discard the unused suffix at termination and preserve it in the archive. A phase transition within a burst is allowed. A choice of another object waits for a new observation. If the hand finishes withdrawing early, fill the remaining slots with zero commands. The single-step control has no such wait.

At a boundary, form a local state of the arm and selected object. The learned forecast recursively updates all 24 entries. Only the evolving arm channels enter inner-loop feedback. The chosen cube's predicted state can affect the next forecast. The static forecast integrates the same four-coordinate command gain used to initialize the neural controller, rotates the heading and holds the remaining observations fixed. The inverse correction uses three predictions per command to reduce the difference between requested and predicted local motion. Both choices can be switched independently.

## Controls

| Arm | Action calculation | Forecast until the next observation | Learned coefficients or model parameters |
| --- | --- | --- | ---: |
| Fiber | GripJEPA correction | GripJEPA | 199,032 |
| Inverse | GripJEPA correction | Static gain | 199,032 |
| Forward | Invert static gain | GripJEPA | 199,032 |
| Gain | Invert static gain | Static gain | 16 |
| State | Physical prediction correction | Physical prediction | 199,032 |
| FIR | Invert current response | Four-command finite impulse response | 84 |
| Single | GripJEPA correction | Actual new observation at each step | 199,032 |

All rows use the same [object selection](../../experiments/packing/routes.py), [transport](../../experiments/packing/transport.py), goals and action limits as the original count study. The four gain and GripJEPA combinations use the same frozen file, regardless of which parts are actually used. Its static gain is a fixed buffer. State uses the separate checkpoint trained without direct supervision on the predicted embedding. Architecture size counts model parameters, including branches unused by a given prediction.

The [finite impulse response](../../experiments/packing/impulse.py) is a strong linear control fitted on the same public three-cube play source. Use the current and three previous five-dimensional commands plus an intercept to predict three wrist displacements and yaw change. With past commands known, invert the current four motor coefficients, conditioning on the chosen gripper command. Like Gain, this keeps unpredicted channels fixed for one burst. The fit uses 2,991,000 transitions with valid history. On 299,100 validation transitions the one-step errors average 1.28 mm and 0.00220 radians. [Coefficients](impulse.json)

## Development exposure

On an initial affine experiment, treating accumulated rollout error as instantaneous wrist velocity caused a nonfinite prediction. Replacing it by average measured motion across the last observation interval avoided the divergence but remained a weak control. We fitted FIR as an alternative that never needs to estimate velocity from a predicted pose. The pilot below uses one development start per task at four, eight and sixteen cubes, group 42 and index 4. We also used ten two-cube development resets to exercise replay and reconstruction. No pilot contributes to evaluation.

| Eight-action pilot | Solved out of 15 | Missed grasps detected | Commands | Commands on five 16-cube starts |
| --- | ---: | ---: | ---: | ---: |
| Fiber | 15 | 1 | 11,442 | 7,315 |
| State | 15 | 1 | 11,465 | 7,322 |
| Forward | 15 | 1 | 12,330 | 7,958 |
| Inverse | 15 | 62 | 15,501 | 9,909 |
| Gain | 13 | 97 | 16,261 | 10,131 |
| FIR | 15 | 81 | 15,310 | 9,840 |
| Earlier affine with interval velocity | 3 | 187 | 24,310 | 12,745 |

## Registered comparison

Evaluate the seven controls on all five sizes. Use a fresh reset stream independent of development and the original evaluation, five tasks and 80 starts per task per size. The primary contrast is **commands saved by Fiber against Inverse on the 320 complete sixteen-cube rearrangements**. Both receive the same sparse observations and use the same neural inverse correction. The difference is whether the network also forecasts sensor values within a burst. Count every executed command and charge every timeout the full limit. Use 20,000 paired resamples stratified by task for 95% percentile intervals. Report first-hit rates, half-budget rates, detected misses, commands and observation counts. A detected miss is a trigger in the controller, potentially based on a predicted hand opening. It is not an independent measurement of contact.

Keep all other comparisons secondary, including the embedding-loss control, which can show whether this specific training objective is necessary. Compare the upstream published aggregates descriptively. Matching the length of a burst leaves other differences in planning, training and execution in place. There is no paired W0 experiment.

Save all inputs at query time, complete proposals, predicted wrist traces and all actions. For Single, keep the action history and the first and final observations. Run every action history through the simulator with the policy absent. Check every sparse observation, stop and terminal state. As a separate test, reconstruct complete proposals offline from the sparse observations for the first group, all five tasks, all six chunked arms and every size.

[Lock](chunks.json) · [Runner and reconstruction](../../experiments/packing/chunk_study.py)

## Two cubes

The smallest setting has only two objects but the hand still has to pick them up. The seven controllers issued 441,042 actions across 2,800 trials. Every action stream was replayed. Complete proposals for 300 trials were independently reconstructed without the simulator from just the sparse observations.

| Method | Solved / 400 | By step 250 | Actions | Observations | Detected misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fiber | 400 | 400 | 52,967 | 6,753 | 0 |
| State | 400 | 400 | 53,013 | 6,761 | 0 |
| Forward | 400 | 397 | 55,556 | 7,082 | 0 |
| Inverse | 400 | 336 | 74,070 | 9,448 | 358 |
| Gain | 384 | 292 | 83,268 | 10,574 | 605 |
| FIR | 400 | 341 | 70,716 | 9,006 | 359 |
| Single | 400 | 400 | 51,452 | 51,452 | 0 |

Compared with checking every step, Fiber made 86.88% fewer observation calls at a cost of 3.79 extra commands per start [3.56, 4.01]. At the same eight-step cadence, using learned forecasts instead of the static gain while retaining neural inverse correction saved 52.76 commands [48.57, 57.06]. Adding neural inverse correction while keeping learned forecasts saved 6.47 [5.73, 7.25]. The 0.12-command saving against State [−0.05, 0.29] is inconclusive.

[2,800 episodes](chunks2.csv) · [Estimates](chunks2.json) · [Download data](https://github.com/tomdif/FiberJepa/releases/download/research-v1/packing-chunks-2.zip) · [Audit instructions](../../docs/packing.md#eight-action-bursts)

## Four cubes

The second size uses 400 new starts per control at a limit of 1,000 actions. All 918,268 commands were replayed. The first group's full bursts were also reconstructed from the saved inputs for all six sparse controllers.

| Method | Solved / 400 | By step 500 | Actions | Observations | Detected misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fiber | 400 | 400 | 113,322 | 14,323 | 36 |
| State | 400 | 400 | 112,955 | 14,275 | 36 |
| Forward | 400 | 399 | 124,253 | 15,710 | 37 |
| Inverse | 400 | 346 | 151,040 | 19,034 | 586 |
| Gain | 399 | 309 | 155,089 | 19,542 | 832 |
| FIR | 396 | 318 | 152,880 | 19,272 | 782 |
| Single | 400 | 400 | 108,729 | 108,729 | 35 |

Fiber used 86.83% fewer observations than Single with 11.48 extra actions per start [10.97, 12.02]. It saved 94.30 commands [88.65, 100.03] against Inverse and 27.33 [25.92, 28.78] against Forward. State saved 0.92 commands [0.47, 1.45] compared with Fiber. Both learned responses obtained perfect first-hit scores here. The [common-action forecast check](forecast.md) examines the losses on identical trajectories.

[2,800 episodes](chunks4.csv) · [Estimates](chunks4.json) · [Download data](https://github.com/tomdif/FiberJepa/releases/download/research-v1/packing-chunks-4.zip) · [Audit instructions](../../docs/packing.md#eight-action-bursts)

## Eight cubes

Fiber solved all 400 starts, including 396 by half the official budget. W0 [reports 348 of 400](https://github.com/Skalvv12/w0/tree/bc42ea1298456a30eeb7e9664aea786e4ac87869/results) on this size. Both commit to eight actions at a time. The comparison still includes different reset streams, planning, training and prior knowledge of the task. All seven of our controllers share the same 400 starts. All 1,755,419 actions were replayed.

| Method | Solved / 400 | By step 750 | Actions | Observations | Detected misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fiber | 400 | 396 | 214,504 | 26,979 | 34 |
| State | 400 | 398 | 214,683 | 27,009 | 36 |
| Forward | 400 | 396 | 228,371 | 28,714 | 35 |
| Inverse | 398 | 185 | 297,443 | 37,334 | 1,426 |
| Gain | 386 | 205 | 308,985 | 38,794 | 1,937 |
| FIR | 398 | 235 | 286,532 | 35,987 | 1,556 |
| Single | 400 | 398 | 204,901 | 204,901 | 31 |

The clearest difference appears **early**. Holding inverse correction fixed, the learned forecast helped 211 more starts reach the goal by step 750. Across the full budget it saved 207.35 commands per start [196.64, 218.52]. Holding the forecast fixed and adding neural inverse correction saved 34.67 [32.82, 36.49]. Against FIR the saving was 180.07 [167.13, 193.21]. The 0.45 saved against State [−1.26, 2.15] is inconclusive. Relative to Single, Fiber traded 24.01 additional commands [22.20, 25.79] for 86.83% fewer observations.

[2,800 episodes](chunks8.csv) · [Estimates](chunks8.json) · [Download data](https://github.com/tomdif/FiberJepa/releases/download/research-v1/packing-chunks-8.zip) · [Audit instructions](../../docs/packing.md#eight-action-bursts)

## Twelve cubes

Fiber reached every goal in the [twelve-cube extension](README.md#twelve-cube-results). W0 reports 248/400 with its eight-cube checkpoint on this size. The planning methods and starts differ. We replayed 3,016,936 commands across our seven methods.

| Method | Solved / 400 | By step 1,250 | Actions | Observations | Detected misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fiber | 400 | 398 | 369,622 | 46,421 | 1 |
| State | 400 | 397 | 369,553 | 46,419 | 1 |
| Forward | 400 | 339 | 398,461 | 49,942 | 1 |
| Inverse | 399 | 132 | 492,086 | 61,651 | 1,813 |
| Gain | 386 | 122 | 542,387 | 67,970 | 3,361 |
| FIR | 400 | 149 | 491,821 | 61,659 | 2,401 |
| Single | 400 | 400 | 353,006 | 353,006 | 0 |

**All twelve objects had to move on 320 starts.** Of these, Fiber finished 318 by halfway, Inverse 52 and FIR 69. Replacing the static forecast with a learned one while keeping the neural inverse saved **374.39 commands per start** [354.74, 394.82]. Against FIR the saving was 365.36 [345.20, 385.42]. State used 0.21 fewer commands on average than Fiber, with an interval spanning a tie. Observing every step instead of every eight saved 48.24 commands [45.92, 50.49].

[2,800 episodes](chunks12.csv) · [Estimates](chunks12.json) · [Download data](https://github.com/tomdif/FiberJepa/releases/download/research-v1/packing-chunks-12.zip) · [Audit instructions](../../docs/packing.md#eight-action-bursts)

## Sixteen cubes

Across the five tasks in [W0's largest released cube environment](https://github.com/Skalvv12/w0/blob/bc42ea1298456a30eeb7e9664aea786e4ac87869/envs/cube16_env.py), Fiber solved **400/400**. We replayed all 4,737,457 commands across the seven arms. The corresponding [published W0 result](https://github.com/Skalvv12/w0/blob/bc42ea1298456a30eeb7e9664aea786e4ac87869/results/zeroshot_8c_on_cube_16_custom_8seed.json) is 108/400 using a frozen eight-cube model. Both systems use eight actions per observation and the same time limit. Our system uses an engineered task planner and a three-cube dynamics model. Different starts, task knowledge and training preclude a causal comparison between systems.

| Method | All 400 | Full 320 | By step 1,500 of 400 | Actions | Observations | Detected misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fiber | 400 | 320 | 158 | 576,994 | 72,312 | 2 |
| State | 400 | 320 | 158 | 576,681 | 72,271 | 2 |
| Forward | 400 | 320 | 123 | 641,286 | 80,327 | 2 |
| Inverse | 390 | 310 | 83 | 769,853 | 96,425 | 3,111 |
| Gain | 327 | 247 | 80 | 831,472 | 104,074 | 5,361 |
| FIR | 376 | 296 | 89 | 791,378 | 99,091 | 4,427 |
| Single | 400 | 320 | 238 | 549,793 | 549,793 | 2 |

**Holding neural action correction fixed, a learned forecast saved 581.15 commands [559.57, 603.45] per full rearrangement.** Each of the 320 full scrambles required moving every cube. Fiber used 1,704 commands on average compared with 2,285 for Inverse, counting every timeout. By 1,500 commands, 78 full scrambles had finished under Fiber, three under Inverse.

Averaging over both ways of choosing actions, switching on learned forecasting saved 574.05 [554.52, 593.31] commands. Averaging over both forecasts, switching on neural correction saved 179.68 [161.90, 196.67]. The interaction estimate of 14.20 [−19.67, 49.39] is inconclusive. Against the fitted FIR response, Fiber saved 627.38 [598.92, 656.26]. Against Single, Fiber used 86.83% fewer observations and 82.82 more commands [80.60, 85.34].

The same architecture without the embedding loss used 1.04 fewer commands on average per full scramble [−0.79, 3.04]. The [forecast study on identical commands](forecast.md#results) finds limited, action-dependent differences. The strongest result here is the value of predicting how the hand will move during an observation gap. The evidence for this particular embedding loss is much weaker.

[2,800 episodes](chunks16.csv) · [Estimates](chunks16.json) · [All actions](../artifacts/packing-chunks-16.json) · [Audit instructions](../../docs/packing.md#eight-action-bursts)

## Scope

There were **14,000 episodes**, 2,000 distinct size and start combinations and seven controllers each. Every one of the 10,869,122 actions was replayed. For 1,500 episodes we also rebuilt every proposal using just the recorded sparse inputs and policy. The Fiber and State rows each hit all 2,000 goals across the five sizes. The five tasks per size repeat with randomized initial conditions. There is no evidence of perfect reliability on arbitrary new layouts. In particular, the official episode can end with a cube still in the gripper. [Released and settled objects](precision.md#results) use a different test.
