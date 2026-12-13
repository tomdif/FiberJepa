# Learning how a command moves the robot

When the same maze changed the robot's dynamics, Fiber Transport solved **246 of 300** trials. With the action correction disabled it solved **232 of 300**. The registered difference was **+4.67 percentage points** with a paired 95% interval of **+0.67 to +9.00**. This result concerns two changes of dynamics in one maze. The advantage did not carry over to unfamiliar layouts against AdaJEPA v2.

[Registered study](protocol.md) · [Method](../../../experiments/paarbench/fiber_transport/README.md) · [First hits](first.csv) · [Reference hits](reference.csv) · [Results](results.json) · [Paired effects](paired.json) · [22,000 replan records](https://github.com/tomdif/FiberJepa/releases/download/research-v1/paar-maze.zip)

## The controlled comparison

Imagine that a joystick starts moving the robot farther than before. The planner should be able to predict that consequence before the next movement. Transport estimates how a short sequence of commands changes position and exit velocity. It translates the commands seen by the world model into inputs that should have the same effect under its original dynamics. The planner still sends its chosen actions to the simulator unchanged.

For a given start and goal the two runs use the same pretrained JEPA, online predictor updates, optimizer, objective, random seeds and command budget. The control disables only the input correction and keeps the selected learning rate. For both, a hit requires a positional error **below 0.5** at one of 20 checkpoints, every fifth command up to 100. The method receives neither the true dynamics nor an outcome signal.

| Environment change | Transport | Correction off | Won / lost | Difference (points) | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Lower density | 123 / 150 | 115 / 150 | 17 / 9 | +5.33 | −1.33 to +12.00 |
| Higher damping | 123 / 150 | 117 / 150 | 12 / 6 | +4.00 | −1.33 to +9.33 |
| **Both, paired by puzzle** | **246 / 300** | **232 / 300** | **29 / 15** | **+4.67** | **+0.67 to +9.00** |

There are 150 distinct matched starts, each tested under both changes. The ordinary medium maze uses the same starts too. We averaged the two differences per puzzle before taking 20,000 paired bootstrap samples. One puzzle improved on both dynamics settings, 25 had one net gain, 111 had no net change and 13 had one net loss. No puzzle had two net losses. The pooled effect was the single primary comparison. Each separate interval includes zero.

## How did it compare with the published methods?

The [pinned PAARBench tree](https://github.com/ThomasWalker1/PAARBench/tree/0695d8e0649575ecc025a802a4ba0c9de0da4824) supplies the Frozen and AdaJEPA v2 records. All methods use the same setting-specific planner. Frozen and Transport used batched evaluation. AdaJEPA v2 used isolation. Each cell below contains 150 trials. The last two columns compare Transport with AdaJEPA v2.

| Setting | Frozen | AdaJEPA v2 | Transport | Won / lost | Difference in points (95% interval) |
|---|---:|---:|---:|---:|---:|
| Medium | 116 | **127** | 122 | 4 / 9 | −3.33 (−8.00 to +1.33) |
| Lower density | 112 | 116 | **123** | 19 / 12 | +4.67 (−2.67 to +12.00) |
| Higher damping | 85 | 111 | **123** | 21 / 9 | +8.00 (+1.33 to +15.33) |
| Diverse layouts | 89 | **109** | 92 | 12 / 29 | −11.33 (−19.33 to −3.33) |

Across both dynamics shifts, Transport had 40 wins and 21 losses against AdaJEPA v2, a gain of 6.33 points (95% interval +1.33 to +11.33). Against Frozen, it gained 16.33 points (+10.67 to +22.00). These [additional intervals](../../../experiments/paarbench/maze_effects.py) are exploratory, unadjusted and conditional on the observed settings. The diverse-layout interval resamples puzzles. Repeated layouts limit what it can say about new maze designs.

## What happened in failures?

The benchmark also measures final distance over the larger state among trials missed by both a method and Frozen. Lower is better. Positive differences mean Transport finished farther from the goal than Frozen. This is a changing subset of trials. Comparing conditional distances alone could favor a method that fails easier cases.

| Setting | Both missed | Median paired change in final distance | Distance more than doubled |
|---|---:|---:|---:|
| Medium | 18 | +0.43 | 0 |
| Lower density | 18 | +1.35 | 3 |
| Higher damping | 21 | +0.08 | 0 |
| Diverse layouts | 38 | −0.65 | 4 |

See the [full upstream metrics](../frontier/transport.json) and [control metrics](../frontier/off.json) for the underlying numbers. Success can rise while some individual failures get worse.

## Selection and cost

The official medium selection cohort had 50 episodes. Learning rates 0.0005, 0.002, **0.008** and 0.032 produced 38, 36, **42** and 38 hits. The interior winner was fixed for all four settings and the control. Selection used 1,525.4 seconds across four columns. The 12 Transport test columns took 4,703.5 seconds and six control columns took 2,579.1 seconds on a shared A100. Peak recorded adapter memory was 580.46 MB. These are local wall times under concurrent load. They cannot establish an inference latency advantage against an isolated implementation.

The [receipts](panels.json) cover all 22 columns, including selection. All finished and no incomplete cells were dropped. The [reference manifest](reference.json) identifies 1,200 upstream outcomes on the same cohorts.

## Reproduce

The first three commands use compact files only. The final command recomputes first hits from the downloaded replan logs.

```bash
python -m experiments.paarbench.maze_audit
python -m experiments.paarbench.maze_effects
python -m experiments.paarbench.frontier transport off
python tools/artifacts.py fetch paar-maze
python -m experiments.paarbench.maze_audit --traces results/paarbench
```

For the simulator and the upstream references, follow the [setup and evaluation procedure](protocol.md#setup). The [archive manifest](../../artifacts/paar-maze.json) binds each JSONL file to the published analysis. This is an independent evaluation. No submission was made to the upstream benchmark.
