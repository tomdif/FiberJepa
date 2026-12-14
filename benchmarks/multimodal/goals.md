# Can the multimodal checkpoint close the control loop?

**It solved 167 of 256 development starts with one decision rule.** The model had a hard time pushing the T. On Cube an even simpler rule did slightly better. These runs use [the same multimodal weights](model-card.md) as the speech, force and wearable tests. They do not use the earlier visual controllers.

[All goals, first hits and intervals](goals/dev.json) · [Every issued command and replay receipt](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-goals-dev.zip) · [File digests](../artifacts/multimodal-goals-dev.json) · [Policy](../../experiments/multimodal/goal_plans.py) · [Evaluator](../../experiments/multimodal/goal_run.py)

## Setup

Choose one start in each of the 64 development episodes per simulator used for [prediction](data.md). Show the current image and a goal image from the same episode, 25 commands later. The controller knows the number of actuator axes. It sees no task identifier, proprioception, hidden state, recorded actions, reward or goal coordinates. It resizes each view to 112 then 64 pixels just as in training. After the first archived frame all subsequent views come from the live simulator.

Replan every four commands. Stop at the first native success or after 50 commands. Replay each complete command prefix from a fresh simulator reset and require the identical first success time. This is an internal development panel. The starts, budgets and preprocessing differ from other benchmark runs. A near-stationary goal can be easy. On 30 starts simply issuing zeros meets the environment's success criterion.

## How to read the comparison

The same decoder can answer two different questions. Given an image goal, what commands might lead there? Given a program, what future image embedding does it predict? For the first question the model predicts the means of the first one, four and eight commands. Use the differences of the corresponding totals to get three constant segments. Clip each component to the actuator range. The second question can score alternative paths around this estimate.

| Decision rule | PushT | TwoRoom | Reacher | Cube | By 25 / 256 | By 50 / 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zeros | 2 | 7 | 0 | 21 | 30 | 30 |
| Repeat the inverse plan's mean | 22 | 54 | 35 | 50 | 151 | 161 |
| Direct inverse | 19 | 54 | 39 | 48 | 147 | 160 |
| Predicted image, fixed mean | 8 | 55 | 28 | 39 | 115 | 130 |
| Predicted image, variable mean | 6 | 57 | 27 | 43 | 128 | 133 |
| Image, action embedding and prior | **23** | **55** | **41** | **48** | **157** | **167** |

Each task column is out of 64 at command 50. The last three rules all use 64 candidates and an eight-command horizon. Low-frequency variations sum to zero within each axis and shrink to respect limits. The fixed-mean rule keeps the average of the inverse plan. The other two allow the mean to change on part of the candidate set.

The final rule, `cycle`, adds three scores after standardizing each across candidates. They measure predicted visual similarity to the goal, similarity of the encoded actions to the inverse query's action embedding, and negative mean squared distance from the direct inverse. It uses the same possible commands as the preceding rule for the same observation. Once two methods act differently, later observations and proposals may differ. The inverse baselines require much less work.

## What is still weak?

The combined rule gained **13.28 percentage points** over the variable-mean image scorer, with a paired 95% interval from +7.42 to +19.14. Over direct inverse it gained 2.73 points, with an interval from −1.17 to +6.64. It won 16 starts and lost nine relative to that baseline. Compared with repeating the plan mean it gained 2.34 points, with an interval from −1.95 to +6.64. Resample 64 episodes per simulator, paired across methods, 20,000 times. These intervals are descriptive. The study involves multiple alternatives on development data.

The inverse model trained with short horizons. A visually plausible goal 25 commands away may require a very different first move. The visual forecast can reward resemblance while failing to move the object. The results give little support to preserving an inaccurate initial estimate of mean motion. They motivate studying more varied goal distances and better action ranking under the same training and evaluation conditions across tasks.

## Verify

The counter totals and every command digest can be rebuilt without a simulator.

```bash
python tools/artifacts.py fetch multimodal-goals-dev
python -m experiments.multimodal.goal_report
```

For an independent action replay install the [simulation dependencies](../../requirements/evaluation.txt) and prepare the four full LeWM archives in `data`. Use the same environment versions, the original [evaluation setup](../../scripts/env.sh) and the [multimodal weights](README.md#run-the-released-checkpoint). To compute fresh trajectories instead, pass `--out scratch/goal-reproduction` in place of `--verify`.

```bash
python -m experiments.multimodal.goal_run models/multimodal/unified_s0.pt --verify
```
