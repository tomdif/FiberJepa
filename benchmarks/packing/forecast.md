# Do the embedding targets improve a forecast on the same actions?

The [eight-action experiment](chunks.md) tests a controller. Each controller changes its own future inputs. If it moves more slowly, it can appear more accurate because the forecast has become easier. Here we hold the complete observed prefix and upcoming eight commands fixed. We also test all three archived training seeds, including the versions trained without the direct embedding objective.

## Planned analysis

This is a follow-up on already collected trajectories. Early controller results were visible when we chose it. No weights or policies will change. The primary evaluation uses **only actions chosen by FIR**, an 84-coefficient linear controller trained on three-cube play which uses neither of the neural networks being tested. Use tasks 2 through 5 at 16 cubes. Include timeouts.

* Start from every real observation that precedes eight executed commands. If an episode ends at exactly eight, use the measured terminal state. Never use an unused suffix. Include zero actions after a move ends. The block of interest is the one selected at the start of that burst.
* Give the six neural models the same local observation of the hand and one block and the same recorded commands. Apply eight consecutive model steps without measuring anything between. Use the pre-existing static gain, FIR and persistence controls. FIR gets the last three executed commands before the burst, with zero padding only at reset.
* Compare predicted to measured wrist XYZ at the next boundary in Euclidean millimetres. Average errors within an episode, then across the three training seeds. The **primary change** is error without the direct embedding loss minus error with it, averaged over the 320 complete rearrangements. A positive number favors the embedding objective. Use 20,000 paired episode resamples within task and a two-sided 95% percentile interval. Training seeds remain fixed. Show each seed separately.
* Secondary measures are absolute wrapped yaw error in degrees, absolute error on observation 17 (gripper channel, native units) and Euclidean XYZ error of the selected cube in millimetres. For unmodeled channels linear controls predict persistence. Use the same evaluation on 2, 4, 8 and 12 cubes, and on actions chosen by the static gain, GripJEPA and state-prediction controllers. These comparisons diagnose shifts in the distribution of actions. They are exploratory.
* Publish the scores per episode, controls and intervals. Source observations and commands are included with the [controller ledgers](chunks.md). No follow-up fit or per-size calibration is allowed.

The state model still has an internal learned representation and predicts physical changes. This comparison asks about the particular embedding loss used to train GripJEPA. Even a clear result would say little about other JEPA objectives or about learning from raw video.
