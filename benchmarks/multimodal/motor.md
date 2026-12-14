# Can the same model learn the response of seven different systems?

[Run two matched interventions](trajectory.md) · [Download the complete 5.24M-parameter system](../artifacts/multimodal-motor.json) · [Single-cube to many-cube control](../packing/kinetic.md)

A command does two things. It causes a relatively predictable immediate motion and changes how the next command will act. For example, the same hand motion can mean something very different after contact. We want both effects back in our [thirteen-source predictor](integration.md) when it has to run for eight commands between measurements.

## Design

Keep the [released parent](../artifacts/multimodal-thirteen.json) fixed. A shared extension adds **245,536 parameters** to its 4,998,714. One set of sixteen matrices maps commands to immediate changes. A small network mixes these matrices based on which input and actuator channels are present. Initialize a recurrent state from the current measured values, their masks, two previous actions and the parent embedding of the observation. Predict a correction at each step and sum the changes so far. The next plan command may change later predictions only. Train on all eight displacements and on the parent embedding of the final state.

Each update draws 96 rows from each of seven sources in a single batch, with replacement, for 24,576 steps. The sources are PushT, TwoRoom, Reacher, single-cube play, LIBERO, CRIA and the sliding pad experiment. Use the existing training files. There is **no three-cube play, packing demonstration or score feedback** in this fit. A source identifies files and physical scaling. Channel masks can reveal which system is present. No task ID, learned per-task adaptation or expert selection enters the network. The auxiliary embedding is computed from the true final state at training time only.

## Development exposure

The parent with a single recent observation gave 16.74 mm wrist error on ten already collected eight-cube FIR runs (group 42, task 3). This prompted the study. We tried two small pilots at seed 117 on the original development sets. With one source per update for 4,200 steps, wrist error fell from 10.48 to 5.93 mm but several other scores fell too. Mixing all seven in each of 4,096 steps gave 3.59 mm. A numeric control gave 3.54 mm. We chose the mixed design, longer training and the full joint version as the main method before running the full fits. The held-out sources have been used for other experiments. These are new comparisons on existing data.

## Fixed comparisons

Use the same draws, initialization and step budgets within each seed. Keep every fit.

| Variant | Current embedding | Embedding loss | Command path |
| --- | --- | --- | --- |
| Joint | yes | aligned | ordered |
| Physical | yes | none | ordered |
| Numeric | no | none | ordered |
| Teacher | no | aligned | ordered |
| Shuffled | yes | permuted within each source | ordered |
| Mean | yes | aligned | repeat the mean of each requested prefix |
| Plain | yes | aligned | ordered, remove immediate gain |

Use seeds 0, 42 and 3072 for Joint, Physical and Numeric. Run the other four diagnostic controls at seed 0. The same parent serves all runs. These are variations of the new training stage only.

1. **Transfer of motion.** Use all 320 complete rearrangement starts, tasks 2–5 at sixteen cubes from the [eight-action experiment](../packing/chunks.md), including failures. Score on actions issued by the independent linear FIR policy. Give all methods the same measured hand state, contact and two prior commands, zero-padded at reset. Mask the unobserved gripper rate. Supply no image or object poses. Calculate mean Euclidean wrist error in mm after each fully executed burst, average within episode and across seeds, then across starts. The primary difference is parent error minus Joint. Include Numeric and Physical and compare separately with the [specialist](../packing/forecast.md), which has different training and input features. Use 20,000 paired resamples of episodes stratified by task for the 95% percentile interval.
2. **Transfer across systems.** Use up to 4,096 registered test windows per source from the fixed sampling seed 785143, without a camera. At step eight compute root mean squared state error over all visible coordinates and windows in training standard deviations. Compare Joint with Numeric and with the parent. Average errors across training seeds before comparing. Report each source, and the unweighted mean of the seven relative reductions with respect to each reference. For uncertainty resample whole episodes within source, keeping both members of any sliding pair together. Keep seeds fixed. A gain over Numeric tests the combined embedding input and objective. Physical isolates the objective with the input fixed.
3. Secondary diagnostics include the contributions of command order, the instantaneous map, contact, the camera and the embedding loss. Test the complete matched sliding pairs separately on familiar and new surfaces. Any controller trials are a separate test. Accurate wrist motion alone does not establish that the model knows when, which or how to move objects.

[Model](../../fiberjepa/motor.py) · [Input construction](../../experiments/multimodal/motor_data.py) · [Balanced trainer](../../experiments/multimodal/motor_balance.py) · [Causality checks](../../tests/test_motor.py)
