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

## Forecasts across seven systems

**An ordered motor predictor cut the mean relative error by 31.46%** [29.05%, 34.26%] against the frozen parent. Six sources improved. The corresponding reduction against Numeric was −0.66% [−2.72%, 1.36%] and against Physical it was −2.21% [−3.87%, −0.55%]. The first of those controls asks how much the embeddings add, the second how much training to predict them adds once they are an input. The second loss actually hurt overall accuracy. Each source gets one vote here, however many coordinates or independent recordings it has.

| Eight commands, no image | Parent | Joint | Numeric | Physical | Joint improvement over parent |
| --- | ---: | ---: | ---: | ---: | ---: |
| PushT | 0.0789 | 0.0309 | 0.0272 | 0.0286 | 60.82% |
| TwoRoom | 0.0946 | 0.0577 | 0.0668 | 0.0597 | 39.02% |
| Reacher | 0.0979 | 0.0602 | 0.0607 | 0.0584 | 38.51% |
| Single cube | 0.3017 | 0.2942 | 0.2904 | 0.2900 | 2.49% |
| LIBERO | 0.1232 | 0.0981 | 0.1028 | 0.0981 | 20.38% |
| CRIA | 0.0928 | 0.1050 | 0.1044 | 0.1050 | −13.09% |
| Sliding pad | 0.3686 | 0.1030 | 0.0953 | 0.0967 | 72.05% |

Lower is better for state RMSE. Each row contains 4,096 windows. The three new columns average three training seeds. The parent has one fixed fit. The intervals reflect variation across episodes with the training seeds held fixed. All individual controls and estimates are in the [measurements](scores/motor/measurements.csv) and [paired report](scores/motor/report.json).

It matters what a state contains. Looking just at the first three spatial coordinates, mean Euclidean error on the single-cube wrist fell from **10.25 to 2.44 mm** and on CRIA from **7.12 to 4.48 mm**. The other coordinates more than offset that CRIA improvement. Numeric reached 2.26 and 4.28 mm. These are motion forecasts on recorded actions. They do not score whether the hand can pick up a block.

### Change the sequence, keep the total

Each test has 4,096 pairs of command programs on the [simulated sliding pad](../../experiments/multimodal/shear.py). Paired programs start from the same history, contain the same commands in a different order and end with the same command. Their pad endpoints coincide. Which one pushes the cart farther along the positive axis? A tie in the prediction or reference receives half credit.

| Test | Parent | Joint | Numeric | Physical | Joint over parent, points |
| --- | ---: | ---: | ---: | ---: | ---: |
| Familiar surfaces | 74.87% | 93.65% | 93.04% | 93.56% | +18.78 [17.46, 20.11] |
| Higher friction | 71.40% | 92.12% | 91.48% | 92.06% | +20.72 [19.30, 22.16] |

Joint beat Numeric by 0.61 [0.15, 1.08] and 0.63 [0.15, 1.12] points. The differences against Physical included zero. At seed 0, Mean tied every pair and scored 50%, against 93.20% for Joint. A correct ordering can coexist with the wrong distance. Familiar-surface cart RMSE was 3.13 mm for Joint, 2.82 mm for Numeric and 10.68 mm for the parent. On the new surfaces it was 6.63, 5.63 and 14.83 mm respectively. These secondary comparisons share the same examples and use individual 95% intervals without a multiplicity adjustment.

### When does another sensor help?

| Joint state RMSE | No image | Correct image | Different episode |
| --- | ---: | ---: | ---: |
| PushT | 0.03091 | 0.03168 | 0.03967 |
| TwoRoom | 0.05771 | 0.05929 | 0.15909 |
| Reacher | 0.06018 | 0.05990 | 0.15176 |
| Single cube | 0.29417 | 0.29433 | 0.29793 |
| CRIA | 0.10497 | 0.10462 | 0.10997 |
| CRIA, held-out tasks | 0.11224 | 0.11315 | 0.11399 |
| LIBERO | 0.09806 | 0.09283 | 0.12795 |
| LIBERO, held-out tasks | 0.11694 | 0.12060 | 0.12432 |

The right frame helped on familiar LIBERO and CRIA recordings. On the new tasks for both sources, including the correct frame increased error. A mismatched frame usually hurt more. This is a reason to test **omitting** an input alongside swapping it. The [contact failure and repair](instruments.md#results) illustrate a second problem with this kind of experiment.

### Audit and training

The [model registry](frozen/motor.json) was fixed before evaluation. Download the [predictions](../artifacts/multimodal-motor-predictions.json) to rebuild the summaries. The fitted heads, pilots and traces are in a [separate archive](../artifacts/multimodal-motor-training.json).

```bash
python tools/artifacts.py fetch multimodal-motor-predictions
python -m experiments.multimodal.motor_report
python tools/artifacts.py fetch multimodal-motor-training
python tools/artifacts.py fetch multimodal-thirteen
python tools/artifacts.py fetch multimodal-motor
python -m experiments.multimodal.motor_lock
```

For a new fit use a separate checkout with the released parent, [training inputs](data.md) and [thirteen-source setup](thirteen.md). Run the following in the research environment. The training commands are separate from auditing the original artifacts. The evaluator verifies the frozen model hashes before using any checkpoint.

```bash
python -m experiments.multimodal.motor_data train dev test
python -m experiments.multimodal.motor_balance --seed 0 --modes joint physical teacher numeric mean plain shuffled
for seed in 42 3072
do
    python -m experiments.multimodal.motor_balance --seed "$seed" --modes joint physical numeric
done
```

[Evaluation](../../experiments/multimodal/motor_evaluate.py) · [Analysis](../../experiments/multimodal/motor_report.py) · [Try one pair](trajectory.md) · [Use the forecast for control](../packing/kinetic.md)

## Transfer to sixteen cubes

**Mean wrist error dropped from 18.43 to 5.18 mm** when the shared motor pathway replaced the parent forecast. The parent and the three new variants see the same two previous commands and current arm observation. The predictor is given the eight upcoming actions. It receives no object coordinates, task, goal or choice of cube. In this table the independent FIR controller chose every action. Each of the 320 full rearrangements at each size has equal weight.

| Cubes | Bursts | Parent | Joint | Numeric | Physical | FIR | Specialist | Episode records |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2 | 8,018 | 17.06 | 5.01 | 5.55 | 5.39 | 6.85 | 1.88 | [CSV](scores/motor/transfer2.csv) · [Report](scores/motor/transfer2.json) |
| 4 | 17,569 | 18.86 | 5.25 | 5.61 | 5.59 | 7.47 | 2.00 | [CSV](scores/motor/transfer4.csv) · [Report](scores/motor/transfer4.json) |
| 8 | 32,197 | 16.91 | 4.89 | 5.13 | 5.10 | 6.88 | 1.94 | [CSV](scores/motor/transfer8.csv) · [Report](scores/motor/transfer8.json) |
| 12 | 56,828 | 17.50 | 4.93 | 5.27 | 5.21 | 7.11 | 1.95 | [CSV](scores/motor/transfer12.csv) · [Report](scores/motor/transfer12.json) |
| 16 | 93,141 | 18.43 | 5.18 | 5.54 | 5.47 | 7.65 | 2.01 | [CSV](scores/motor/transfer16.csv) · [Report](scores/motor/transfer16.json) |

The first four columns of forecasts are controlled for inputs. The [specialist](../packing/forecast.md#results) has a selected cube, different arm features, a separate training corpus of three-cube play and a recurrent rollout of one-step predictions. FIR uses three past commands. All entries are errors in mm at the next observation, including all complete bursts from episodes that timed out. The observations are from the [sparse controller study](../packing/chunks.md). This is a fixed-action experiment. The [actual control test](../packing/kinetic.md) asks a different question.

* On the registered sixteen-cube test, Joint improved on the parent by **13.26 mm** [13.20, 13.31]. The three Joint fits scored 4.890, 5.275 and 5.359 mm. The fit packaged in the public download is the first one.
* Against Numeric, Joint improved by 0.360 mm [0.344, 0.376]. Against Physical the saving was 0.295 mm [0.282, 0.308]. The specialist was still 3.166 mm closer [3.146, 3.187]. On the gripper channel, Numeric was more accurate than Joint, 0.364 vs 0.423 in observation units.
* On commands issued by the specialist itself, Joint improved on its parent by 12.398 mm [12.351, 12.445]. Its comparison with Physical **reversed**, with 0.067 mm more error [0.057, 0.077]. The size and even direction of the embedding effect therefore depend on which states and plans are tested.

For replication, first follow the [forecast instructions](../packing/forecast.md#recompute). The example below uses all five sizes. It checks the identity and length of every matched start.

```bash
python tools/artifacts.py fetch multimodal-thirteen multimodal-motor-training
python -m experiments.packing.motor_transfer 2 4 8 12 16
```

[Computation](../../experiments/packing/motor_transfer.py) · [Past action and boundary tests](../../tests/test_motor_transfer.py)
