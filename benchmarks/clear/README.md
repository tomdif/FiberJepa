# CLEAR-LeWM, episode-restricted evaluation

[Per-task counts](summary.json) · [2,400 manifest rows](trials.csv) · [Split, model and result checks](provenance.json) · [Evaluation code](../../scripts/clear_eval.py) · [Independent audit](../../experiments/clear/analyze.py) · [Reference release](https://github.com/DavidSunok/CLEAR-LeWM/tree/18275b66b26899ea451ecdfacf4710a7c3062e5c/results/v1.0.0)

CLEAR tests task completion in familiar environments. In Strict PushT the block must stay within 10 units and 10° of the goal for three steps. Fiber solved all 300 listed pairs with all three fits. **The hardest row here was Strict Cube**, which requires both 3 cm position accuracy and 15° orientation accuracy under cube symmetries for three steps. It had 111 failures, including mistakes repeated across fits.

This evaluation permits up to **50 commands**. The [transfer study](../contour/protocol.md) changes the physical objects and cameras, gives 25 commands and requires ten consecutive in-range poses. The scores answer different questions.

The [PushT reset audit](../shared/families.md) found that all Strict and Moderate draws share an episode beginning with the longer training pool. The training and evaluation episodes themselves are disjoint.

## Results

The first two numeric columns count successful Fiber attempts out of 900. All other columns are percentages. Each row consists of three fixed 100-pair manifests. One evaluation seed can reuse episodes or start–goal pairs from another. TwoRoom has 287 distinct Strict pairs and 286 Moderate pairs. All other rows have 300 distinct pairs per row.

| Task | Within 25 | Within 50 | Fiber | LeWM CEM | Single-task SADL+INTACT Direct | Single-task Guarded A |
|---|---:|---:|---:|---:|---:|---:|
| Strict PushT | 746 | 900 | 100.00 | 70.33 | 76.00 | 77.44 |
| Strict Cube | 521 | 789 | 87.67 | 22.00 | 86.44 | 85.33 |
| Strict Reacher | 818 | 900 | 100.00 | 87.00 | 98.44 | 96.56 |
| Strict TwoRoom | 891 | 894 | 99.33 | 51.33 | 95.22 | 98.33 |
| Moderate PushT | 897 | 897 | 99.67 | 87.00 | 86.44 | 90.44 |
| Moderate Cube | 900 | 900 | 100.00 | 50.33 | 100.00 | 99.44 |
| Moderate Reacher | 854 | 900 | 100.00 | 79.67 | 97.33 | 94.00 |
| Moderate TwoRoom | 900 | 900 | 100.00 | 83.00 | 99.11 | 99.67 |

Reference figures are recomputed from the authors' [published runs](https://github.com/DavidSunok/CLEAR-LeWM/blob/18275b66b26899ea451ecdfacf4710a7c3062e5c/results/v1.0.0/README.md) and checked against their summary. LeWM uses one checkpoint and no action history. SADL+INTACT uses training seeds 3072, 3073 and 3074 and five history slots. Fiber uses seeds 0, 42 and 3072 and the same history allowance. The rows match tasks, manifests and criteria. They differ in training, compute, architectures and inputs. Rates are descriptive. We make no inference from the small Strict Cube difference.

The Moderate and Strict samples differ. Moderate PushT checks the pusher as well as the block. Strict checks only the block with tighter tolerances and a hold. Moderate Reacher checks joints while Strict tests endpoint distance over two observations. Both TwoRoom settings use swept collision checks. Strict also requires a valid route ending on the goal side within eight units. See the [upstream protocol](https://github.com/DavidSunok/CLEAR-LeWM/blob/18275b66b26899ea451ecdfacf4710a7c3062e5c/docs/V1_EVALUATION.md).

## What was trained and tested?

An initial audit found overlap in the broad training pools. We excluded entire source episodes reserved for these manifests, DynaGoal and additional public panels, then trained on restricted pools. This includes fitting the learned response, scales and missing-target priors. The original engineering work had already used these environments. These runs measure episode-level separation in familiar tasks.

| Policy component | Removed from original pool | Eligible training episodes |
|---|---:|---:|
| PushT shorter prefix | 163 | 3,047 |
| PushT longer prefix | 616 | 9,117 |
| Cube | 77 | 1,178 |
| Reacher | 23 | 318 |
| TwoRoom | 645 | 7,706 |

TwoRoom uses an 800-episode subset for its Grid predictor. The four policies are task-specific. They use contact planning for PushT, NeuralFiber for Cube, a landing correction for Reacher and Grid for TwoRoom. The evaluator uses 100 parallel environments and passes each active example separately to its planner. Each plan commits up to 25 commands, then replans once if necessary. No state labels or future actions are available to the planner.

We checked 72 Fiber runs, 168 published runs and all 24 upstream manifests. The archive audit verifies model digests, training exclusions, evaluation order, reset and route records, action arrays, command hashes and the previous five actions at replanning. A separate read of the four original datasets reproduced all 7,200 initial history windows, including zero padding before episode start. The archived records contain first hits from the evaluator. Rechecking those records does not independently re-simulate the environments.

## Reproduce the comparison

The CSV has one row per listed task. The `hit` columns are the first successful step, with zero for a timeout. Each `sha` column identifies the corresponding action stream. Reference columns are binary indicators. The provenance file retains the identity of the original source snapshot, results and upstream files.

```bash
python -m experiments.clear.analyze

# Full audit from a normal Git clone
git clone https://github.com/DavidSunok/CLEAR-LeWM.git research/CLEAR-LeWM
git -C research/CLEAR-LeWM checkout --detach 18275b66b26899ea451ecdfacf4710a7c3062e5c
mkdir -p reports/clear-source
git archive research-snapshot-v1 fiber scripts/clear_eval.py | tar xf - -C reports/clear-source
python tools/artifacts.py fetch clear-models clear-runs
python -m experiments.clear.analyze --root .
```

For a shallow checkout, first run `git fetch origin tag research-snapshot-v1`. The original [source tree](https://github.com/tomdif/FiberJepa/tree/18ed67f5e40c22e08203675cf574f8084be1f8f7) preserves the byte digests captured at evaluation. Current source files have editorial and packaging changes.

To rerun the controllers, use the [evaluation environment](../../requirements/evaluation.txt), the pinned [LeWM tree](https://github.com/lucas-maes/le-wm/tree/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac) under `research/le-wm` and the four [canonical datasets](https://github.com/DavidSunok/CLEAR-LeWM/blob/18275b66b26899ea451ecdfacf4710a7c3062e5c/DATA_SPEC.md) at the [project paths](../../fiber/data.py). Keep the original and newly generated records separate.

```bash
source scripts/env.sh
python -m experiments.clear.history
for task in pusht cube reacher tworoom
do
  python -m scripts.clear_eval "$task" --tag local
done
```

The result indicators in the reference columns are attributed to DavidSunok's CLEAR-LeWM v1.0.0 release under the [upstream license](../../licenses/CLEAR-LeWM.txt). No external checkpoints or dataset frames are redistributed.
