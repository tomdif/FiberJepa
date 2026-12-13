# Four public H-JEPA simulator tasks

**Fiber solved all 600 attempts by the published deadlines.** Running the released hierarchical models locally gave 392 successes and LeWM gave 188. These are 200 fixed tasks, each repeated with three sets of weights per method. A tighter deadline reverses the result on Cube. With only 15 actions H-JEPA succeeded 79 times and Fiber succeeded four times.

[Reproduce Cube on CPU](cpu/README.md) · [Every first hit](reference-first.csv) · [Success at every deadline](reference-summary.json) · [Checkpoint and solver records](reference-runs.json) · [Checksums](../artifacts/solver-simulator.json) · [DROID](../droid/references.md)

## What we compared

We used the [released task files](https://huggingface.co/datasets/jepa-world-models/h-jepa) in the authors' [Stable WorldModel fork](https://github.com/kevinghst/H-JEPA/tree/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7/stable_worldmodel). The [Fiber adapter](../../scripts/native_h.py) starts without previous actions and replans after every ten commands. Each task file contains 50 tasks, shared across fits 0, 42 and 3072. On Cube, PushT and FourRoom the reference solvers use ten-command intervals until the final ten commands, which [split into two groups of five](../shared/interval/decisions.json).

The [upstream runner](../../scripts/reference_h.py) uses the released evaluation configurations, weights and seeds 42, 43 and 44. The LeWM column uses the flat controller distributed with H-JEPA. We matched task file hashes, initial conditions, goals, simulator and maximum actions. Each system kept its own search, observation history and training procedure. Compute was unconstrained. These are local results for entire systems. They do not isolate the contribution of an embedding or reproduce a table from the [paper](https://arxiv.org/abs/2610.06805).

| Task | Published limit | Fiber | H-JEPA | LeWM | Fiber gain over H-JEPA in points, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Cube](split_h_cube.json) | 30 | 150 / 150 | 82 / 150 (L4) | 38 / 150 | +45.33 [37.33, 53.33] |
| [PushT](split_h_pusht.json) | 90 | 150 / 150 | 66 / 150 (L2) | 61 / 150 | +56.00 [44.85, 66.67] |
| [Visual AntMaze](split_h_ant.json) | 350 | 150 / 150 | 104 / 150 (L3) | 25 / 150 | +30.67 [22.00, 40.00] |
| [FourRoom](split_h_fourroom.json) | 210 | 150 / 150 | 140 / 150 (L3) | 64 / 150 | +6.67 [2.67, 11.33] |

**Stronger FourRoom baseline.** We also ran the released HWM L3 controller on these 50 tasks. It scored **148 / 150** across the three seeds (48, 50 and 50). The specialist Fiber advantage of 1.33 points has an interval of 0.00 to 3.33. With misses charged at 210, Fiber averaged 84.43 commands to HWM's 167.07. The difference of 82.65 commands has an interval of 80.05 to 85.19. Counts refer to environment actions, which have different planning costs. This comparison uses a separate reference from the H-JEPA L3 row above. [Per-case results](hwm/reference-first.csv) · [Statistics](hwm/reference-summary.json) · [Solver logs](../artifacts/solver-fourroom.json) · [Verification](../../experiments/references/fourroom.py)

The offsets in the released [task files](../../scripts/get_hjepa.py) are 20 on Cube and 75 on PushT and FourRoom. Ant uses named navigation goals. FourRoom's YAML default offset is 60 when generating cases. Both runners [load the saved tasks](https://github.com/kevinghst/H-JEPA/blob/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7/stable_worldmodel/world.py#L944-L984), so the saved goal wins.

For each task we averaged the success indicators across that controller's three fits. We then resampled whole source episodes 50,000 times with replacement, keeping all tasks from each selected source together and using the same draw for each controller. PushT has 21 distinct source episodes and the other panels have 50 each. Intervals are descriptive, unadjusted and conditional on the weights. They do not quantify future hardware reliability.

## Model size

These are parameter counts for a single fitted controller on the named task. The four Fiber policies have different architectures. They commit ten actions at a time. The [standard plan timings](../performance/README.md) use a different protocol.

| Task | Fiber | H-JEPA | LeWM |
| --- | ---: | ---: | ---: |
| Cube | 2,655,791 | 47,092,200 | 11,288,196 |
| PushT | 1,767,931 | 23,222,714 | 11,288,046 |
| Visual AntMaze | 2,117,869 | 34,758,834 | 12,349,210 |
| FourRoom | 7,909 | 21,664,134 | 14,714,170 |

[Model records](native.json) · [Reference checkpoints](reference-runs.json) · [Faster Cube pickup on 100 reserved tasks](stride/README.md)

## When the answer changes

The half-budget check below is exploratory. It uses first success during the original rollout. No planner was given a new deadline or retrained. Mean commands includes failures at the published cap, with columns in Fiber, H-JEPA, LeWM order.

| Task | Half budget | Fiber successes | H-JEPA successes | LeWM successes | Mean commands to hit or cap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cube | 15 | 4 | 79 | 18 | 21.63 / 21.41 / 26.26 |
| PushT | 45 | 7 | 1 | 0 | 48.04 / 82.94 / 84.92 |
| Visual AntMaze | 175 | 148 | 5 | 4 | 112.66 / 296.40 / 327.20 |
| FourRoom | 105 | 150 | 0 | 0 | 84.43 / 178.25 / 191.78 |

Cube exposes the most useful weakness. H-JEPA already had 79 of its eventual 82 successes halfway through the budget. Fiber usually arrived later, passing 143 by command 25 and reaching 150 by 27. The [timing follow-up](stride/README.md) kept these Cube weights and reached 300/300 by command 15 on 100 reserved pickups, compared with 139/300 for H-JEPA L4. A simpler inverse model with the new clock also reached 300/300 by 15. By 10 the full model led it by four percentage points.

## Observations and overlap

Read the [first hits and action digests](native.csv) and [model and protocol details](native.json). The twelve runs use distinct policies for the four environments. Visual AntMaze uses the permitted 27-component body information for start and goal, with global XY removed. The remaining policies use image feedback and their own past commands. Visual control, explicit geometry, learned dynamics and planning contribute in different proportions across tasks.

The first FourRoom training pool overlapped the published validation data. Those fits are excluded. The reported rerun used source episodes 150 through 949. The [audit](../../scripts/audit_splits.py) compares short state sequences at three points per evaluation task with the local training source and found zero matches to trained episodes after exclusions. This check can miss approximate or transformed duplicates.

[PushT replay audit](replay.md) documents an overlap between two LeWM workers. All four rechecked tasks matched on outcomes and non-timing solver records.

## Reproduce the tables

The compact check reads the records in this directory. The second check verifies all 24 reference runs against their archives and reconstructs the 600 Fiber action digests.

```bash
python -m experiments.references.analyze simulator
python tools/artifacts.py fetch solver-simulator long-runs
python -m experiments.references.analyze simulator --traces results
```

To rerun the upstream planners from a fresh checkout, use the upstream license and environment instructions. The [collector](../../experiments/references/collect.py) retains case outcomes and solver profiles. Hardware timing, profiles and file hashes can change on a fresh run.

```bash
bash scripts/setup_hjepa.sh
source scripts/hjepa_env.sh
export PYTHONPATH="$PYTHONPATH:$PWD/research/H-JEPA/h_jepa"
python scripts/get_hweights.py sim
for task in cube pusht ant fourroom; do
    case "$task" in
        cube) model=hjepa_l4 ;;
        pusht) model=hjepa_l2 ;;
        *) model=hjepa_l3 ;;
    esac
    python scripts/reference_h.py "$task" --model "$model" lewm
    python -m experiments.references.collect "$task" --model "$model" lewm --destination scratch/references
done
```
