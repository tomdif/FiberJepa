# Where the shared controller breaks down

**Follow-up.** On these same tasks, [Unified](transfer/public.md) reached 148/150 pushes and 150/150 room goals. There is a separate [transfer study on additional episodes](transfer/README.md).

The [four-task controller](policy.md) solved all 150 Cube attempts and 98 of 150 longer PushT attempts on the public H-JEPA goals. It solved **7 of 150** when transferred from TwoRoom to FourRoom. The original [specialist results](../hjepa/README.md) used separately trained controllers. The high [familiar score](familiar.md) says little about routing around a new arrangement of walls.

[Every matched start](horizon.csv) · [First-hit summaries and correction counts](horizon.json) · [Full actions and superseded runs](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-horizon.zip) · [Manifest](../artifacts/shared-horizon.json) · [Evaluator](../../experiments/shared/horizon.py) · [Analysis](../../experiments/shared/horizon_report.py)

## Public goal images

Each task has 50 fixed starts. Fiber rows total the three training fits (0, 42 and 3072). H-JEPA and LeWM rows total three evaluation seeds (42, 43 and 44) on released models. These are 50 goals repeated three times per task. They are familiar from the specialist research. The shared weight files, input processing and controller settings are the same across tasks. The stored goal image can be much further in the future than the 25-command examples used in training. The controller may make several attempts within one episode, always from its actual state.

| Task | Goal offset | Budget | Shared | Earlier paths | H-JEPA | LeWM | Fiber specialists |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cube | 20 | 30 | **150** | 146 | 82 | 38 | 150 |
| PushT | 75 | 90 | **98** | 2 | 66 | 61 | 150 |
| FourRoom | 75 | 210 | **7** | 3 | 140 | 64 | 150 |

The separate [HWM L3](../hjepa/hwm/reference-first.csv) reference reached **148 of 150** in FourRoom. No single policy wins every comparison. Ant requires eight action coordinates and body sensors, outside the shared model's five-output RGB interface. We exclude Ant and make no claim about a four-task H-JEPA average.

| Task | Shared by fit | Mean commands | Earlier paths by fit | Mean commands |
| --- | --- | ---: | --- | ---: |
| Cube | 50, 50, 50 | 22.14 | 48, 50, 48 | 22.51 |
| PushT | 32, 33, 33 | 54.43 | 1, 1, 0 | 89.45 |
| FourRoom | 4, 1, 2 | 204.52 | 1, 0, 2 | 209.03 |

The new rows use the same stored images, native resets, simulator success and action limits as the [released tasks](../hjepa/README.md). They receive no recorded action history and see an updated image every five commands. The specialist uses ten-command intervals. In the [earlier evaluation](../hjepa/reference-first.csv), the reference controllers usually act for ten but [replan once more](interval/decisions.json) with five commands left. Different feedback, search, training data, objectives and control budgets preclude a pure architecture comparison. A miss costs the full budget in the means above.

The shared rule already repeats its 25-command clock. For the earlier paths control only, an adapter repeats the last 25-command cycle after command 50 while keeping the actual action history and previous representation. Neither gets a goal offset, room layout, object coordinates, grades or simulator state as network input.

## FourRoom correction

The simulator's position setter used a tensor view of the array in the task object. Stepping the simulator could therefore change the initial position of the moving distractor for a subsequent run in the same process. A reset audit caught this by comparing the source arrays before and after movement. First results were **8 of 150** for Shared and **4 of 150** for paths.

We replaced all six FourRoom runs. The new wrapper copies the positions and checks that the rendered reset equals the original RGB start byte for byte before every rollout and action replay. This changed the action hash in 184 of 300 attempts and the first hit in six. No model or planner setting changed. Only the fresh-copy results enter the table. Archive directory `first` and CSV columns beginning `first_` retain the superseded cases. The public specialist and reference totals above come from the earlier separate studies. The new evaluator leaves their source files intact.

## Check the measurements

```bash
python -m experiments.shared.horizon_report
python tools/artifacts.py fetch shared-horizon
python -m experiments.shared.horizon_report --raw results/shared/horizon
```

For physical replay, install the [H-JEPA environment and goal files](../hjepa/README.md). Launch from the project root with all three shared fits present.

```bash
python tools/artifacts.py fetch shared-base shared-policy shared-replication
source scripts/hjepa_env.sh
for task in cube pusht fourroom; do
    python -m experiments.shared.horizon "$task" --verify
done
```

Remove `--verify` and use `--dest results/local-horizon` for fresh policy rollouts. The verifier checks the selected commands from native resets. The compact report separately checks the exact actor metadata against the [public comparison](familiar.json), all archived digests, correct padding, limits, clock, task file, lengths and alignment with the reference tables.
