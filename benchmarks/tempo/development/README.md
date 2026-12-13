# Where did the 25-command budget go?

**Exploratory results.** We tried many approaches, examined failures and chose a controller using these puzzles. The 143,040 attempts below reuse just 2,080 problems. Use the [registered study](../protocol.md) for the comparison on new cases.

[All 131 pilot rows](pilots.csv) · [Extra time and recovery runs](extended.csv) · [Diagnostics](diagnostics.json) · [Travel by start](travel.csv) · [Analysis](../../../experiments/tempo/development.py) · [Stored grades and poses](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-development.zip) · [Diagnostic records](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-diagnostics.zip)

## How much time is available?

The first of ten correct poses has to occur by command 16. In free space, 16 consecutive maximum commands in the same direction move the fingertip about **640 board units along one axis**. This follows from the [reference actuator](https://github.com/halcdev/jepa-dojo/blob/24f06e93ef572a6c72ff5e7ee66b9609aec57e1b/jepa_dojo/pusht_pro/warp_sim.py) with initial velocity zero, no contacts and no walls. The actual board is only 512 units wide. A long detour followed by a push can require more travel than the width of the board.

To estimate how much work a puzzle requires, place an imaginary staging point 52 units behind the center on the line toward the goal. Measure the distance to that point, then add the distance the object needs to move. For each leg use the larger absolute horizontal or vertical displacement, because both control axes can move simultaneously. The [calculation](../../../experiments/tempo/travel.py) uses the puzzle definition after the trial. This is the travel part of the score used to draw difficult practice scenes.

| Estimated travel | Different puzzles | Tempo holds across three fits | Rate | All three missed |
| --- | ---: | ---: | ---: | ---: |
| Under 400 | 1,061 | 3,171 / 3,183 | 99.62% | 1 |
| 400 to below 500 | 518 | 1,504 / 1,554 | 96.78% | 12 |
| 500 to below 600 | 323 | 743 / 969 | 76.68% | 58 |
| 600 to below 650 | 80 | 71 / 240 | 29.58% | 54 |
| 650 or more | 98 | 0 / 294 | 0.00% | 98 |
| **All** | **2,080** | **5,489 / 6,240** | **87.96%** | **223** |

We chose these bins after examining the runs. The 52-unit offset approximates a pushing stance. A trajectory may use a different side, start turning early or finish short of center. The staging point can even fall off the board. This calculation cannot certify impossibility. Of the 223 starts missed by every fit, 152 had estimated travel of at least 600.

## What changed?

We developed two-stage routes on the varied outline tasks, refitted the motion predictor at high command speeds and learned proposal and time networks from image-based practice. We explored changes to proposal timing, remaining-time penalties, predicted intermediate goals, contact sequences, action gradients and multiple training collections. The files include unsuccessful variants, short diagnostic sweeps and model controls. Each `pilots.csv` row combines all starts of one draw with a named variant and fit. The [factory](../../../experiments/tempo/pilots.py) resolves names. Rows on different draws should be kept separate.

The chosen controller appears as `aimed-release`. We verified exact agreement of its fit 0 actions with the development implementation named `aimed-via-branch-side-flow-value-boost-early-strong-school-lots-through` on both draws. It solved 988, 984 and 981 out of 1,120 on draw 572923 and 845, 846 and 845 out of 960 on draw 33460029. Combining the successes of different fits after the fact could cover 1,857 / 2,080. There is no policy here that knows which fit would succeed.

### Did a better command sequence already exist?

We used the simulator retrospectively on the first development draw to [check 384 proposed sequences](../../../experiments/tempo/diagnose.py) at each of the first 16 decisions. We rolled out each sequence from the actual state, up to its horizon or the last possible entry. The check concerns **entry**, which is necessary for a full hold. Choosing a sequence only executes its first command and later observations can change the plan.

| Controller on 1,120 starts | Missed the full hold | No proposed entry on these misses | Any proposed entry | Selected sequence had an entry at least once |
| --- | ---: | ---: | ---: | ---: |
| Contour | 289 | 264 | 25 | 10 |
| Earlier time-guided prototype | 148 | 134 | 14 | 5 |

These two controllers predate the final Tempo fit. The [oracle experiment](../../../experiments/tempo/oracle.py) on the selected pilot substituted exact simulated motion increments when predicting candidates. Its 1,000 / 1,120 score gained 13 starts and lost one against 988. It had privileged access. Even perfecting those increments alone left substantial room for improvement.

### How early must the policy change course?

We took the 132 misses of the selected pilot on the same 1,120 starts. A [retrospective search](../../../experiments/tempo/suffix.py) preserved the first few commands exactly, then tried to repair the rest with full access to the simulator. It checked every one of the 25 commands and the full hold. The last-command search also tried a 65 × 65 grid. All repairs use bounded commands.

| Initial commands kept | 15 | 14 | 12 | 10 | 8 | 6 | 4 | 0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Misses repaired | 2 | 4 | 7 | 10 | 16 | 22 | 24 | 33 |

At zero fixed commands, 24 repairs were available from a [list of previous pilot paths](../../../experiments/tempo/portfolio.json). Including previous simulator-assisted witnesses gave 30. Further optimization gave three more. Thus at least 1,021 / 1,120 of these starts have a demonstrated solution. The other 99 remain unresolved. This is a lower bound on the number of feasible cases, never a controller score. The [older feasibility search](../../../experiments/tempo/feasibility.py) and [witness search](../../../experiments/tempo/witness.py) concern other sets of misses and cannot be added to these repairs.

## What if time changes?

A development recovery policy kept the first **16** Tempo commands, resumed a rolling planning horizon and sometimes nudged the part along an edge to get out of a corner. Its two full draws appear under `ridge16`. We used observed jams to choose that routine. It reached 1,831 / 2,080 by command 25, 2,035 by command 30, 2,078 by command 40 and 2,080 by command 100. These are prefixes of one longer policy. Its commands from 17 onward can differ from the strict controller. Its performance on these familiar cases gives no assurance on new tasks.

The [extended table](extended.csv) lists all recorded budget sweeps. The `shared_commands` column gives the length verified against the strict pilot. Some corner experiments inspected only two groups. Blanks mean the trace ended before that cutoff. The archive also includes local feedback sweeps and short movement probes. Those probes have no task score.

## Verify

The first two commands use the compact records. For a full audit the last two commands check the downloaded files, recompute the strict and extended holds and check the candidate repairs. Original simulation diagnostics are separate from this CPU audit.

```bash
python -m experiments.tempo.development
python -m experiments.tempo.travel
python tools/artifacts.py fetch tempo-development tempo-diagnostics
python -m experiments.tempo.development --root results
python -m experiments.tempo.travel --root results
```

The [practice collections](../README.md#train-from-practice) contain visual estimates and commands. None of the stored evaluations, simulator-assisted diagnostics or post hoc repairs were used as training examples.
