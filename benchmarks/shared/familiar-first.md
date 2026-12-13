# Public draws with the fixed four-task policy

**Training seed 0 solved 1,195 of 1,200 public draws.** The earlier `paths` planner using the same global checkpoint solved 1,110. The INTACT E5 Direct reference solved 1,084 when called every five commands. The largest change was in pushing. All of these starts had been used in earlier research here. They serve as a regression check. The [separate confirmation protocol](confirmation/protocol.md) fixes new cases.

[All cases](familiar-first.csv) · [Configuration, counts and bounds](familiar-first.json) · [Raw actions](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-public.zip) · [Manifest](../artifacts/shared-public.json) · [Model and training](policy.md) · [E5 sources](peer.md) · [Audit](../../experiments/shared/familiar.py)

## Same starts and visual feedback

Each task has 300 draws using the [public evaluation schedule](../standard/official.csv). They contain 1,199 unique start rows across 1,200 draws. Each controller initially receives up to five recorded commands, padded with zeros when necessary. It can act for 50 commands to match the goal shown 25 steps after the starting image. It observes a fresh image after each five-command block. Each row uses the same training seed across tasks. The E5 reference has a different head for each simulator.

| Policy | TwoRoom | Reacher | Cube | PushT | By 25 | By 50 | Mean commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Fiber-JEPA Shared** | 299 | 300 | 300 | 296 | 1,185 | **1,195** | 15.34 |
| Earlier `paths` | 299 | 297 | 298 | 216 | 1,104 | 1,110 | 17.36 |
| INTACT E5 Direct, five-command feedback | 219 | 299 | 300 | 266 | 976 | 1,084 | 18.47 |

The new policy solved 86 previously missed cases and lost one prior success. On PushT it solved 81 previous misses and lost one. It cleared 292 of the 300 pushes by command 25. The full controller uses 225 scored paths per decision versus 41 for the earlier planner. Mean commands charge every miss 50 and do not measure wall-clock latency. Both the training data and inference cost differ from E5. These local adaptations should be distinguished from the [authors' original observation schedule](peer.md).

## Remove prior actions

Set the five pre-start controls to zero for every actor and keep all 1,200 image pairs unchanged. Subsequent observations and commands are available as usual. The file key `unseen_history` refers to withheld previous actions on these same starts.

| Policy | TwoRoom | Reacher | Cube | PushT | By 25 | By 50 | Mean commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Fiber-JEPA Shared** | 299 | 300 | 300 | 297 | 1,187 | **1,196** | 15.33 |
| Earlier `paths` | 299 | 298 | 300 | 228 | 1,115 | 1,125 | 17.01 |
| INTACT E5 Direct, five-command feedback | 219 | 298 | 267 | 209 | 897 | 993 | 19.91 |

On the separate [native 50-start draw per task](../standard/native.csv) without previous commands the same three policies solved 200, 184 and 160 of 200. The new policy solved 199 by command 25. Keep this draw separate because it can overlap the larger panel.

## Verify the comparison

The table files preserve all three E5 fits and the earlier seed-0 `open` control which observes after 25 actions. The narrative compares only seed 0 here. The [model choice](https://github.com/tomdif/FiberJepa/blob/e1046ac/benchmarks/shared/policy.md) preceded the public rerun. Disclosure of the first fit precedes collecting the remaining shared-policy results. There is no selection of a different fit or planner per task.

The native E5 outputs occasionally exceed the nominal unit bound. We preserve those requests and the simulator's usual handling. Across its three fits this happened on 130 of 3,600 public trials with history, 58 of 3,600 with history withheld and 10 of 600 on the smaller draw. Fiber requests are bounded. The [ledger](familiar-first.csv) gives the first successful command or zero for a miss. Blank cells denote an unrun combination.

```bash
python -m experiments.shared.familiar
python tools/artifacts.py fetch shared-public shared-feedback
python -m experiments.shared.familiar --raw results/shared
```

To rerun locally, first install the [shared policy and matching global model](policy.md) and [E5 runtime](peer.md). Use a clean results folder. Use a separate process so the deterministic reference configuration applies before CUDA initializes.

```bash
python tools/artifacts.py fetch shared-policy shared-base
python -m experiments.shared.standard --kinds shared paths --seeds 0
python -m experiments.shared.standard --kinds e5
```

The first mixed process completed the seed-0 Fiber PushT files. The reference stopped before writing a result because its CUDA workspace setting was loaded too late. The separate runs reused the verified Fiber files and produced all reference results. For the E5 runs with history withheld the adapter loads the same hashed weights and skips the optional two-image validation probe. The [prior feedback study](peer.md) supplies the reference results for both original schedules.
