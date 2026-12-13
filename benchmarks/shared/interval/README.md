# Ten commands from a single image

**One ten-move plan raised PushT success from 20.70% to 91.93% when the next image arrived ten commands later.** The old control had called the planner again on the same image halfway through. With an actual new image after five commands we still do better, reaching **96.08%**. We recommend five when available.

[Design](protocol.md) · [Pre-evaluation registration](https://github.com/tomdif/FiberJepa/tree/c35c509/benchmarks/shared/interval) · [Practice selection](selection.json) · [All additional episodes](outcomes.csv) · [Public goals](public.csv) · [Paired analysis](summary.json) · [Actions and replay receipts](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-sparse.zip)

## Why repeating the frame failed

Suppose the image shows the hand just short of the block. After five commands the hand could already have pushed the object. A second plan using the old frame sees it still waiting to be pushed. That control combines an old image with commands that are supposed to have changed it.

The new controller selects **one trajectory** and executes its first ten moves before observing again. The internal model normally compares images five moves apart. To estimate the missing reference for its memory, it advances the original latent state through the first five planned commands. At move ten it uses the **real** camera image and the last five actions. It never asks the simulator for an intermediate image. Position on the route map, when active, advances using the calibrated pixel response.

The [same 3,588,993 parameters](../unified.md) and a single set of 1,464 calibration values serve every task. Use the same weight file in either mode.

```bash
python -m pip install -e ".[unified]"
python tools/artifacts.py fetch shared-proposals
python examples/unified.py --interval 10
```

In Python, use `from fiber.sparse import Session, controller` in the [standard example](../unified.md#try-a-frame-pair). Supply a current RGB image to `advance`, execute all ten controls and supply the next image. Create a fresh session after any interruption or reset. The new mode assumes exact execution in simulation.

## Additional episodes

Use the same 834 PushT episodes and 856 FourRoom crossings as the [retry study](../deadlines/README.md). Each three-fit result includes all cases. The five-command control was rerun. Every first success matched the earlier run censored at the same deadline. These two studies share their episodes.

| Feedback and planner | PushT by 25 | By 50 | By 75 | By 90 / 2,502 | Mean moves | FourRoom by 210 / 2,568 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10, repeat the old frame | 383 | 417 | 441 | 518 | 78.76 | 2,568 |
| 10, one plan, retain old memory | 59 | 2,195 | 2,248 | 2,288 | 47.54 | 2,568 |
| **10, one plan, predict midpoint** | 64 | 2,178 | 2,244 | **2,300** | 47.44 | **2,568** |
| 5, regular Unified | 2,044 | 2,268 | 2,269 | 2,404 | 32.20 | 2,568 |

The ten-command rule improved late recovery but was slow to finish. Only 64 pushes succeeded by command 25. It spends part of the early sequence planning beyond the next observation. [A separate development study](../turn_return/intervals.md) investigates when a plan should aim to finish. Mean PushT cost charges 90 for misses.

### Four paired comparisons

Each row gives the selected ten-command rule minus its comparator. Intervals use 100,000 clustered bootstrap draws and adjust across all four tests. PushT sampling keeps entire reset families together. Room sampling keeps all three fits of a case together.

| Test | Gained | Lost | Difference in points | Adjusted 98.75% interval | Decision |
| --- | ---: | ---: | ---: | --- | --- |
| PushT vs stale frame | 1,799 | 17 | +71.22 | +66.08 to +75.97 | Recovery supported |
| PushT vs regular | 42 | 146 | −4.16 | −6.07 to −2.38 | Missed 3-point tolerance |
| FourRoom vs regular | 0 | 0 | 0 | Exact bound below | Met 1-point tolerance |
| PushT vs previous memory | 86 | 74 | +0.48 | −0.69 to +1.78 | Inconclusive |

On the 856 room crossings the exact one-sided upper bound for any loss per independent episode was 0.511%. A tie cannot prove identical behavior. **The supported result concerns planning a coherent block and its timing.** The matched memory comparison does not establish a benefit from predicting the missing midpoint alone. The stale control used two planner calls, while both new ten-command arms used one.

### Selection and replication

The [8,064 practice attempts](practice.csv) crossed six horizon sequences with two memory rules alongside stale and regular controls. At equal weight per domain, `rolling` won with 356/384 pushes and 192/192 crossings. It uses repeated plan lengths of 25, 25, 15, 20, 10, 20, 10, 20 and 10. The selected rule solved 760, 771 and 769 pushes on the additional episodes across fits 0, 42 and 3072. [All practice actions](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-interval.zip) are available.

### Diagnostic replay

In 202 misses with the selected rule, the fingertip individually came within 20 units of its target at least once in 156 attempts. The combined position error crossed the same threshold in only six. The object reached the requested position and orientation simultaneously at least once in 60 misses. The failures occurred on 144 starts, including 15 that no fit solved. See the [identical definitions](../diagnosis/README.md), [all 10,008 pushes](../diagnosis/sparse.csv), [counts](../diagnosis/sparse.json) and [per-command errors](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-sparse-errors.zip). This post hoc analysis uses 515,243 commands and leaves the registered score intact.

## Public H-JEPA starts with ten commands per observation

The public panels motivated the study. These numbers are descriptive. Fiber uses one new RGB observation per ten commands. The released solvers take one extra decision five commands before the end. See the correction below. Budgets are 30 for Cube, 90 for PushT and 210 for FourRoom. Each task uses 50 familiar starts repeated three times. The Fiber rows use three training fits. Released reference models use three checkpoints paired with the corresponding planner seeds 42, 43 and 44.

**Timing correction.** The original text described the intervals as identical. [All 1,050 reference traces](decisions.json), including HWM, show that the solver commits two blocks of five until the last ten moves, then makes two decisions of five. The extra decision is at 25, 85 or 205 moves, respectively. We verified this by [reconstructing the execution horizons](../../../experiments/shared/ticks.py) and by logging actual policy calls on four practice runs with the PushT fork. This correction leaves all counts unchanged. A [new comparison with that extra decision](../turn_return/public.md) covers all three tasks.

| Controller | Cube | PushT | FourRoom | Total / 450 |
| --- | ---: | ---: | ---: | ---: |
| Unified with stale frames | 150 | 13 | 150 | 313 |
| Unified, previous memory | 146 | 138 | 150 | 434 |
| **Unified, predicted midpoint** | **150** | **138** | **150** | **438** |
| H-JEPA | 82 | 66 | 140 | 288 |
| LeWM released with H-JEPA | 38 | 61 | 64 | 163 |

The [earlier comparison](../transfer/public.md) includes the regular five-command controller at 448/450, HWM at 148/150 on FourRoom, and separate Fiber specialists that solved all 450 across these tasks. Ant uses eight action coordinates and is outside the policy's five outputs. These results show an advantage on the specified public starts. Training data, supervision, search, code and model sizes differ. There is no independent ranking or real-robot claim.

## Planning cost

All times below are median milliseconds to return the first decision on the same 50 pairs per task on an A100. Batch size is one. Five warm-ups precede timing. Runs are separate, with the same image hashes and runtime. [Exact parameters, p95, and individual measurements](../../performance/README.md#longer-public-h-jepa-tasks) include planning. The full model size for both Unified columns is 3.59M parameters plus calibration.

| Task | Unified | Unified with CUDA graph | H-JEPA | LeWM |
| --- | ---: | ---: | ---: | ---: |
| Cube | 198.74 | 49.95 | 1,687.58 | 1,385.11 |
| PushT | 200.60 | 50.08 | 4,721.72 | 8,643.02 |
| FourRoom | 207.46 | 57.43 | 2,957.75 | 9,617.43 |

The [graph check](../../performance/sparse/parity.json) found identical ten-command output on all 150 first calls and identical actions and memory on 231 paired calls across both schedules, using changing inputs. The graph option is serial and lazy. On this A100, capturing the first phase took 1.42 seconds. Exercising all 50 possible ten-command phases accumulated 35.46 seconds of setup. This cost is excluded from the table. For an intermittent workload, eager execution can be preferable.

## Check the evidence

```bash
python -m experiments.shared.choose_interval
python -m experiments.shared.interval_lock verify
python -m experiments.shared.interval_report
python -m experiments.shared.contact_report sparse
python -m experiments.performance.sparse verify
python tools/artifacts.py fetch unified-interval unified-sparse
python -m experiments.shared.choose_interval --raw results/shared/interval
python -m experiments.shared.interval_report --raw results/shared/interval-test
```

In the [transfer environments](../transfer/README.md), rebuild [the additional endpoints](../deadlines/README.md) and use `python -m experiments.shared.interval_test verify distance` for native PushT replay. In the H-JEPA environment use `breadth`, `cube`, `pusht` and `fourroom` as the panel argument. Replace `verify` with `run` and a fresh `--dest` folder to replan. All 21,180 test attempts passed independent replay. With `unified-sparse-errors` downloaded, run `python -m experiments.shared.contact_audit ten` to recheck the native diagnostics, or `python -m experiments.shared.contact_report sparse --raw results/shared/diagnosis` to regrade the recorded errors.
