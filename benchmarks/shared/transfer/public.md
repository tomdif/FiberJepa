# How much carries over to the public tasks?

**The same Unified checkpoint per fit solved 3,590 of 3,600 short trials and 448 of 450 longer trials.** Its largest gains over [Shared](../policy.md) were on longer pushes and moving through doorways. The ten short misses all came from four PushT starts. The two long misses were also pushes. An [additional run on a different GPU](../turn_return/public.md) recorded four long misses. When the camera updated less often, simply repeating the old frame failed badly.

[Short ledger](public-familiar.csv) · [Long ledger](public-horizon.csv) · [Scores and paired changes](public.json) · [Actions and replay receipts](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-public.zip) · [New episodes](README.md) · [What went wrong on both misses](../diagnosis/README.md)

## Short goals

These are familiar [LeWM draws](../familiar.md). The image goal is 25 recorded actions away. Planning uses five new actions per observation until the first native success or command 50. The usual protocol includes the preceding five commands. The three fits use the same 1,200 draws, including a repeated TwoRoom start, for 1,199 distinct task and row combinations.

| Task | Unified by 25 | Unified by 50 | Shared by 50 | Earlier paths | INTACT E5 Direct |
| --- | ---: | ---: | ---: | ---: | ---: |
| TwoRoom | 897 | 900 | 897 | 897 | 627 |
| Reacher | 883 | 900 | 900 | 890 | 896 |
| Cube | 900 | 900 | 900 | 896 | 900 |
| PushT | 886 | 890 | 886 | 631 | 803 |
| **Total** | **3,566** | **3,590** | **3,583** | **3,314** | **3,226** |

Training seeds 0, 42 and 3072 solved 1,196, 1,197 and 1,197 trials. Against Shared, Unified recovered nine failures and lost two successes. All three fits missed PushT rows 1676973, 584462 and 1070674. Fit 0 also missed row 2179851. The seven net recoveries are a small change on a familiar set.

Giving all methods zeros in place of past commands on the same draws produced **3,591** for Unified, 3,588 for Shared, 3,327 for the earlier planner and 2,956 for E5. On the smaller 50-start cold panel they scored 600, 600, 543 and 478 out of 600. E5 has task-specific components and different training data. Its [original 25-command cadence](../peer.md) yielded 3,283 on the main panel.

## Longer goals

Each task uses the same 50 public image pairs for three repeats. PushT draws come from just 21 source episodes. The H-JEPA and LeWM numbers are [our runs of the released models](../../hjepa/README.md) with evaluation seeds 42, 43 and 44. The Fiber columns use three training fits. All receive zero action history at reset. Cube uses 30 commands, PushT 90 and FourRoom 210.

| Task | Unified | Shared | Stale image | H-JEPA | LeWM | Fiber specialists |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cube | 150 | 150 | 150 | 82 | 38 | 150 |
| PushT | 148 | 98 | 13 | 66 | 61 | 150 |
| FourRoom | 150 | 7 | 150 | 140 | 64 | 150 |
| **Total** | **448** | **255** | **313** | **288** | **163** | **450** |

Unified recovered 51 missed pushes and lost one success relative to Shared. Fit 0 missed case 18. Fit 3072 missed case 6. All three reached every FourRoom goal. The separate [HWM L3](../../hjepa/hwm/reference-first.csv) model reached 148 of 150 on that task. Ant needs eight action coordinates and is outside this five-output model.

**Observation timing matters.** Unified and Shared receive a new image every five commands. The released comparison models usually act for ten, with [an extra decision](../interval/decisions.json) five moves before the end. The stale control runs two five-command plans on the same image before applying either, passing the first block to the second call as action history. This changes the relationship between the image and history. Its failure says little about the best performance available at that cadence. We therefore [specified a separate test](../interval/protocol.md) that plans all ten actions together.

These results check familiar cases after development. They do not establish a leaderboard ranking or equalize inference cost and training. The [registered comparison](README.md) provides stronger evidence about episode transfer. [Timing data](../../performance/README.md) separate training size, per-call cost and observation frequency.

## Verify the 8,700 trials

```bash
python -m experiments.shared.public_unified_report
python tools/artifacts.py fetch unified-public
python -m experiments.shared.public_unified_report --raw results/shared/unified-public
```

The first command checks both ledgers and reconstructs the comparisons. The last checks policies, case order, actions and replay receipts against the release. Use `python -m experiments.shared.unified_public familiar --verify` with the [standard data](../../../docs/standard.md), then `python -m experiments.shared.unified_public horizon --verify` in the H-JEPA environment with the [weights](../unified.md) for native replay.
