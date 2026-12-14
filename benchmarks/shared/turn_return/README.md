# Turn the object and bring the fingertip back

**A penalty for letting the fingertip leave the image raised Unified from 91.44% to 93.39%** on 1,024 new simulated pushes with three fits. Of 60 net recoveries, 57 came from the hardest group, where the object needs a large turn and the fingertip must return. The previous Shared policy reached 70.12%. One Unified checkpoint per fit supplies the encoder, motion model, contact score, learned path distribution and route estimates. No weights changed to add the penalty.

[Protocol](protocol.md) · [Registration preceding the trials](https://github.com/tomdif/FiberJepa/tree/7e4f013/benchmarks/shared/turn_return) · [All 1,024 tasks and solutions](independent.jsonl) · [First hits](outcomes.csv) · [All results and paired comparisons](summary.json) · [All 46,080 command sequences and receipts](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-turn.zip) · [Familiar public tasks](public.md)

[Replay policies offline, including H-JEPA and LeWM](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-unified.html) · [Reading the animation and verifying all 2,909,095 frames](../../../viewer/README.md)

## What is difficult here?

For a turn with return, the fingertip in the two input pictures can look almost stationary. The block might point in the opposite direction. The controller has to plan a detour that moves something else and then avoid disturbing it on the way home.

The [generator](design.md) accepted only cases with a verified 75-command solution whose first success came after 25 commands. Other paths can solve the same goals earlier. One quarter of the examples come from each motion group. Success requires the **combined** position error for the fingertip and object to be under 20 board units and the orientation error to be under 20° at the same instant. Allow 90 commands. No model sees the generating path, pose labels or simulator state. This is a constructed test in the PushT simulator with a fixed object and camera. It is distinct from the [public draws](../transfer/public.md).

## Success by command 90

Each cell covers 256 starts and three training fits, for 768 trials. The final column averages the number of moves with failures charged 90. Every trial was replayed from its recorded controls. All 2,728,433 executed commands were within bounds.

| Variant | Moves per image | Translate | Turn | Translate and return | Turn and return | Total / 3,072 | Success | Mean moves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared | 5 | 744 | 452 | 729 | 229 | 2,154 | 70.12% | 48.41 |
| Geometric proposals | 5 | 760 | 611 | 742 | 485 | 2,598 | 84.57% | 43.30 |
| Short retries | 5 | 756 | 663 | 739 | 519 | 2,677 | 87.14% | 38.76 |
| Unified | 5 | 760 | 694 | 749 | 606 | 2,809 | 91.44% | 39.64 |
| **Unified with boundary cost** | **5** | **763** | **696** | **747** | **663** | **2,869** | **93.39%** | **39.31** |
| Rolling | 10 | 740 | 622 | 725 | 532 | 2,619 | 85.25% | 53.96 |
| Late | 10 | 752 | 676 | 728 | 595 | 2,751 | 89.55% | 60.77 |
| Late, previous observation | 10 | 754 | 689 | 733 | 615 | 2,791 | 90.85% | 60.74 |
| Late with boundary cost | 10 | 749 | 688 | 732 | 654 | 2,823 | 91.89% | 59.98 |
| Rolling with last look | 10¹ | 741 | 626 | 726 | 532 | 2,625 | 85.45% | 53.96 |
| Late with last look | 10¹ | 751 | 676 | 730 | 598 | 2,755 | 89.68% | 60.77 |
| Late, cost and last look | 10¹ | 749 | 689 | 733 | 656 | 2,827 | 92.02% | 59.98 |
| INTACT E5 Direct | 5 | 30 | 1 | 2 | 0 | 33 | 1.07% | 89.51 |
| INTACT E5 Direct | 10 | 29 | 3 | 3 | 0 | 35 | 1.14% | 89.47 |
| INTACT E5 Direct | 25 | 23 | 1 | 1 | 0 | 25 | 0.81% | 89.62 |

¹ After 80 commands, make decisions at 80 and 85, matching the [released reference schedule](../interval/decisions.json). The primary solver comparison uses only the 256 preselected goals and the Late variant with that final observation. The full-panel rows above cannot stand in for the paired comparison.

## What held up?

The paired unit is the case, keeping all three fits together. Intervals are two-sided 99.5833% stratified bootstrap intervals, adjusted for 12 primary tests including the two external comparisons. Differences use percentage points. Gains and losses below count individual trials where only one policy succeeded. A gain is reported as supported only when the entire adjusted interval lies above zero.

| First minus second | Gains | Losses | Difference | Adjusted interval |
| --- | ---: | ---: | ---: | ---: |
| Boundary cost vs Unified | 145 | 85 | +1.95 | +0.59 to +3.35 |
| Late vs Rolling | 249 | 117 | +4.30 | +2.54 to +6.09 |
| Late with boundary cost vs Late | 157 | 85 | +2.34 | +0.91 to +3.81 |
| Predicted vs retained midpoint, Late | 155 | 195 | −1.30 | −3.13 to +0.52 |
| Unified vs Shared | 749 | 94 | +21.32 | +18.75 to +23.89 |
| Unified vs geometric proposals | 357 | 146 | +6.87 | +4.79 to +8.98 |
| Unified vs short retries | 167 | 35 | +4.30 | +3.06 to +5.57 |
| Unified vs E5 at five moves | 2,777 | 1 | +90.36 | +88.67 to +91.93 |
| Late vs E5 at ten moves | 2,716 | 0 | +88.41 | +86.59 to +90.20 |
| Late vs Unified | 176 | 234 | −1.89 | −3.84 to +0.07 |

The [boundary penalty](../../../fiber/placement.py) considers the worst predicted excursion past the camera edge. It cost 85 previously successful attempts while recovering 145. It helped each fit overall, with the three totals rising from 932, 939 and 938 to 951, 962 and 956. The largest remaining problem is still a turn with return, responsible for 105 of the 203 misses. Four starts defeated all three fits with this rule.

**The midpoint prediction is unresolved.** At the slower camera rate, keeping the last real observation in memory had a higher point estimate than predicting an intermediate representation. The interval allows a small gain or a loss. We cannot credit the predictor for this improvement. The camera-rate comparison is also inconclusive.

## Deadlines change the result

| Variant | By 25 | By 50 | By 60 | By 75 | By 85 | By 90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short retries | 2,133 | 2,475 | 2,476 | 2,677 | 2,677 | 2,677 |
| Unified | 2,133 | 2,475 | 2,475 | 2,477 | 2,484 | 2,809 |
| Boundary cost | 2,138 | 2,494 | 2,495 | 2,495 | 2,516 | 2,869 |
| Rolling | 32 | 2,370 | 2,372 | 2,530 | 2,530 | 2,619 |
| Late | 26 | 328 | 2,602 | 2,603 | 2,615 | 2,751 |
| Late with boundary cost | 27 | 327 | 2,680 | 2,681 | 2,692 | 2,823 |

Late aims for completions around 60 and 90, spending about seven more moves on average than Rolling. With a limit of 50 its result is much worse. Even with faster observations, the 40-move retry after 50 makes the last five moves of the budget unusually important. The cost of that choice belongs beside the final success rate.

## Matched reference starts

On the 256 cases selected in advance, **Late with last look solved 682/768 (88.80%), LeWM 338/768 (44.01%) and H-JEPA L2 144/768 (18.75%)**. Each controller had three runs and 90 commands per start. The first 64 cases in each group received identical RGB endpoints and fresh observations before commands 1, 11, 21, 31, 41, 51, 61, 71, 81 and 86. The 256 cases, repeated across fits, are the units of comparison.

| Prespecified comparison | Translate | Turn | Translate and return | Turn and return | By 25 | By 50 | By 75 | By 90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Late with last look | 185 | 171 | 176 | 150 | 6 | 77 | 638 | 682 |
| H-JEPA L2 | 68 | 26 | 43 | 7 | 0 | 2 | 74 | 144 |
| LeWM from H-JEPA release | 116 | 86 | 102 | 34 | 0 | 1 | 29 | 338 |

The four motion columns give final successes out of 192 each. The last four columns count successes across all 768 trials. LeWM solved 309 of its 338 successes in the last 15 commands. Truncating the score at 75 would understate its performance at the registered deadline.

The two primary differences after 90 commands were **+70.05 percentage points** against H-JEPA L2 [64.58, 75.26] and **+44.79** against LeWM [38.67, 51.04]. Both adjusted intervals clear zero. The 12 prespecified tests share one family. Resample cases within motion groups, retaining all three repeats. The three Fiber runs solved 222, 236 and 224 cases, the H-JEPA runs 48, 55 and 41, and the LeWM runs 117, 117 and 104.

**Limits of the comparison.** These are our local runs of the released planners on constructed PushT goals, distinct from published benchmark scores. The reference software used its native action scaling. Before first hit or timeout, 2,061 of 67,164 H-JEPA commands and 1,329 of 65,882 LeWM commands exceeded the nominal bound along at least one axis. We preserved these commands, as [specified](protocol.md). Every Fiber command satisfied the bound. The reset check and common schedule help compare complete solvers. Training data, search, architecture and compute still differ. This comparison cannot isolate the effect of the fiber mechanism. All three models here are visual controllers. See the [separate multimodal study](../../multimodal/results.md) for the shared predictor.

Two later policies had prespecified descriptive checks on these same cases. [Combined](../combined/secondary.json) solved **709/768**, with 506 by command 25. [Unified v2](../unified-v2/secondary.json) solved **735/768**, with 621 by command 25. Their full test histories include earlier work on this task distribution. They do not replace the registered primary comparison.

[First hits](reference.csv) · [Command-by-command counts and intervals](reference.json) · [All 1,536 reference runs](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-reference.zip) · [Checksums](../../artifacts/unified-reference.json) · [Solver adapter](../../../experiments/shared/turn_reference.py)

```bash
python tools/artifacts.py fetch unified-reference
python -m experiments.shared.turn_report --external --raw results/shared/turn-reference
python -m experiments.shared.combined_replay_report --external
python -m experiments.shared.v2_repeat_report --external
```

## Scope and checks

Fiber uses more search than the older Shared policy, 641 forecasts per decision against 225. The geometric and short-retry comparisons each hold the 641 count fixed. The E5 reference has a different training history and action head and no equivalent search. Its [public PushT continuation score](../peer.md) was 774/900 using its usual 25-command interval. These constructed turns start without action history and differ substantially from those public image pairs. They are an out-of-distribution test for Direct. The large gap is specific to this evaluation.

We checked the unexpectedly low E5 results by running our public Direct adapter again with all three original checkpoints on all 1,024 initial image pairs. [Every one of 76,797 comparable initial commands](actor-check.json) matched the recorded 25-move rule exactly. Three commands were unnecessary after a success. The five- and ten-move variants matched their corresponding prefixes. The [audit](../../../experiments/shared/turn_actor_audit.py) checks the initial actions. It cannot establish that the policy is suitable for this task distribution or eliminate differences in training.

The [practice diagnosis](../candidates/README.md) separates missing solutions from selection errors. The [training audit](../rare/README.md) measures exposure to turns that end near the start. The [protocol](protocol.md) allows independent reporting of this first stage. The external reference runs use separate checkpoints, different training and compute, the same goals, and an explicit reset correction checked with all 256 shared solutions. See [the reset audit](upstream.json). No peer result is inferred from performance on familiar starts.

## Reproduce the first stage

```bash
python -m experiments.shared.turn_lock verify
python -m experiments.shared.turn_report
python tools/artifacts.py fetch unified-turn
python -m experiments.shared.turn_report --raw results/shared/turn-return
```

To run physics, install the [training environment](../unified.md), [reference actors](../peer.md) and required archives. Rebuild the practice and independent RGB caches with `python -m experiments.shared.turn_return practice` and `python -m experiments.shared.turn_return independent`. With the original data present, `python -m experiments.shared.turn_test replay --methods unified wide` checks the two five-command policies. For a new run use `run` with a fresh `--dest`. Keep the E5 process separate as specified in the [protocol](protocol.md).
