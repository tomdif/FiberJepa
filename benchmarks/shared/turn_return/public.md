# When the reference solvers take their last look

**445 of 450 familiar attempts succeeded with the new timing rule and the reference decision schedule.** Keeping predicted fingertip paths in frame raised that count to 448. At a strict ten commands per image the corresponding figures were 445 and 447. The first timing rule got there sooner on average.

[Results at half and full deadlines with paired intervals](limits.md) · [All first hits](public.csv) · [Counts, time curves and paired changes](public.json) · [3,600 action logs and replay receipts](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-clock.zip) · [Checksums](../../artifacts/unified-clock.json) · [Analysis](../../../experiments/shared/turn_public_report.py)

## Public repeats

The [released controller traces](../interval/decisions.json) show ten commands between decisions until the last ten, which use two decisions of five. Our first [ten-command comparison](../interval/README.md) originally described the schedules as identical. Here we match the extra update at 25 moves in Cube, 85 in PushT and 205 in FourRoom. We include both the original and selected clocks, with and without the last update. Every Fiber row uses the same three Unified weight files, 641 candidate paths per decision and zero initial action history. Each column covers 50 image pairs repeated three times.

| Policy | New observations | Cube | PushT | FourRoom | Total / 450 | PushT moves¹ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Unified | Every 5 | 150 | 146 | 150 | 446 | 36.17 |
| Unified with boundary penalty | Every 5 | 150 | 148 | 150 | 448 | 35.91 |
| Original ten-move rule | Every 10 | 150 | 138 | 150 | 438 | 49.01 |
| New timing | Every 10 | 150 | 145 | 150 | 445 | 56.33 |
| New timing and penalty | Every 10 | 150 | 147 | 150 | 447 | 55.45 |
| Original ten-move rule | Reference | 150 | 140 | 150 | 440 | 49.01 |
| **New timing** | **Reference** | **150** | **145** | **150** | **445** | **56.35** |
| New timing and penalty | Reference | 150 | 148 | 150 | 448 | 55.44 |
| H-JEPA | Reference | 82 | 66 | 140 | 288 | 82.94 |
| LeWM in H-JEPA | Reference | 38 | 61 | 64 | 163 | 84.92 |

¹ Mean executed commands through first success, charging 90 for failure. Each controller uses a different amount of compute. See [parameter counts and timings](../../performance/README.md). The comparison uses the same task file, action deadlines and native simulator score. The reference rows come from [our previous runs of the released solvers](../../hjepa/README.md) with checkpoint and planner seed pairs 42, 43 and 44. Fiber fits use 0, 42 and 3072. No conclusion about the architecture alone follows from different training, inference and simulator initialization. Ant requires eight action coordinates. It remains outside this shared policy.

Why take longer? The [new clock](intervals.md) aims to complete its first long attempt after 60 commands and its retry after 90. By command 50 only 20 of 150 public pushes had succeeded, against 129 with the old schedule. By 60 the new clock had reached 140. The extra final image recovered two more attempts under the old clock, none under the new one alone and one with both changes.

## Reproducibility checks

The [earlier five-move run](../transfer/public.md) on A100 reached 148/150 on PushT. This RTX PRO 6000 repeat reached 146. Fit 0 on case 30 and fit 3072 on case 45 lost late successes. Their first five control vectors differed by less than 0.000001 per coordinate. The strict ten-move total repeated at 138/150, with one gain and one loss. The public images have informed development and their PushT windows come from 21 source episodes. These small changes make a one- or two-attempt lead hard to interpret.

For each ten-move policy, compare actions before the extra final update in **1,350 paired attempts**. An initial byte-equality check flagged [one prefix](public-prefix.json) in Cube, fit 42, case 45. Fifty scalar values differed by at most 0.0000162. Both runs finished on move 20. The analysis records all deviations and separately checks that all first hits through the shared prefix agree. No timing or score changed to resolve the flag.

## Effect of the simulator reset

On the released PushT task, the planner starts with the stored first frame. The simulator resets to a random scene, installs the recorded state, advances physics once and sets the actual goal. Changing the preliminary seed changed the initial state on 9 to 18 of 50 cases in four alternative draws. This differs from the [independent cases](protocol.md), where both simulators start from the same stationary pose and reproduce every shared solution.

In a [fixed-action sensitivity check](reset.json), each of the 1,200 public pushes above was replayed six times. The initial reset reproduced all 1,157 successes. With different preliminary seeds, **1,121 to 1,142** traces still succeeded. Using a direct reset gave 1,144. The archived commands stop at the original hit or move 90, so the policy cannot recover after a perturbation. These numbers describe the sensitivity of the recorded trajectories. They are not additional closed-loop grades.

## When the controller can react

We also let each controller see new images during execution under the six start conditions. The first column uses the original seed. The next four use different preliminary seeds. Direct supplies the archived pose during reset. The last column counts fit and goal pairs solved on **every** reset. All columns share the same original 150 fit and goal pairs.

| Controller | Original | 8182623 | 1849 | 375171 | 11193475 | Direct | All six |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unified | 146 | 147 | 148 | 147 | 145 | 147 | 142 |
| Boundary cost | 148 | 149 | 149 | 148 | 149 | 149 | 146 |
| Rolling | 138 | 136 | 133 | 135 | 133 | 134 | 131 |
| Late | 145 | 145 | 145 | 144 | 145 | 147 | 142 |
| Late with cost | 147 | 146 | 146 | 143 | 145 | 146 | 142 |
| Rolling with last look | 140 | 136 | 135 | 136 | 134 | 136 | 131 |
| Late with last look | 145 | 144 | 144 | 143 | 144 | 147 | 142 |
| Late, cost and last look | 148 | 147 | 147 | 144 | 147 | 147 | 144 |

With the original seed, all 1,200 first-hit times reproduced exactly. With the five-move boundary cost, each of the 150 pairs was solved at least once and 146 were solved every time. This gives a more useful picture of repeatability than treating all 7,200 attempts as independent. The first observation is the public image. Subsequent images come from the running simulator.

[All repeats](repeat.csv) · [Paired outcomes](repeat.json) · [Requests and replay receipts](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-resets.zip) · [Replan on each reset](../../../experiments/shared/turn_repeat.py)

## Reproduce

Fetch `unified-clock` and the [two solver archives](../../artifacts/README.md) from the release. From the project root, `python -m experiments.shared.ticks` checks the reference horizons. Run `python -m experiments.shared.turn_public_report --raw results/shared/turn-public` to verify action digests, replay receipts, identities and timing comparisons. With [the upstream simulator installed](../../hjepa/README.md), source `scripts/hjepa_env.sh` and run `python -m experiments.shared.turn_public --verify` for physical replay and `python -m experiments.shared.turn_reset` for the reset sensitivity check. A new evaluation requires the three Unified fits and a fresh output directory.
