# Independent evaluation of large turns and returns

A policy can finish with the fingertip close to the target even if the object hardly moved. We want to know whether predicting the full motion of a push helps place the object before the arm comes back. This is a custom stress test in the standard PushT simulator. It cannot rank all JEPAs or establish physical robot performance.

## Freeze before evaluation

Use all [1,024 cases](independent.jsonl) selected by the [generation rules](design.md), with 256 in each group. Each has a checkable solution within 75 commands. The actual grade is the first native success by **90 applied commands**. The Euclidean distance over the four joint position coordinates must be below 20 board units and the circular angle error below 20°. Both conditions must hold at the same instant. Charge 90 commands for failure in effort summaries. Report 25, 50, 60, 75, 80 and 85 descriptively. A group name, goal coordinates, solution path and simulator state never enter Fiber's planning interface.

The [five-command screen](placement.csv) chose `wide`. The [ten-command screen](spans.csv) chose `late` under the [second clock design](intervals.md). Do not retune those choices, change a path budget, fit parameters on these cases, or substitute an alternate result if a comparison fails. Hash the inputs, selection tables, code, weight manifests and analysis in [the lock](lock.json) before running any policy on these images. Public repeats are separate.

### Decision rules

All fits use the [same model and training as the transfer study](../transfer/protocol.md). Evaluate fits 0, 42 and 3072 once per pair. A fit is a single weight file across tasks. No task-specific rule, learned parameter update or task ID is added by either intervention. Use a batch of 16 and start without previous actions. Fiber uses 641 proposals apart from the previous Shared policy, which has 225.

| Label | What changes |
| --- | --- |
| `unified` | Existing five-command Unified |
| `wide` | Same proposal bank, score and clock, plus ten times the squared maximum predicted fingertip excursion beyond 0.95 in normalized coordinates divided by the squared estimated scale |
| `geometric` | Replace the 64 learned proposals with the original geometric slots |
| `short` | Keep the proposal predictor and repeat a 25-move plan instead of the longer retry |
| `shared` | Previous 3,008,653-parameter controller |
| `rolling` | Existing ten-command policy, with horizons of 5, 5, 3, 4, 2, 4, 2, 4 and 2 five-command blocks |
| `late` | Replace horizons with 5, 5, 5, 5, 4, 2, 5, 4 and 2, timing nominal completions at 60 and 90 |
| `retained` | Use the `late` clock with the previous actual representation in place of the predicted midpoint |
| `both` | Add the `wide` penalty to `late` |
| `rolling_final`, `late_final`, `both_final` | Use the named ten-command policy with the released solvers' final look. After 80 commands, act for five, then plan again on the image at 85. No other midpoint image is read by the policy. |
| `e5` | Released INTACT E5 Direct with the five-move feedback adapter, repeating 5, 4, 3, 2 and 1 blocks |
| `e5_ten` | Same E5 weights with ten-move feedback and the `late` horizons |
| `e5_direct` | Same actor with its original 25-command interval and five-block horizon, truncating execution to the time limit |

The 15 rows including the three final-look variants give **46,080 attempts**. Save all executed actions up to first success or 90, and replay every one with policy code absent from the replay loop. Preserve commands outside the nominal range from reference policies, measure how often that happens and require every Fiber control to respect the bound. Use the complete ledger before inspecting any result. A partial run can resume at file boundaries with hash and replay checks.

## Independent reference runs

Use the first 64 accepted cases of each group, interleaved in the order translate, turn, translate with return, turn with return. This balanced subset is fixed before observing outcomes. Use the [released solvers](../../../scripts/reference_h.py), PushT H-JEPA L2 and the flat LeWM baseline from the H-JEPA release. Run all three checkpoint and planner seed pairs, 42, 43 and 44, with upstream chunk size one and its default per-index RNG offset. This gives **1,536 additional attempts** on 256 starts. Use exactly the corresponding Fiber rows from the first stage. All 12 comparisons below remain fixed regardless of the first stage's results.

Feed the same RGB endpoints to the reference evaluator, with zero initial action history. Pass the two exact poses for reset and goal evaluation as the simulator expects. Its native task adapter populates state and proprioception fields. Leave the network, normalization, objective, optimizer, search, shortening horizons, 90-move time limit and termination function intact. Record and verify the actual decisions after 0, 10, 20, 30, 40, 50, 60, 70, 80 and 85 commands. Store all 90 commands even when an episode succeeds earlier, matching the upstream loop. Report the same first-hit criterion and count command bounds through that hit. Fully replay every reference tape with the same numeric dtype. Different training, data, search optimizers, precision and hardware prevent a causal comparison of architectures.

**Reset correction before testing.** On practice cases 0 and 192 we tested the reference instrumentation and converted NumPy simulator seeds to Python integers. The [witness check](upstream.json) then found that a random initialization followed by the default state setter disagreed with the intended start state or image on 54 of the 256 reference cases. Use the [same explicit reset](../../../experiments/shared/turn_reference.py) as for the [native runs](native.json). Supply the intended pose for both initial and temporary goal values during reset and retain the upstream goal setter. The second state setter is redundant and would advance physics. Both practice pilots were repeated after correction. With this setup the two installations replay all 256 shared solutions with matching endpoint images, final states within 1e-8 and identical first hits. No model evaluated an independent case during this audit.

The original reference scripts print success rates. During evaluation inspect only counts, health and error messages. Summarize the full first stage after physical verification without waiting for reference runs. Then report the solver comparisons after all six full solver files verify. If an infrastructure error requires a change, preserve the original registration and publish the deviation.

## Twelve primary tests

Subtract the second success rate from the first at command 90. Report both signs. A gain requires the adjusted lower bound to exceed zero. A negative upper bound indicates a loss.

| Full panel | Question |
| --- | --- |
| `wide` vs `unified` | Does staying in frame help? |
| `late` vs `rolling` | Does timing a finish to the next frame help? |
| `both` vs `late` | Does the penalty also help at the slower image rate? |
| `late` vs `retained` | Is midpoint prediction useful at this rate? |
| `unified` vs `shared` | Does the new policy improve over the previous one? |
| `unified` vs `geometric` | Is the learned proposal contribution positive with equal candidate counts? |
| `unified` vs `short` | Is the long retry useful? |
| `unified` vs `e5` | How does it compare to Direct at the same five-move interval? |
| `late` vs `e5_ten` | How does it compare at the same ten-move interval? |
| `late` vs `unified` | What is the gap between the two camera rates? |

On the reference subset compare **`late_final` vs H-JEPA L2** and **`late_final` vs LeWM**, in that order. The combination with the boundary penalty is descriptive. Also run 3,600 descriptive regressions on familiar public goals using the eight public rules in [the implementation](../../../experiments/shared/turn_methods.py). Use deadlines 30, 90 and 210 for Cube, PushT and FourRoom. Compare decisions under five moves, ten moves and the [observed reference schedules](../interval/decisions.json).

## Uncertainty

Average over all three fitted results per start, then over starts in each equally weighted group. Sample entire cases with replacement within each group 100,000 times. The paired unit retains all three fits for both policies. There is no individual seed correspondence between Fiber and the H-JEPA release. Compute the distribution via the seven possible differences in counts per case from −3 to 3. Draw multinomial counts within groups with NumPy PCG64 seed 173014215 in the contrast order above. Use linear percentile interpolation, reporting both 95% intervals and two-sided intervals at 1 − 0.05/12 (99.5833%). This Bonferroni family covers both stages. Inference is conditional on the fitted weights, the simulation and this goal generator. Group breakdowns, speed, public regressions and other times are descriptive. A tied result cannot establish equivalence.
