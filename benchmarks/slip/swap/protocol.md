# Does memory transfer a contact property or only the path?

[CALIPER](https://arxiv.org/abs/2609.08250) compares calibration histories. [IMPLY](https://arxiv.org/abs/2609.12441) asks whether forecasts correspond to the same calibrated object. We borrow the first paper’s swap logic and the second paper’s concern with physical consistency. This is an independent check of a one-parameter intervention in the [Fiber friction experiment](../design.md).

This is an **exploratory analysis** on the same [forecast check](../forecast.md) groups we used previously. A CPU smoke test verified one group on one visual fit. We specified these comparisons before scoring the new interventions across groups. There is no new fitting or pilot policy selection. No result here measures the chance of reaching a goal.

## Intervention

Use the 64 withheld practice groups 960–1023. Each has a distinct outline and camera, 24 starting puzzles and eight recorded sequences per puzzle. Each sequence was replayed identically at five settings of the same contact coefficient. This changes friction at the finger and walls, with no direct visual indication of which coefficient is active. The coefficient remains constant over an episode. The training commands originated at the nominal grip.

For each of the 61,440 replays, compute the memory of the first 12 visible transitions from measured poses and issued actions. Use the *recipient’s own* measured image-derived state at 12, including its velocity estimate. Hold both this state and the next nine commands fixed. Change only the 16-value memory, keeping the substitute fixed throughout the forecast. Take no action in the simulator in response to these predictions.

| History donor | What it can test |
|---|---|
| Same recorded sequence from the same start | Original memory at matching grip. At a different grip the same commands encountered a different contact history |
| Another sequence from the same start | Rotate the eight plan indices by four. The commanded paths can differ while the reset and view match |
| Different starting puzzle | Rotate the 24 starts by twelve, keeping the same plan index. The shape, camera, grip category and rollout rule can match despite a different interaction |
| Zero memory | Forget everything except the measured state and its motion estimate |

For each of the first three donors test the matching grip and all four nonmatching grips with equal weight. A donor assignment uses each source history exactly once at each cyclic shift. This is 16 memory conditions per replay. Some histories may contain no informative contact. Keep them all. Substituting an inconsistent history can create a combination rarely seen in training. The result can reveal use of a physical cue without establishing that the network estimates friction explicitly or that it can adapt to an abrupt change within a rollout.

## Outcomes

Use the frozen Tempo motion model plus each of the three existing fits of visual, normal impulse, shear, motion and coefficient-supervised corrections. The memory-free static fit has no history input at deployment. The outcome is the norm combining center error in board units and 24.5 times the wrapped angular error in radians, as in the original study. Lower is better. Evaluate after one and nine further actions.

At nine actions report nonmatching minus matching error for the **original sequence** and for the **different start** with both the visual and shear fits. Those four contrasts ask if correct evidence helps and if it transfers. Use 98.75% two-sided percentile intervals (Bonferroni over four), resampling 64 whole groups 50,000 times with PCG64 seed 7265127. Average over paths, coefficients, fits and starts within each group. Other comparisons use descriptive 95% intervals. Compare same-grip donors to zero memory to check for damage caused by unrelated donor content. Analyze all groups regardless of direction.

[Memory substitutions](../../../experiments/slip/swap.py) · [Analysis](../../../experiments/slip/swap_report.py)
