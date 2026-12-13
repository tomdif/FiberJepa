# Is a plan still good if our measurements are slightly wrong?

The [public replays](../turn_return/public.md) lost successes after small changes in initialization. The first 25 moves of the [ten-command controller](../interval/README.md) also rarely finished an attempt. Here we ask whether one change to the search can improve reliability at both image rates. This is new development. The [independent comparison](../turn_return/protocol.md) is frozen and running, with policy grades still sealed.

## Keep the search budget

Leave the weights and first 513 forecasts unchanged. The initial 129 paths and three rounds of 128 refinements produce a shortlist of 16 actual trajectories. The usual final round spends its last 128 evaluations searching for still better paths. Instead, predict each finalist eight more times from slightly different internal estimates. Favor paths that work across these variations. The model executes the unmodified chosen actions. The total remains 641. Global encoder outputs and target measurements stay fixed.

Vary the estimated center and orientation of the region moved through contact, and the fitted mapping from actions to image movement. All eight combinations of three signs change the two center coordinates and rotation. For each axis the product of its sign and the angular sign controls the response change. These five columns have zero mean and are pairwise orthogonal. The hypotheses need not have the true distribution of sensor errors.

Use all [12 fixed settings](../../../fiber/uncertainty.py) at both image rates, including two full-search controls (`plain` and `visible`) and one with repeated identical predictions (`nominal`). All but `plain` use the camera-boundary penalty selected in the [earlier practice study](../turn_return/design.md). The score is the weighted mean of nominal and perturbed costs. One setting includes the maximum perturbed cost. The policy receives no simulator variables or goal type.

## Account for command cost

For five moves between observations, keep the original Unified clock. For ten moves, use the earlier `long25` practice clock. It aims to arrive after 25 moves, executes five zeros if necessary, then allots 60 commands for another attempt. In the earlier screen its 90-command result on the generated practice cases matched `late` at 687/768, with 473 successes by 25 compared with eight. Its other deadline results were weaker. This is a development choice, not a revision to the prior comparison.

Use every archived practice episode (128), every generated practice case (256) and fits 0, 42 and 3072. Run on CPU with two threads per process and batch size 16. Validate each of the 27,648 trials by a separate simulator replay. No training or selection uses a case from the independent comparison.

Use one winner across both camera rates. Give both practice sources equal weight by counting archive trials twice. Score each attempt with four points for reaching the target by 90 plus one point each for success by 25 and by 50. Break ties by fewer commands including 90 for misses, then by name. Keep the unmodified search if it wins. All results are exploratory and any improvement needs new cases.
