# Learn from the exit as well as the approach

[The first search](../candidates/README.md) often lacks a viable way to turn a region and then return. [The training images](../rare/README.md) contain only 16 or 17 reliable examples with those two features at the 25-command horizon. Generate new training trajectories by changing the speed and exit of existing demonstrations. The target is the image actually reached, including the effect of accidental contacts on the way out. No test episode, score, missed solution, object pose label or reward is a target.

## Sources

Use the same four restricted training caches and the earlier fitted visual measurements. For a common draw, use only the first fit's feature extractor and the eligible 15, 25, 40, 50, 60 and 75 command windows. Require a geometric mean reliability above 0.5 and a cosine of the estimated angular displacement below 0.9. Sample in proportion to the 1.5 power of one minus that cosine. The eligibility rule yielded examples **only in PushT**. This is extra simulation in a single domain. The larger policy still has one set of weights and receives no task ID.

The simulator adapter reads archived positions and velocities solely for initialization. Check source rows, episodes, exclusion sets and hashes against the prior fit. Retain raw poses and RGB locally. Publish [the selection hashes, counts and seed](draw.json). Reproduction requires the training archive and simulator. The independent evaluations remain separate.

## New commands and new observations

Use 131,072 draws with replacement from 63,176 distinct starting rows in 2,720 eligible training episodes. Resample each demonstration's cumulative commands in time. Vary the final horizon from 15 to 75. Reserve 20% to 47% of the duration for an exit. Aim for a zero command sum on 60% of tail proposals. On the others use a return fraction drawn from −0.2 to 1.3. Use a bow of up to five command units for four fifths of the exits. Clip new commands at the actuator limits, which may alter the sum. Retain every resulting pair. The full simulation uses 4,976,750 extra commands.

**Reset check.** A first pilot used the assertion from the stationary goal generator and stopped before storing any images. The simulator integrates one physics step when setting the pose. With a nonzero archived velocity the resulting observation moves. For training, use the actual initial rendering and the actual final rendering from the same rollout. Check repeated resets at the first sample in every batch. No historical frame replaces the new initial image.

## Candidate training comparison

Compare the original demonstration learner, one rebalanced toward large visual turns, and one using the additional trajectories. Keep the same network, initialization rule, batch size of 1,536, number of 18,000 updates, training lengths, objective, model selection by exponential moving average and original coefficient scaling. Keep a quarter of each batch per original domain. In the two variants replace half the eligible source's batch allocation at all horizons except ten. The rebalanced condition uses the original demonstrations and a bias toward large turns. The other condition substitutes simulated trajectories with observed RGB targets. The remaining batch entries keep the original sampling distribution.

Keep all other weights unchanged. Use the old, unmodified proposal learner as a control. Develop on the same practice goals at the same image rates before any new comparison. Report all conditions, including the extra simulation budget and any regressions. An improvement would support the complete data and learning intervention. It would not isolate the loss or prove that the extra trajectories help other domains.

## Practice decision

Use the [same two camera schedules, pose checks and 32 curves](../curves/README.md) for all three data conditions. Keep both the original control and all six new fits. Use all 384 practice cases, each of the two observation rates and each seed for 6,912 control attempts. The earlier screen gives us the complete expected control ledger. Regenerate it to check for drift. Reuse the same decision rule as the curve comparison, including the relative weights of success by 25, 50 and 90 and equal weight for each source. Report all three outcomes before selecting any candidate for separate evaluation. The control can win.
