# Should Fiber wait to see movement?

Waiting for visible motion tied the best learned rule on these development puzzles. Either approach solved **2,191 / 2,560** at changed grips (85.59%). Applying the full impulse-trained correction from the outset had solved 2,178. A gain of 13 is too small to establish improvement here.

[Experimental design](../design.md) · [Risk prediction](../../../experiments/slip/trust.py) · [Controller](../../../experiments/slip/trust_trial.py) · [All new attempts](attempts.csv) · [Paired summaries](summary.json) · [Two weights and 480 batches](https://github.com/tomdif/FiberJepa/releases/download/research-v1/slip-trust.zip)

We kept the [pilot](../pilot/README.md) puzzles, five grip settings, planning budget, fit 0 and ten-frame hold. We changed how strongly a correction can influence the predicted future at the start of a planning cycle. All eight references in the original pilot remain unchanged. We reused three of them in this analysis. The six additional rules account for 19,200 new attempts. None was added to the [registered grip comparison](../transfer/protocol.md).

## Decisions after movement

Before the memory has positive weight from measured motion, the new rules disable the correction. Each real transition contributes a movement-dependent weight. Estimates never update from a hypothetical future.

- `after` and `first` immediately switch to full strength once movement is detected.
- `hard` selects zero, half or full strength to minimize predicted four-step error.
- `soft` and `visual` take a weighted average of those strengths, with more weight on lower expected error. The softmax temperature is 0.035.
- `confident` increases linearly from zero to one as predicted error reduction for full strength increases from 0.005 to 0.070.

The risk predictors use the 16 memory coordinates and log of one plus total weight. To fit each predictor, we replayed the same commands from nine offsets at each of five grips. At each offset we compared the mean log of one plus the combined visual error over four steps for each strength. We center the three targets before regression. Of 2,211,840 overlapping windows, 1,459,399 had positive weight. We fit one network per type of memory for 6,000 updates, with no use of pilot trajectories.

## Paired results

The nominal column gives successes in 640 attempts at coefficient 0.3. The other columns pool four alternative grips. The reference is full strength for the corresponding model. We count wins and losses by matched start and grip. The 95% percentile intervals use 20,000 paired resamples of all 16 groups. These comparisons are exploratory.

| Memory | Rule | Nominal | Changed | Wins | Losses | Difference in points |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Both impulses | Full throughout | 566 | 2,178 | | | Reference |
| Both impulses | After movement | 564 | 2,191 | 52 | 39 | +0.51 [−0.35, 1.52] |
| Both impulses | Hard choice | 565 | 2,191 | 53 | 40 | +0.51 [−0.35, 1.48] |
| Both impulses | Soft choice | 565 | 2,187 | 47 | 38 | +0.35 [−0.43, 1.25] |
| Both impulses | Confidence | 564 | 2,188 | 49 | 39 | +0.39 [−0.47, 1.37] |
| Visual only | Full throughout | 563 | 2,175 | | | Reference |
| Visual only | After movement | 564 | 2,177 | 47 | 45 | +0.08 [−0.74, 0.78] |
| Visual only | Soft choice | 564 | 2,179 | 49 | 45 | +0.16 [−0.43, 0.66] |

The simplest switch and the hard choice both gave seven more groups with a higher score, seven with a lower score and two ties relative to full strength. A rule that predicts a smaller error for an individual movement need not lead to better decisions.

## Verify

```bash
python -m experiments.slip.trust_report
python tools/artifacts.py fetch slip-pilot slip-trust
python -m experiments.slip.trust_report --root results/slip --models models/grip-risk
python -m experiments.slip.trust_trial --verify-only after hard soft confident visual first
```

Use the [pilot prerequisites](../pilot/README.md#verify) for simulator replay. To recreate the estimates from practice, run `python -m experiments.slip.trust` with training data and fits in a fresh workspace, then run the last command without `--verify-only` in an empty trial directory.
