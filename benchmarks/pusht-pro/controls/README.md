# Which parts of the controller help?

All five systems eventually solved the same **500 development tasks** for each of three fits. A 300-command budget conceals differences in how quickly they finish. We therefore compare execution cost and the number of tasks finished at earlier deadlines.

| Initial action proposal or training control | By 25 | By 30 | By 50 | By 300 | Mean commands |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full model with contact paths | 780 | 1,245 | 1,496 | 1,500 | 26.26 |
| Contact paths with a static gain | 762 | 1,239 | 1,497 | 1,500 | 26.31 |
| Independent uniform commands | 427 | 1,030 | 1,464 | 1,500 | 29.66 |
| Smooth random commands | 488 | 1,079 | 1,460 | 1,500 | 29.20 |
| Full planner, no direct embedding agreement in training | 764 | 1,255 | 1,497 | 1,500 | 26.20 |

## Interpretation

**A good initial path matters.** The full planner finished 52.0% of attempts by command 25. Smooth proposals finished 32.5% by that point. Compared with smooth commands, contact paths saved 2.94 commands on average, with a paired 95% interval from 2.41 to 3.53. Uniform proposals cost 3.40 extra commands on average, with an interval from 2.94 to 3.88.

**A simpler conversion from paths to commands nearly matched the full planner.** The mean saving over a static gain was 0.05 commands, with an interval from −0.17 to 0.28. Both variants still use the learned response inside the forward dynamics. This experiment isolates the conversion used for the initial proposal.

**The embedding result is inconclusive.** The full model took 0.06 more commands on average than the separately trained model without direct embedding agreement. The interval for commands saved spans −0.25 to 0.13. Both have a shared encoder, explicit motion targets and the variance floor. We have no evidence here that the direct embedding term is required.

## Controls

Each policy sees the current and goal images. Each plans for 14 steps and evaluates 192 candidates in each of two iterations. The [proposal variants](../../../experiments/pro_policy.py) replace the first 144 approach trajectories. They share the 48 warm starts, action bounds, contact model, scoring, refinement and recovery logic. Holding the per-call evaluation count fixed leaves the total cost free to change when one approach needs more commands.

- **Static** uses the inverse sum of the three response taps for each segment. It ignores command history in that conversion.
- **Uniform** samples the two axes independently from −1 to 1 at every step.
- **Smooth** draws a translation and six cosine coefficients per axis without using the target geometry.
- **No direct embedding agreement** retrains each seed with the direct matching coefficient set to zero and the same architecture and schedule. This arm uses the original full planner.

The first full seed-0 development run with trimming passed only the detector radius and trace destination. A [regression test](../../../tests/test_ablations.py) verifies its policy defaults against the [registry](../lock.json). Each other arm uses explicit options. For portability, machine-specific interpreter paths in control receipts are recorded as `python`.

## Uncertainty and audit

We paired results by task index on development set `a59d7b7b2901`. For each comparison we averaged the three paired fit differences within task, then drew 20,000 bootstrap samples of 500 whole tasks using PCG64 seed 41317. Intervals are the 2.5th and 97.5th percentiles. No sample breaks apart the three fitted models on a given task. The inference is conditional on these fits. Deadlines are descriptive and the intervals have no multiple-comparison adjustment.

Each unsuccessful trial costs 300 commands. Positive values in [the summary](summary.json) indicate an advantage for the original model, measured in commands saved or percentage points of success. Task retirements change how random draws are assigned in a batch. These runs are development comparisons in one environment. They do not provide an independent replication.

```bash
python tools/check_ablations.py
```

The checker reads [the original full runs](../dev), [control receipts and outcomes](dev) and the frozen configuration. It recomputes the intervals from all 7,500 recorded task outcomes. See [the reproduction guide](../../../docs/push-t-pro.md) for instructions to run the models.
