# What else helped on the development starts?

The [Tempo study plan](../protocol.md) was already public when we tried these ideas. We worked on two previously inspected development draws, kept the 25-command success rule, and left the registered controllers and study unchanged. The tables include **30 runs and 33,280 attempts**. We evaluated all 28 variants on one draw and two promising ones on the second. Repeating a task with a different planner adds no new starting condition.

[All runs](runs.csv) · [All first entries and completed holds](cases.csv) · [Case totals](summary.json) · [Controllers](../../../experiments/tempo/further.py) · [CPU audit](../../../experiments/tempo/followup.py) · [Trajectories and four practice models](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-followup.zip)

| Change from Tempo fit 0 | First draw, out of 1,120 | Won / lost vs Tempo | Second draw, out of 960 |
| --- | ---: | ---: | ---: |
| Original Tempo | 988 | — | 845 |
| Later practice for the action and time networks | 994 | 12 / 6 | 843 |
| Penalize low on-time probability using a new arrival distribution | 992 | 13 / 9 | 844 |
| Combine both time estimates | 988 | 8 / 8 | — |
| Aim inside the near edge of the target zone | 987 | 7 / 8 | — |
| Learn paths to nearby acceptable goals | 985 | 9 / 12 | — |
| Refine candidates with score gradients | 985 | 6 / 9 | — |
| Three independent searches, triple the forecasts | 983 | 6 / 11 | — |
| Six rounds of refinement, triple the forecasts | 981 | 6 / 13 | — |

The small gains on the first draw failed to repeat on the second. We retained the original system. Across the first draw, at least one of the 28 alternatives solved 24 of Tempo's 132 misses. A chooser that already knew every outcome could therefore reach **1,012 / 1,120 (90.36%)** among these policies. This only bounds what such a chooser could achieve by choosing a single complete run per puzzle. It says nothing definitive about the feasibility of the remaining starts. The [separate simulator-assisted repair study](../development/README.md) changes individual commands and uses hidden states.

## What the experiments change

- **Practice.** `relay` uses the later, independent `sprint`, `round3` and `stretch` practice sets for both time and inverse networks. The two partial replacements and the three mixtures isolate how each learned proposal or score changes the run.
- **First contact.** [Intercept](../../../experiments/tempo/intercept.py) constructs strokes that try to begin a useful turn immediately. It ranks possible rim contacts geometrically before the normal neural forecasts. `near` moves only the proposal’s aim point. All final proposals are scored against the unshifted goal.
- **Refinement.** [Frontier](../../../experiments/tempo/refine.py) changes timing before predicted contact. The two `slope` arms also take one reverse derivative through 192 candidates. `wide`, `deep`, `repeat` and `hybrid` increase the motion forecast count from 384 to 1,152 per command. Equal forecast count alone does not give equal latency.
- **Arrival.** A [mixture of logistic curves](../../../experiments/tempo/arrival.py) predicts the distribution of entry time relative to an estimate of free travel. Each curve is nondecreasing. Training uses the observed first entry, or the probability of still being outside at the last observed tick if a recording ends first. `risk_read` uses the negative log probability of arriving on time, with a small floor. `priority` applies the same change to the original clock.
- **Tolerance.** A [new inverse flow](../../../experiments/tempo/margins.py) learns a total impulse and a family of ways to spend it. Its training pairs include alternate goals within 7.65 image units and 0.31 radians of poses measured during practice. It learns the first time the alternate goal was visibly reached. Bounded command redistribution preserves the requested impulse in the estimated free response. Contact can change the actual endpoint. The 25-command grader always uses the original task. No graded trajectory is used for fitting.

All runs here use fit 0. We changed the command proposals or rankings repeatedly on these tasks. The selector effect and multiple comparisons make the individual differences exploratory. Some variants also consume different random draws. A dash means that comparison was not run.

## Reproduce

Recheck the compact table or fetch and regrade all 832 new trajectory files. The original fit 0 scores come from the earlier development archive.

```bash
python -m experiments.tempo.followup
python tools/artifacts.py fetch tempo-development tempo-followup
python -m experiments.tempo.followup --root results
```

To run a new configuration, use the [Linux simulation environment](../README.md#run-the-comparison) and a checkout with an empty `results/tempo-next` directory. The example compares two policies using the original controller weights plus the new practice models. To train the four follow-up networks, use a separate directory without the downloaded `models/relay` files.

```bash
python tools/artifacts.py fetch tempo-models
python -m experiments.tempo.further relay risk_read --draw 33460029
```

```bash
python tools/artifacts.py fetch tempo-practice tempo-additional
python -m experiments.tempo.learn time --steps 11500 --shards sprint round3 stretch --out models/relay
python -m experiments.tempo.learn inverse --steps 25000 --shards sprint round3 stretch --out models/relay
python -m experiments.tempo.arrival
python -m experiments.tempo.margins
```
