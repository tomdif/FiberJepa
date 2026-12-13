# When should the robot give itself more time?

For 25 commands, the controller has to enter the target by command 16. If the robot is still far from contact, is it worth accepting a longer route to avoid a bad push? We varied the intended arrival time while keeping the images, fitted model, feedback, 384 candidate sequences per decision and ten-frame hold rule fixed. Each run continues to command 40. The same track is graded at every checkpoint.

[All 23,360 development attempts](attempts.csv) · [Counts, gains and losses](pacing.json) · [Timing rules](../../../experiments/tempo/pacing.py) · [Per-image decision](../../../experiments/tempo/fallback.py) · [Commands, measurements and poses](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-pace.zip)

## What changes when the deadline moves?

These are **2,080 familiar development starts**, 52 shape and camera pairs of 40, with fit 0. The first 1,120 had 14 policies, the second 960 had eight. The table combines the policies run on both. The final column compares each policy with Recovery on each start at command 30.

| Timing rule | By 25 | By 27 | By 30 | By 40 | Gained / lost at 30 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recovery | 1,831 | 1,943 | 2,035 | 2,078 | — |
| Aim for entry by 21 from the start | 1,788 | 1,960 | 2,053 | 2,078 | 22 / 4 |
| Allow five more if the estimate falls below 3% | 1,829 | 1,960 | 2,052 | 2,077 | 20 / 3 |
| Below 15% | 1,818 | 1,961 | 2,053 | 2,077 | 21 / 3 |
| Below 45% | 1,806 | 1,960 | 2,052 | 2,076 | 21 / 4 |
| Earliest horizon at 12% | 1,829 | 1,977 | 2,048 | 2,078 | 22 / 9 |
| Earliest horizon at 40% | 1,816 | 1,976 | 2,056 | 2,076 | 22 / 1 |
| Vectorized control | 1,831 | 1,943 | 2,035 | 2,078 | 0 / 0 |

The **3% rule** costs one early finish on each draw, while gaining 13 and four net finishes at 30. The **40% horizon** gains 14 and seven at 30, but costs nine and six at 25. By 40, neither beats Recovery. None of these timing variants improved the pooled strict score. We examined these starts repeatedly. The table guides development and carries no confirmatory inference.

### Implementation details

- `recovery16` starts with the same first 16 commands as the original Tempo under its 25-command budget. After that it resets the horizon to 14 moves on every replan. That change can alter the outcome of a hold by command 25. All runs in this study allow the same corner routine from command 17. The 40-command stop is an evaluation cutoff. The planner can look beyond it.
- `low`, `middle` and `high` query the existing learned time predictor on the **current** encoded observation. They set the target to 21 if the chance of getting there by 16 is below the indicated threshold or the early time has passed. The decision is recomputed on every frame.
- `fast` and `slide` use the earliest remaining horizon above their respective thresholds. Clamp that arrival between 16 and 21. All five rules return to a rolling 14-step target after 21. Probabilities are internal model estimates with no assumed calibration. The additional clock query is included in these methods.
- `control` checks batched scoring at the same nominal deadline. The first 16 actions agree exactly, and **all 2,080 first entries and holds agree** with Recovery. We found two trajectories with different later actions, draw 572923, pair 17, starts 37 and 38. After command 21 the control maps its reset value to 16, while Recovery asks for 14. The rollout horizon itself stays 14. The difference can affect the learned score at intermediate states. We retain the original files, timing convention and both controls.
- Six more policies on the first draw only vary a constant or minimum lookahead. In the CSV, `different_at` gives the first one-based command with any numerical difference from Recovery. −1 means no such command, or a missing event for the entry and hold columns.

## Reproduce

The compact table check runs on CPU. With the full records it checks hashes, compares the goal measurements and camera transforms, recomputes first entries and holds and finds the first differing action. GPU generation also replays every action through the physics solver and checks every saved state.

```bash
python -m experiments.tempo.pace_report
python tools/artifacts.py fetch tempo-pace
python -m experiments.tempo.pace_report --root results
```

With the [simulation environment](../README.md#run-the-comparison) and released models, use a new output directory for fresh trials. The reference pilot traces check the first 16 commands.

```bash
python tools/artifacts.py fetch tempo-models tempo-development
shared="recovery16 twentyone control low middle high slide fast"
python -m experiments.tempo.pacing --draw 572923 --directory results/new-pace $shared seventeen rolling four eight twelve rush
python -m experiments.tempo.pacing --draw 33460029 --directory results/new-pace $shared
```
