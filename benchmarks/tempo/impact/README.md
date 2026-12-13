# Can predicting the first useful touch buy time?

**A small change on familiar starts.** On 2,080 development attempts, using contact proposals for long approaches finished 1,838 by move 25, compared with 1,833 for Tempo. Seventeen successes were new and twelve went away. The gain of 0.24 percentage points is too small to recommend the extra model based on this study. By move 30, the same variant trailed by five.

[Model](../../../experiments/tempo/impact.py) · [Training](../../../experiments/tempo/contact_fit.py) · [Conditions](../../../experiments/tempo/impact_trial.py) · [Every case](cases.csv) · [Counts](summary.json) · [Checkpoint and all 10,720 trajectories](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-impact.zip)

## Why try this?

The same push can require a short or long run-up. A generator that predicts the next 14 commands directly has to put the decisive touch in a different slot depending on where the finger starts. We trained a second generator to predict the location of the finger just before the first visible object motion, the delay relative to a direct approach, a bend in the path, the preceding command, a duration and ten commands beginning with the push. The duration is an auxiliary training target. A learned actuator response converts the approach into bounded commands. The controller replans after each image, so the predicted contact point acts as an adjustable subgoal.

A change of more than 0.95 image pixels in position or 0.048 in the two-component orientation vector marks motion in the training images. This is a proxy for contact. No collision sensor or simulator state goes into the policy. Training used the six released [practice sets](../README.md#train-from-practice), 218,880 training episodes in total. Of 3,037,912 eligible training prefixes, 2,356,539 retained the requested goal. The rest used a later visible state as the goal. The 694,812-parameter proposal generator used 26,000 updates with batch size 2,048, fit 0.

## Results

Every row uses the same image pipeline, learned predictor, scorer and 384 scored paths per decision. Conditional variants compute proposals from both networks before choosing which ones to score, so this is **not** a latency match. All policies wait through command 25 before extending the horizon. The reference in the table is the direct rerun of Tempo with this same continuation. The separate `curve_vs_recovery` field in the JSON uses [earlier Recovery](../pacing/README.md), which extends at 16.

| Draw | Policy | By 25 | Gained / lost vs Tempo | By 30 | By 40 |
| --- | --- | ---: | ---: | ---: | ---: |
| 572923, 1,120 starts | Tempo | 988 | 0 / 0 | 1,061 | 1,097 |
| | All proposals including later branches | 983 | 7 / 12 | 1,068 | 1,099 |
| | Half of initial proposals | 989 | 11 / 10 | 1,063 | 1,095 |
| | Half when far from the outline | 985 | 9 / 12 | 1,065 | 1,103 |
| | Half when ahead of the object and away | 984 | 7 / 11 | 1,065 | 1,102 |
| | Half on long approaches | 990 | 9 / 7 | 1,066 | 1,102 |
| | Half with shorter predicted transit | 985 | 12 / 15 | 1,062 | 1,098 |
| 33460029, 960 starts | Tempo | 845 | 0 / 0 | 918 | 949 |
| | Half of initial proposals | 844 | 5 / 6 | 907 | 942 |
| | Half on long approaches | 848 | 8 / 5 | 908 | 942 |

“Long” requires an estimated fingertip gap above 16 pixels and a maximum-axis transit above 79 pixels to a point 22 pixels behind the object center along the goal direction, after allowing for momentum. It changed the first 16 commands on 1,286 starts. None of the variants solved a start in the highest [estimated travel](../development/README.md) band of 650 or more board units. This is a heuristic band, with no proof of infeasibility.

We chose the extra variants after inspecting earlier results and ran only two challengers on the second draw. Both draws were already used for development. This is outside the [registered comparison](../protocol.md).

## Verify

```bash
python -m experiments.tempo.extra_report impact
python tools/artifacts.py fetch tempo-development tempo-pace tempo-impact
python -m experiments.tempo.extra_report impact --root results
```

For full state replay, use the [simulation environment](../README.md#run-the-comparison). Remove `--verify-only` and set a fresh `--directory` to run the policies again with the released Tempo and Impact checkpoints.

```bash
python -m experiments.tempo.impact_trial --draw 572923 --verify-only tempo impact mix far ahead long fast
python -m experiments.tempo.impact_trial --draw 33460029 --verify-only tempo mix long
```

To retrain, fetch `tempo-practice` in a clean checkout and run `python -m experiments.tempo.contact_fit`. The released checkpoint contains counts by shard, hashes of the six practice manifests and validation losses. Training on another device may change numerical results.
