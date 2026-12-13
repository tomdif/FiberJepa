# 25 commands on new shapes and cameras

**Fiber-JEPA Tempo solved 25,217 of 28,800 attempts (87.56%)** on 9,600 new starts. Contour solved 21,475 (74.57%). Tempo scored higher on all 240 outline and camera pairs. The difference was **+12.99 percentage points** with a simultaneous interval of **+11.91 to +14.11**. Both are specialized controllers tested in simulation.

[Watch any attempt offline, 105 MB](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-tempo.html) · [Protocol](protocol.md) · [Pre-run registration](https://github.com/tomdif/FiberJepa/blob/2b09c04/benchmarks/tempo/lock.json) · [All arm and fit results](summary.json) · [Every trial](outcomes.csv)

## What does success take?

An image shows a fingertip and a piece made of two joined rectangles on a board. Another image shows the desired pose. The controller estimates the board geometry from its visible edges, chooses a push, executes one command and looks again. It must put the center within 20 board units and orientation within 20° for ten consecutive observations. With 25 commands the last possible entry is move **16**. It never sees the simulator pose or success signal while planning.

Each new physical outline is paired with a new camera. Each pair has 40 starts. Each start is repeated with three fitted weight sets. We tested 20 systems at the strict limit (576,000 attempts) and four continuations up to 100 (115,200 more). The 691,200 attempts share the same 9,600 problems. Differences on a given pair can reflect both the shape and viewpoint.

| Selected system | By 25 | Rate | 95% interval |
| --- | ---: | ---: | ---: |
| Original aligned controller | 5,650 | 19.62% | 18.51–20.73% |
| Contour | 21,475 | 74.57% | 73.58–75.54% |
| Tempo without waypoints, clock or inverse proposals | 22,096 | 76.72% | 75.78–77.64% |
| Tempo with straightened fresh proposals | 22,784 | 79.11% | 78.32–79.89% |
| Tempo with smooth fresh proposals | 23,765 | 82.52% | 81.75–83.27% |
| Tempo with the pose-only motion fit | 25,215 | 87.55% | 86.86–88.24% |
| **Tempo** | **25,217** | **87.56%** | **86.86–88.25%** |

The three Tempo fits scored 8,409, 8,396 and 8,412 of 9,600. All three solved 8,235 of the starts. All three missed 1,052. Against Contour, Tempo recovered 3,835 individual failures and lost 93 earlier successes. The static approximation to carried motion in geometric proposals reached 25,220, three more than Tempo. That difference was inconclusive.

## What helped?

The factorial experiment keeps the predictor, images and count of 384 motion forecasts per decision fixed. The first three rows average each change over the four configurations of the other two switches. The other rows compare complete systems. Positive numbers favor enabling the change or using full Tempo.

| Comparison | Gain in percentage points | Simultaneous interval |
| --- | ---: | ---: |
| Estimate whether enough time remains | +4.29 | +3.86 to +4.73 |
| Use learned proposals for reaching the goal | +4.05 | +3.63 to +4.50 |
| Add waypoints and replan from predicted intermediate states | +1.67 | +1.43 to +1.92 |
| Tempo against smooth paths | +5.04 | +4.42 to +5.69 |
| Tempo against straightened paths | +8.45 | +7.68 to +9.22 |
| Tempo against pose-only motion training | +0.007 | −0.233 to +0.250 |

The data support the planning and timing changes. They provide little evidence that adding predicted embedding and clock targets to the motion fit helps the success rate. The pose-only control still uses the shared teacher pipeline and frozen proposal and clock models. Dropping that one loss cannot tell us how well a system trained without any joint embedding prediction would work.

Uncertainty comes from 100,000 paired bootstrap samples of the 240 whole shape and camera pairs. We used 95% intervals for rates and 1 − 0.05/21 for the 18 prespecified contrasts and three main effects. These intervals condition on the three fits. They do not measure the variability of training on entirely new data.

## Where did the time go?

Of 3,583 strict failures, 2,475 arrived too late, 1,091 never entered tolerance and 17 entered in time but broke the hold. A [travel diagnostic](../../experiments/tempo/travel.py) adds an estimated trip to the pushing side and the subsequent object displacement. It uses the larger axis distance on each leg. This post hoc proxy ignores rotation and obstructions.

| Estimated travel, board units | Strict successes | Rate |
| --- | ---: | ---: |
| Below 400 | 14,590 / 14,691 | 99.31% |
| 400 to below 500 | 6,663 / 6,930 | 96.15% |
| 500 to below 600 | 3,586 / 4,671 | 76.77% |
| 600 to below 650 | 350 / 1,296 | 27.01% |
| 650 and above | 28 / 1,212 | 2.31% |

The estimates help locate difficult starts. Long travel does not prove a puzzle is impossible. The [test](../../tests/test_tempo_transfer.py) recomputes these bins from public cases and scores.

## What if the robot gets more time?

Counts below use the same 28,800 attempts per controller. Each column is a deadline on the same continuation.

| Controller | 25 | 30 | 40 | 50 | 75 | 100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Contour Resume | 21,475 | 23,082 | 24,322 | 27,202 | 28,541 | 28,690 |
| Tempo Resume | 25,217 | 27,438 | 28,299 | 28,764 | 28,791 | 28,792 |
| Renew | 25,199 | 28,170 | 28,782 | 28,790 | 28,795 | 28,795 |
| Recovery | 25,199 | 28,170 | 28,782 | 28,790 | 28,799 | 28,799 |

Resume keeps the entire strict trajectory. Renew resets the planning horizon after command 16. Recovery also enables a hand-written maneuver near two edges. These last two controllers can disrupt an ongoing hold. Their 25-command numbers are separate from the strict Tempo score.

**The one remaining Recovery failure** is pair 180, task 34, fit 42 (zero-based). The piece wedged at the top left. The escape routine took over for 53 commands. Across 100 moves the center stayed at least 88.5 units from the goal and the orientation stayed more than 162° away. The same simulation and grading procedure applies to this failure. [Fit 42 trajectories](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-runs-42.zip)

## Verification and data

[Source inputs](inputs.csv) · [Sensors](sensors.csv) · [Batch receipts](receipts.csv) · [Runtime](runtime.json) · [Model weights](../artifacts/tempo-models.json) · [Fit 0](../artifacts/tempo-runs-0.json) · [Fit 42](../artifacts/tempo-runs-42.json) · [Fit 3072](../artifacts/tempo-runs-3072.json)

A fresh process replayed every command from all 17,280 batches in the simulator. All **691,200 attempts** passed the physical state checks. The [replay program](../../experiments/tempo/run.py) also verifies the continuation prefixes, shared input streams and complete trial grid.

After all scores had been collected, a geometry diagnostic tried to reshape 240 pairs using the 60-pair size of the earlier Contour study. The [reporting fix](../../experiments/contour/analyze.py) checks the dimensions against the actual panel. We regraded the traces and checked both studies. No task, action, grade, model or registered program changed. A separate [working tree incident and rerun](recheck.md) affected a file outside this study's dependencies.

```bash
python -m experiments.tempo.analyze
python tools/artifacts.py fetch tempo-runs-0 tempo-runs-42 tempo-runs-3072
python -m experiments.tempo.analyze --traces results/tempo
```

For a fresh simulator replay, use the [environment and model setup](protocol.md) and run `python -m experiments.tempo.run replay`. The comparison is within the same project. It does not rank external JEPA models on a common leaderboard.
