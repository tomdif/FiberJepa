# Standard visual control

The four environments come from [LeWorldModel](https://github.com/lucas-maes/le-wm). The experiments below use three different evaluation procedures. They have overlapping task families and different information budgets. Do not pool the scores.

[Parameter counts, sizes and measured latency](../performance/README.md#standard-visual-control) · [Raw timings](../latency/README.md)

**PushT split limitation.** The [reset audit](../shared/families.md) found 185 distinct episode beginnings. The longer training pool includes all 185. Every public and prospective PushT draw uses a different episode from training, with a familiar initial state.

## Shared public starts

Each task has three draws of 100 starts. One TwoRoom start repeats across draws, so there are 1,199 distinct starts. Fiber and INTACT each use three models trained with seeds 0, 42 and 3072. LeWM uses one released checkpoint per task. All systems have 50 commands and may replan after 25.

| Task | Fiber successes | Fiber within 25 | INTACT Direct E1 | LeWM |
| --- | ---: | ---: | ---: | ---: |
| TwoRoom | 900 / 900 | 900 | 881 / 900 | 250 / 300 |
| Reacher | 900 / 900 | 873 | 877 / 900 | 253 / 300 |
| Cube | 900 / 900 | 900 | 900 / 900 | 201 / 300 |
| PushT | 900 / 900 | 897 | 779 / 900 | 266 / 300 |
| **Total** | **3,600 / 3,600** | **3,570** | **3,437 / 3,600** | **970 / 1,200** |

These are **local reproductions** on a familiar public panel. The name `official` refers to [the sampling rule](../../fiber/data.py). No external organization certified these results. We examined failures on these tasks during development. Treat them as regression tests. Fiber uses task-specific structure. Some methods use substantially more inference-time search than others. Fiber and INTACT can see five prior actions, padded at the start of an episode. LeWM starts without those actions. See [the paired table](official.csv).

The INTACT column uses direct prediction with public single-task E1 weights. The [four-task E5 comparison](../shared/peer.md) uses a shared image encoder and different prediction and action networks per task. The paper reports other configurations and training seeds. Its guarded variants are separate methods. Compare these entries only with runs using the same protocol.

[Cube training controls](../cube/README.md) compare the same predictor before and after terminal corrections with two retrained variants. On 1,000 reserved source episodes the differences in command accuracy were easier to measure than the differences in task success.

## Native evaluator without initial history

[Stable WorldModel's evaluator](../../scripts/native.py) scored the same 50 sampled starts per task for both systems. Both start from a current image, a goal image and **no previous commands**. On the second call the models can use commands they executed. These are local runs on 200 starts, repeated over three Fiber fits and one LeWM checkpoint per task.

| Task | Fiber | LeWM |
| --- | ---: | ---: |
| TwoRoom | 150 / 150 | 43 / 50 |
| Reacher | 150 / 150 | 39 / 50 |
| Cube | 150 / 150 | 34 / 50 |
| PushT | 150 / 150 | 47 / 50 |
| **Total** | **600 / 600** | **163 / 200** |

The [native table](native.csv) removes the initial-history difference. Training, representations, domain knowledge and search still differ. Two native starts overlap the larger public panel. These are repeated simulation evaluations, not independent robot trials.

## Prospective PushT

We reserved one start in each of **1,607 source episodes** before comparing these three variants. We excluded all episodes from the two public panels and earlier development splits. The [sampler](../../fiber/push_panels.py) fixes the starts. Each row of [the table](prospective.csv) holds all three fits and all three variants for one source episode.

| Configuration | Within 25 | Within 50 | Episodes solved by every fit |
| --- | ---: | ---: | ---: |
| Bridge, path proposal with learned motion prediction | 4,804 | 4,816 / 4,821 | 1,605 |
| Covered, with contact verification and a search over invisible targets | 4,812 | 4,820 / 4,821 | 1,606 |
| Covered, with direct embedding agreement removed from the contact predictor | 4,812 | 4,819 / 4,821 | 1,606 |

The difference between Covered and Bridge is four successes from two episodes. The paired 95% episode bootstrap interval spans 0.000 to 0.207 percentage points. The one-success margin over the training control concentrates on **one** episode. This comparison provides little evidence about the embedding objective. See [per-seed results and intervals](prospective.json).

The remaining Covered miss was episode 5048, step 35, training seed 0. The target pusher was outside the image. By 25 commands the T met its tolerance, while the pusher still had to reach an unseen location. The other two fits succeeded. Push-T Pro uses a different success predicate.

## Does fixing the endpoint help?

A separate [experiment](../../scripts/anchor_test.py) changes the endpoint component of the earlier PushT planner while keeping the trained network, proposal family and candidate counts fixed. The calibrated free variant uses a scale derived from the response. The wide variant uses a larger fixed search scale. The slack variant permits an endpoint offset during refinement. Hits are counted by 50 commands.

| Panel | Population × iterations | Fixed | Calibrated free | Wide free | Slack |
| --- | ---: | ---: | ---: | ---: | ---: |
| Public | 16 × 2 | 883 | 883 | 860 | 882 |
| Public | 64 × 4 | 894 | 895 | 893 | 892 |
| Public | 192 × 10 | 894 | 892 | 896 | 893 |
| Reserve | 16 × 2 | 5,821 | 5,826 | 5,681 | 5,829 |

Public rows use 900 attempts each. The reserve comparison uses 2,000 episodes and three fits. Fixing the endpoint helps against the wide search at low budget. The calibrated search largely closes this gap. The reserve difference between fixed and calibrated free is −0.083 percentage points with a paired 95% interval from −0.383 to 0.200. See [the clustered analysis](anchor.json).

## Read or verify the records

Each CSV starts with the task, evaluation seed, global row, source episode and within-episode start. Remaining columns give the first successful command for each method and training seed. **Zero means no success by 50.** The tables preserve every matched start, including failures. Failure incurs 50 commands for the mean cost.

- [Summary](summary.json) contains per-model counts and hashes of the tables. Recompute them offline with `python tools/check_standard.py`.
- [Source digests](sources.json) identify 109 input records. During export, the checker compared episode keys, policy metadata, first hits, checkpoint identities for the local fits and 15,363 available command arrays against recorded hashes. Full raw logs are separate from this compact evidence.
- [Episode accounting](split.json) describes the training and evaluation pools. [LeWM numerical checks](lewm.json) compare the local scoring adapter to the released implementation on fixed inputs.
- [Reproduction guide](../../docs/standard.md) covers training, reference models, evaluation and re-export. For the isolated grader with hold-time scoring, see [Push-T Pro](../pusht-pro/README.md).
