# When one push works and another misses

Take a single camera image and try eight different plans. How often did the choice matter? Out of **1,536 validation starts**, every attempt reached the goal area in time on 1,248, and none did on 129. That left **159 starts with a mixture of hits and misses**. The best selector in the offline check found a timely plan on 1,357 starts, well short of the 1,407 available if we could see all eight futures.

This study creates new **practice data**. It does not score the [registered transfer sample](../protocol.md). A quick visual arrival is a training signal. Scored tests use actual motion and ten consecutive acceptable poses. No success label or true object pose is used for these seven fits.

[Practice counts](practice.json) · [All seven training histories](fits.json) · [Data manifest](../../artifacts/tempo-tournament.json) · [Checkpoint manifest](../../artifacts/tempo-tournament-fits.json) · [Download practice](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-tournament.zip) · [Download seven networks](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-tournament-fits.zip)

The [proposal](../rally/README.md) and [opening](../opening/README.md) follow-ups measure physical outcomes after closing the feedback loop on separate development tasks.

## How the practice was made

The [generator](../../../experiments/tempo/tournament.py) draws 1,024 new shapes and views, 24 starts per pair and eight attempts per start. Six starts per group come from the normal generator. Eighteen are drawn from a larger pool using an approach-and-push distance heuristic. The filter uses initial placement only to choose practice problems. We recorded 196,608 attempts of 21 decisions each. The first 960 complete groups train the models. The last 64 are validation groups, with no sharing of attempts from the same group across the split.

All attempts begin with the same estimated outline and measured positions within each set of eight. The first four use Tempo with different proposal noise. The rest pick ranks 2, 4, 5 or 8 for the first decision. Attempts 7 and 8 also pick ranks 3 and 6, respectively, on the next two decisions. A brake can override a proposal. After move 16 all attempts allow additional approach time to distinguish near misses. The record includes all 22 sets of visual measurements, the goal measurements, estimated boxes, 21 executed actions and the chosen 14-command proposals before braking for moves 1 through 16.

The [entry label](../../../experiments/tempo/choice_data.py) looks for a measured center error of at most 8.25 pixels and an angle error below 0.33 radians. The following image must remain within 8.65 pixels and 0.345 radians if available. An observed entry by command 16 is timely. A missing entry is censored at 22. This rule can disagree with the physical grader in either direction.

| Split | Starts | All eight timely | Mixed | None timely | Timely attempts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 23,040 | 18,906 | 2,243 | 1,891 | 162,937 of 184,320 |
| Validation | 1,536 | 1,248 | 159 | 129 | 10,799 of 12,288 |
| Validation, ordinary | 384 | 319 | 16 | 49 | 2,632 of 3,072 |
| Validation, distance filter | 1,152 | 929 | 143 | 80 | 8,167 of 9,216 |

The heuristic found more mixed starts. The last two rows partition validation. They do not add independent evidence.

## Choosing a plan

The [continuation network](../../../experiments/tempo/survivors.py) has 510,990 parameters. It sees a summary of the current image and a 14-step forecast for a proposed path. The training target is what happened after choosing that proposal and then looking again and replanning. An auxiliary loss asks for the frozen contact embeddings of the observed images one, three and six moves later. A second optional loss compares pairs of attempts on the same start and clock tick. After the first tick the observations can already differ.

[Train](../../../experiments/tempo/selection_fit.py) on 368,640 groups of eight proposals, masking decisions after arrival. Use the last exponential moving average after 12,000 updates. The four versions share the architecture and schedule. We vary the two auxiliary loss weights. The main objective is the sum of categorical log loss and 0.55 times a cumulative distribution score. Entries before move 9 share a bucket. In the offline check, choose the path with lowest expected entry tick plus a three-tick penalty for missing move 16.

| Training objective | First four only | All eight | Visual loss | Pair loss |
| --- | ---: | ---: | ---: | ---: |
| Arrival only (`time`) | 1,347 | 1,357 | 1.28382 | 0.28799 |
| Plus pair loss (`plain`) | 1,348 | 1,352 | 1.26860 | 0.27893 |
| Plus embedding loss (`single`) | 1,348 | 1,354 | 0.29674 | 0.28858 |
| Both (`paired`) | 1,345 | 1,350 | 0.29737 | 0.27937 |
| Uniform choice, expected | 1,348.75 | 1,349.88 | | |
| Best possible with hindsight | 1,395 | 1,407 | | |

The auxiliary objectives improved the terms they were designed to predict. We see little benefit for first-choice accuracy. Each attempt also has a different future noise stream, which the selector cannot observe. This diagnostic is a ceiling on choosing among **those eight recorded outcomes** with hindsight. A policy that changes subsequent decisions can do better or worse.

## Generating a different plan

[Rally](../../../experiments/tempo/rally.py) begins with the existing inverse flow. Each denoising step predicts the visual contact codes three, six and nine commands ahead. A learned projection of those codes can modify the proposed actions. During training two tags indicate whether an attempt tied for fastest observed arrival and whether it reached the goal area by 16. At inference the tags are requests supplied by the controller. Neither observed arrival nor a future image is available then.

The [training procedure](../../../experiments/tempo/rally_fit.py) uses 2,304,574 active rows and 154,320 validation rows. Each version has 762,044 parameters. One removes the code loss. One removes both preferences. Compare the three held-out diagnostics below, all measured at update 12,000. These are flow-matching errors averaged over a validation sample and depend on injected noise.

| Variant | Weighted action error | Visual code loss | First action error |
| --- | ---: | ---: | ---: |
| Full | 0.20357 | 0.03657 | 0.14164 |
| Actions only | 0.20280 | 0.18974 | 0.14115 |
| Without preferences | 0.20870 | 0.03670 | 0.14198 |

The [proposal](../../../experiments/tempo/rally_trial.py), [reranking](../../../experiments/tempo/select_trial.py) and [opening-only](../../../experiments/tempo/opening.py) evaluations use 192 paths in each of two rounds. Candidate count is held fixed. Computation per candidate can change. Fit zero supplied the teacher and all seven new networks. All subsequent tuning on the two familiar development draws is exploratory.

## Verify or rebuild

From a checkout with the [research dependencies](../../../docs/push-t-pro.md) installed, verify the released data and every training curve on CPU.

```bash
python tools/artifacts.py fetch tempo-models tempo-tournament tempo-tournament-fits
python -m experiments.tempo.tournament_audit
python -m experiments.tempo.tournament_fits --weights
```

Linux reproduced all generator fields exactly. On the Apple Silicon host, regenerating the double-precision settings differed by at most 4.27 × 10⁻¹⁴ for shape and 4.55 × 10⁻¹³ for camera. The original strict generator check consequently failed there. The [portable audit](../../../experiments/tempo/tournament_audit.py) requires unchanged archive hashes, identical task arrays and seeds, equal float32 parameters and a maximum absolute double difference of 10⁻¹². All 1,024 groups passed. The archived values are authoritative.

For a new run on CUDA, start separately with `tempo-models` installed, without the tournament bundles or existing output folders. Training includes no stopping decision based on the validation histories. The first small training-only previews were used to size the schedule and test gradients. New fits may differ across hardware.

```bash
source scripts/pro_env.sh
python -m experiments.tempo.tournament
python -m experiments.tempo.tournament --verify-only
python -m experiments.tempo.selection_fit paired plain single time --steps 12000
python -m experiments.tempo.rally_fit rally action pooled --steps 12000
```
