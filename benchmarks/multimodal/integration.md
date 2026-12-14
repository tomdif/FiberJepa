# One model for physical and language prediction

**The main result will use `fiber13_s0` for every task.** This is a plan for combining the earlier experiments. A description that matches an image might add nothing to a motion forecast. A model that ranks a caption highly might forget how to act on a spoken direction. The point of this study is to expose those tradeoffs in the same set of weights.

## What will count as progress?

Use three primary questions. The first two check what joint training adds. The third asks whether the model actually uses the meaning of an instruction. Report all three even if they disagree.

1. Can a robot recording retrieve its spoken description? Compare `fiber13_s0` with `fiber13_written` on [Bridge](narration.md). The primary rank-one comparison uses both new synthetic voices, every eligible test clip with a description absent from training, and the full test gallery with familiar distractors. Also report all recordings, written retrieval and [DROID](droid-words.md) transfer.
2. Can it reach an image goal? Compare the direct proposal in `fiber13_s0` with `fiber13_nogoal` by 50 commands on the 1,024 reserved [joint starts](reach.md). Use slot differences only where practiced. Also test mismatched goals, repeated mean commands and the no-goal control with the same slot input.
3. Does the correct spoken description reduce standardized absolute state error eight samples ahead on **unseen** Bridge instructions? Require the primary model to improve on both the no-cue and swapped-cue conditions. Do not infer a useful command signal from a loss under wrong cues alone.

Use 20,000 paired bootstrap draws of recording sessions for the first and third questions and stratified episode draws within simulator for the second. Use two-sided 95% intervals for each named comparison. These are separate questions with no combined significance claim. Report counts, point estimates and uncertainty. Include repeats for the main fit. Keep previous benchmark partitions for continuity. Those data informed the architecture. The reserved joint starts and Bridge test scores have not guided model selection.

Publish the same checkpoint's original [eleven-source results](protocol.md), [human caption retrieval](spoken.md), [Flickr](flickr.md), [Grabo](grabo.md), [external motion](external.md) and [unfamiliar sensors](outside.md). Use one set of frozen weights, no classifier selection by task and no fine-tuning at evaluation. Identify support examples or train-only calibration where used. Report parameter count, memory, latency, gradient and update diagnostics, individual losses, and costs on older skills. Do not reduce unrelated errors and successes to a single leaderboard score.

## Network

The input and prediction API is unchanged. Camera, spectrogram, UTF-8 and numeric front ends feed 12 shared memory slots. A target type and time specify the question. The existing ordered projection represents any supplied command sequence up to the requested time. The same decoder predicts latent targets and physical changes. There is no source or task ID.

- Keep both the [temporal encoder](temporal.md) and [path summaries](paths.md). On phone development data the original, endpoints, area and temporal fits recognized 26.74%, 25.37%, 28.47% and 31.36% of windows, respectively. They were separate fits. This combination is an experiment. The temporal and path residuals start at zero when inserted in the trained parent.
- Practice [goals at multiple distances](reach.md) using the original inverse query and differences between goal and current slots. Predictions of an action and predictions conditional on an action share the same weights.
- Train the network with the [spoken and written condition](narration.md#development-results). Only the training and measurement procedures know where a sample came from. The synthetic speech is a reading of a description. No person issued those commands to a robot.
- Add the frozen-backbone [conditioned readout](refinement.md) and [adaptive numeric forecast](dynamics.md) after the joint stage. The corrections apply to eligible state and contact forecasts without a goal cue. They leave the latent prediction and inverse action path intact. Thus the comparison of spoken and passive forecasts also reflects whether the corrections apply. Report the same comparisons on the joint model before correction.

| Final stage | Parameters in the primary checkpoint | What changes |
| --- | ---: | --- |
| Twelve sources | 4,436,016 | The previous [caption continuation](continuation.md) |
| Joint training | 4,772,904 | Shared temporal and path summaries, updated encoder and predictor |
| Conditioned readout | 4,878,456 | One shared correction to numeric outputs |
| **Released candidate** | **4,998,714** | Shared dynamic prior and learned mixing weights |

This is one saved network. It includes modality-specific input transforms and a numeric decoding path. The optional [sensor-consistency check](relations.md) belongs to a different parent and is excluded.

[Tested interruption and restart](recovery.md) · [Starting checkpoint](continuation.md)

## Fixed fits

| Final name | Seed | Robot descriptions | Additional image goals | Temporal and path additions |
| --- | ---: | --- | --- | --- |
| `fiber13_s0` | 0 | Speech and writing | Yes | Yes |
| `fiber13_s42` | 42 | Speech and writing | Yes | Yes |
| `fiber13_s3072` | 3,072 | Speech and writing | Yes | Yes |
| `fiber13_base` | 0 | Speech and writing | Yes | No |
| `fiber13_replay` | 0 | No Bridge clips | Yes | Yes |
| `fiber13_nogoal` | 0 | Speech and writing | No | Yes |
| `fiber13_written` | 0 | Writing only | Yes | Yes |

Start from the last `shared12_s` checkpoint for each seed. Use every final update, with no early stopping or best-step search. The label `fiber13_replay` identifies the matched comparison. It uses twelve training sources, with Bridge calibration supplied at evaluation and no Bridge samples for fitting. Each joint stage is named `integrated_` followed by the same suffix as the final model.

Run 15,600 AdamW updates at peak rate 0.00015 with BF16 forward passes and FP32 parameters. Each update uses 128 examples from earlier sources. Alternate 256 human-caption examples with 128 goal examples where enabled. Add 64 Bridge clips on each update where enabled. The same seed gives matching sampling schedules for each active objective. Extra supervision adds work. Comparisons with a missing objective hold the numbers of the other examples fixed.

Merge gradients in that order, project an opposing incoming gradient away from the accumulated one and clip the combined gradient. Record the cosine before projection and the norm before clipping. A measured conflict does not imply that the optimizer would damage a skill. Recheck every schedule, parent digest, calibration and final parameter count.

Use the fixed conditioned correction after joint training. Take 32,768 training windows per original numeric source and train for 12,288 steps. Also keep its local-only control. For adaptive mixing take 16,384 examples per source and 6,144 updates. Include synthetic traces and passive training prefixes from Bridge where that source is part of the fit. Keep the earlier synthetic dynamics prior fixed.

[Joint training](../../experiments/multimodal/integrate.py) · [Clip supervision](../../experiments/multimodal/bridge_objective.py) · [Goal practice](../../experiments/multimodal/goal_learning.py) · [Correction](../../experiments/multimodal/refine.py) · [Adaptive mixing](../../experiments/multimodal/adapt_fit.py)

```bash
python -m experiments.multimodal.integrate models/multimodal/shared12_s0.pt \
  --name integrated_s0 --sha256 "$PARENT_SHA" --steps 15600 --seed 0 \
  --lr 0.00015 --mode plain --paths area --temporal --goals slots \
  --pairing spoken_future
python -m experiments.multimodal.refine models/multimodal/integrated_s0.pt \
  --name correction13_s0
python -m experiments.multimodal.adapt_fit models/multimodal/correction13_s0_latent.pt \
  --name fiber13_s0 --sha256 "$CORRECTION_SHA" --statistics "$PRIOR_SHA"
```

## Scoring the joint study

[Analysis driver](../../experiments/multimodal/integration_report.py) · [Protocol checks](../../tests/test_integration_report.py) · [Initial plan](https://github.com/tomdif/FiberJepa/blob/baae4d3/benchmarks/multimodal/integration.md)

The study uses the same direct inverse query on all four simulated systems. Use slot differences for fits that practiced them. Model and control choices were set before scoring. The primary comparison includes the effect of the training objective **and** use of the learned slot differences. Querying both systems both ways measures the sensitivity to that choice.

| Joint cohort | Primary direct input | Additional controls |
| --- | --- | --- |
| `fiber13_s0` | Goal embedding and slot differences | Embedding alone, repeated mean command, swapped goal, cycle, hold |
| `fiber13_nogoal` | Goal embedding | Also supply the slot differences |
| Repeats, `base`, `written`, `replay` | Goal embedding and slot differences | Direct only |
| Twelve-source parent | Goal embedding | Direct only |

This adds up to 14 policies on each of 1,024 reserved simulator starts. Replay every recorded action in the simulator. Use the recorded first success by 50 commands for the primary comparison. Treat shorter horizons and individual systems as secondary. The two no-goal queries can help separate the benefit of practice from that of receiving more information.

Use all seven final fits, the initial caption model and the uncorrected `integrated_s0` for the [Bridge and DROID language panels](narration.md). Each system sees the same query and gallery membership. The two synthetic voices for each query stay together in the resampling. For the primary motion test a negative change favors speech. Keep a comparison with the wrong description and another with no description. In DROID, distinguish the entire gallery from clips without **any** correct caption seen in Bridge training.

Additional checks include [single-input object recognition](teaching.md), [joint and separate calls](batching.md#every-subset-in-one-call), [competing voices](association.md), [other speakers](grabo.md), [unfamiliar sensors](outside.md) and retention of earlier skills. These are separate checks and do not alter the three primary criteria.
