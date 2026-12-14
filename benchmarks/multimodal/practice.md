# Can the same network learn to reach more distant goals?

The [pilot](goals.md) exposed a weakness. When a goal was 25 commands away, the model sometimes made an unhelpful first move. The image scorer alone rarely rescued a bad start. This experiment asks if the shared predictor can learn the first part of a longer path and still work on language, sound, touch and motion.

**Primary comparison** is the difference in successes by command 50 between `practice_slots` and its original parent `unified_s0`. Both use the [same combined rule](../../experiments/multimodal/goal_plans.py) on every task. Keep all networks at 4,436,016 parameters. Use one final checkpoint per condition, with no selection by simulator or skill.

This plan follows the development pilot and the earlier forecast benchmarks. The new starts are from the same test episodes used for forecast evaluation. Their closed-loop outcomes were unseen when choosing the comparison. Training had begun and a short run had exercised the simulator interface on development examples. This is a follow-up experiment on familiar sources. Generalization to a new robot remains a separate question.

## What happened

**The primary comparison failed.** With the combined decision rule, long-distance practice and slot differences solved **143/256** held-out starts. The parent solved **167/256**. That is −9.38 percentage points with a 95% matched interval of −15.23 to −3.52. The new policy gained 27 starts and lost 51. Simply repeating the original training gave 181 successes.

**The same trained weights did much better when we took the actions they proposed directly.** This was a secondary comparison among six rules. We reserved [new episodes for replication](reach.md). We keep the original primary comparison above.

| Fit, test starts | Combined / 256 | Direct inverse / 256 | Repeat mean / 256 | Image score / 256 | Fixed mean / 256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 167 | 156 | 165 | 131 | 130 |
| Continue original training | 181 | 158 | 175 | 144 | 140 |
| Short goals, slot differences | 164 | 195 | 189 | 139 | 144 |
| Mixed distances, compact cue | 156 | 195 | 198 | 140 | 150 |
| Mixed distances, slot differences | **143** | **212** | 207 | 150 | 163 |

The largest change came on Reacher. The direct policy solved 54/64 and the combined policy solved 13/64 with the same weights. In 74 of the 256 paired cases, the direct proposal worked and the combined choice failed. The reverse happened five times. Both policies replan, so we cannot attribute the whole loss to the first decision.

| Policy | PushT | TwoRoom | Reacher | Cube | By 8 | By 15 | By 25 | By 50 | Mean commands, failures at 50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zeros | 0 | 7 | 0 | 36 | 39 | 40 | 41 | 43 | 42.20 |
| Parent, combined | 17 | 61 | 44 | 45 | 89 | 139 | 160 | 167 | 23.29 |
| Mixed distances and slots, combined | 16 | 59 | 13 | 55 | 73 | 107 | 137 | 143 | 27.62 |
| Mixed distances and slots, direct | 38 | 64 | 54 | 56 | 60 | 102 | 180 | 212 | 21.21 |
| Short goals and slots, direct | 27 | 61 | 63 | 44 | 87 | 169 | 192 | 195 | 19.10 |

Each simulator column counts successes out of 64 by command 50. The four budget columns pool all 256 starts. A large share of Cube goals already count as solved on zero commands after stepping the simulator. The direct mixed-distance model solved 170 goals that zeros missed and missed one that zeros solved. Repeating the predicted mean came within five successes of the full direct proposal. These results give limited support for command shape as the cause of the gain. Short goals helped at tight deadlines.

On development examples, the mixed-distance slot model also lost with the combined rule (132 vs 167 for the parent) and gained with the direct rule (204 vs 160). We examined the held-out breakdown before choosing a new primary comparison.

### Did earlier skills survive?

The slot model got 98.05% of spoken room decisions and 93.81% of isolated words correct, compared with 98.24% and 93.54% for the parent. Its measured arm-position error on the full SoundAct windows was 3.48 cm against 3.58 cm. The replay-only model got 3.46 cm. These are single-seed observations. [All retention and transfer rows](scores/practice.csv) · [Matched comparisons](scores/paired/practice_slots_vs_unified_s0.json)

[Development counts and starts](goals/practice_dev.json) · [Test counts, starts and intervals](goals/practice_test.json) · [Four trained models and traces](../artifacts/multimodal-practice.json) · [Recorded simulator commands and checksums](../artifacts/multimodal-goals.json) · [Scoring code](../../experiments/multimodal/practice_report.py)

To check the published counts with the original files, fetch the parent, practice weights and rollout archives, then run the report without writing. The simulator is needed only to check each recorded trajectory against a new reset.

```bash
python tools/artifacts.py fetch multimodal multimodal-practice multimodal-goals-dev multimodal-goals
python -m experiments.multimodal.practice_report
```

## One inverse query

Two independently observed scenes share an encoder. Use the embedding of the desired observation as an instruction. For the detailed comparison, subtract each current scene slot from the corresponding desired slot, then make these differences available to the decoder alongside the current slots. Which positions are useful is learned. No goal positions, measurement anchors, or actuator masks pass directly from the goal to the numeric readout.

```python
now = model.observe({"rgb": Signal.now(current_image)})
desired = model.observe({"rgb": Signal.now(goal_image)})
suggestion = model.inverse(now, desired, [("action", h) for h in (1, 4, 8)])
forecast = model.predict(now, [("rgb", 8), ("state", 8)], plan=commands)
```

The forward question receives issued commands and the present observations only. The inverse question explicitly receives a goal. The same model also supports [passive prediction, masked inputs and simultaneous requests](README.md). Calling the inverse interface with another pair of sensor types is possible. This study measures image goals only.

## Training controls

Start with the released [eleven-source checkpoint](model-card.md). Give every fit 11,700 AdamW updates, peak rate 0.0002, seed 0, BF16 mixed precision and 128 examples per batch. Every update revisits one batch from the original mixture. All conditions use the same order, including 450 complete cycles of 26 batches. Reset the optimizer for each continuation.

| Checkpoint | Additional goal batch per update | Information available to the inverse query |
| --- | --- | --- |
| `practice_slots` | Distances 8, 12, 16, 24 and 32 | Embedding and slot differences |
| `practice_cue` | Same pairs | Embedding only |
| `practice_short` | Distance 8 from the same starting rows | Embedding and slot differences |
| `practice_replay` | None | Original embedding only |

Choose the same number of batches for each of PushT, TwoRoom, Reacher, Cube, LIBERO and CRIA, 1,950 per source for the three active conditions. Require 32 consecutive commands within one recording even for the shortest distance. The replay control uses less computation and sees fewer examples. The distance control sometimes shares the forward target encoding and the goal encoding. The slot comparison changes the attention context length at training and inference.

The [goal batch](../../experiments/multimodal/goal_learning.py) predicts prefix means and the embedding of the first eight actions. Separately predict the observed image embedding eight steps ahead from the actual commands. Also compare eight recorded programs from the minibatch on this same current image. Reward recognition of the recorded program. Treat exact duplicates as positives for this comparison. Outcomes for the alternative programs are **unknown**. Their scores supply a training signal, not physical evidence. Cross-batch matching of image and action embeddings uses the recorded pairing, so similar observations can still compete.

Cap each of the two gradient norms at one. Remove any component of the goal gradient that points against the rehearsal gradient, then cap the combined norm at one. This first-order rule offers no guarantee against forgetting. Record each step and probe relative weight movement every 64 steps plus steps 1, 16 and the final step. The code and eligible row counts are pinned in [the audit](../../experiments/multimodal/practice_lock.py).

## How to judge it

Use the same 64 starts per simulator within each split, one per episode. Pick the start independently of all outcomes. Use RGB only, a goal at +25, a planning horizon of eight and four commands between replans. Stop on the first native success or after 50 commands. No action history, task flag, success signal or goal coordinates reach the controller. Replay all issued commands in fresh environments including failures. The test contributes 256 paired starts, far fewer than the number of controller attempts.

Report all six rules from the pilot for each fit. Compare the combined decision with a direct inverse plan, repeating its mean, image scoring with and without a fixed mean, and zeros. Report counts by 8, 15, 25 and 50 commands. Resample episodes within simulator in matched pairs 20,000 times. Secondary comparisons are descriptive. Count how many goals solved by the model were missed by zeros and vice versa. Give failures 50 commands in the restricted mean time to success.

A gain over the parent alone can reflect extra updates. Compare against replay and against the compact cue. A gain over short goals would support using more distant examples. Compare the full earlier [forecast and sensor panel](protocol.md) with the parent for all four fits. Report declines as well as improvements. A better aggregate control score cannot by itself establish improved multimodal prediction.

## Reproduce

Use the [data preparation](data.md) and simulation dependencies in the [pilot instructions](goals.md#verify). The output names for released checkpoints are reserved for the recorded fits. A new training run should use new paths or a separate working tree. The registration step checks the original training settings and [source version](../../experiments/multimodal/practice.py).

```bash
python tools/artifacts.py fetch multimodal
for mode in slots cue short replay
do
  python -m experiments.multimodal.practice models/multimodal/unified_s0.pt \
    --name "practice_$mode" --mode "$mode" \
    --sha256 6af3e37e2c3aebc1c820ad62e8059b364dfa0ecdcd6911a87bef3e77e8ca4187
done
python -m experiments.multimodal.practice_lock --write
for fit in unified_s0 practice_slots practice_cue practice_short practice_replay
do
  for part in dev test
  do
    python -m experiments.multimodal.practice_run "models/multimodal/$fit.pt" --split "$part"
  done
done
python -m experiments.multimodal.practice_report --write
```

The registration uses exclusive creation. Use an independent output tree with no existing `benchmarks/multimodal/frozen/practice.json` for a new registration. On an existing release omit `--write` to check the recorded training and results. Add `--verify` to the simulator command to replay recorded actions without recomputing plans.
