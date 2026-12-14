# Do the proposed actions work on fresh episodes?

The [goal study](practice.md#what-happened) had a negative primary result. A secondary rule, using the model's own proposed actions without search, solved more goals. This follow-up tests that observation on different episodes with the same frozen networks. The first study informed this hypothesis. It has no role in the new totals.

**Primary comparison** is the success rate by command 50 of `practice_slots` with a direct inverse query minus that of `practice_replay` with its ordinary direct query. This tests the joint change to learning and use of the goal. We will include the mixed-distance inverse objective when training the joint model if the lower end of the matched 95% interval is positive both against replay and against the same model with incorrect goal images. Use the same objective and inverse rule across all domains.

## Replication results

**The direct proposal solved 778/1,024 goals (75.98%), compared with 647/1,024 (63.18%) after rehearsal alone.** The improvement was 12.79 percentage points with a paired 95% interval of 9.77 to 15.82. There were 202 gains and 71 losses. Swapping the images of the desired outcomes gave just 245 successes. The difference of 52.05 points [49.12, 54.98] also passed the criterion above. We will include the mixed-distance objective in the joint experiment.

[Plan before the runs](https://github.com/tomdif/FiberJepa/tree/38522eb/benchmarks/multimodal/reach.md) · [Paired intervals, timing and hashes](goals/reach_confirm.json) · [11,264 trials and replay receipts](../artifacts/multimodal-reach.json) · [All four continuation checkpoints](../artifacts/multimodal-practice.json)

| Fit and rule | PushT | TwoRoom | Reacher | Cube | By 8 | By 15 | By 25 | By 50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed distances and slots, direct | 83 | 256 | 214 | 225 | 216 | 369 | 649 | **778** |
| Same weights, goal cue only | 67 | 240 | 164 | 182 | 245 | 445 | 606 | 653 |
| Same weights, wrong goal | 16 | 99 | 12 | 118 | 168 | 211 | 236 | 245 |
| Same weights, repeat mean | 77 | 254 | 218 | 219 | 209 | 352 | 629 | 768 |
| Same weights, combined search | 61 | 242 | 58 | 217 | 255 | 396 | 533 | 578 |
| Zero commands | 1 | 20 | 4 | 112 | 126 | 130 | 131 | 137 |
| Rehearsal, direct | 73 | 235 | 160 | 179 | 274 | 502 | 614 | **647** |
| Rehearsal, add slot differences at inference | 20 | 175 | 29 | 172 | 175 | 235 | 319 | 396 |
| Trained with compact cues, direct | 79 | 256 | 191 | 220 | 219 | 361 | 631 | 746 |
| Trained with short goals, direct | 98 | 239 | 249 | 181 | 332 | 657 | 749 | 767 |
| Original eleven-source model, direct | 67 | 237 | 155 | 181 | 277 | 489 | 600 | 640 |

The simulator columns are out of 256 at the 50-command limit. The budget columns are out of 1,024. Each recorded command sequence reproduced its first-hit time in a fresh simulator. Even zeros solved 112 Cube episodes. These absolute counts depend strongly on the initial conditions and simulator tolerances.

**Goal representation.** Removing the slot differences from the trained slot model lost 12.21 points [9.77, 14.75]. Training the compact alternative specifically for its own goal representation narrowed that difference to 3.13 points [1.27, 4.98]. Adding slot differences to the rehearsal fit without training on them was harmful.

**Action order.** Repeating the direct proposal's mean solved 768. The detailed command sequence gained 42 and lost 32. Its difference of 0.98 points [−0.68, 2.64] was inconclusive. The [combined search](goals.md#how-to-read-the-comparison) continued to hurt. This experiment supports learning the inverse query, with much weaker evidence that a detailed command path is needed for these particular goals.

**Time budget.** The short-goal model solved 100 more cases by command 25. With failures charged 50, its restricted mean was 19.71 commands, versus 23.81 for mixed distances. At 50 the mixed-distance lead of 1.07 points [−1.46, 3.71] was inconclusive. Short-goal training was particularly strong on Reacher. PushT remains difficult with either training scheme.

To check the reported numbers without a simulator, use `python tools/artifacts.py fetch multimodal-reach` and `python -m experiments.multimodal.reach_report`. All counts refer to the first cohort.

## What gets held out

[Committed starts and image hashes](goals/reach_starts.json) · [Sampling, interventions and execution](../../experiments/multimodal/reach.py) · [Verification and intervals](../../experiments/multimodal/reach_report.py) · [Tests](../../tests/test_multimodal_reach.py)

Take two disjoint sets of 256 new episodes each from **each** of PushT, TwoRoom, Reacher and Cube. Remove all multimodal training, development and test episodes, the archive embargo and episodes too short for an offset of 25. Use seed 207114 and the fixed simulator index. Sample without replacement, then choose one admissible start uniformly within each selected episode. The first 1,024 starts are `confirm`. Reserve the other 1,024 for the later `joint` comparison. The checks cover episode identity and the full-resolution initial and goal images before resizing. Older visual projects can have used the same archives.

For every rule, provide a current image, the goal image 25 recorded commands ahead and the actuator count. Execute the first four commands, then replan from fresh camera observations. Count the first native success only. Stop by 50 commands. All issued commands including failures must replay and give the identical first hit. The controller sees no training trajectory or simulator state. The position of a goal in the array never enters the model.

## Planned controls

| Frozen fit | Controls on the first cohort |
| --- | --- |
| Mixed distances and slot differences | Direct proposal, compact cue only, incorrect goal, repeat mean, original combined search, zeros |
| Continued training without extra goals | Direct proposal and direct proposal with slot differences |
| Short goals and slot differences | Direct proposal |
| Mixed distances and compact cue | Direct proposal |
| Eleven-source parent | Direct proposal |

The wrong-goal control rotates the full array of desired observations by one within simulator. The real goal and current images stay unchanged through every replan. The repeated mean discards the differences among proposed commands. A positive result over replay alone would say little about those differences.

Report hits by 8, 15, 25 and 50 commands, with failures assigned 50 for the restricted mean. Use 20,000 paired bootstrap draws by episode, separately within each simulator. Keep equal simulator weights. All controls except the named comparisons are descriptive. The split is new for this model, while the four simulators, budget and preprocessing are familiar. Real-world operation, new tasks and transfer to new robots remain separate questions.

## Reproduction

Use the [simulators and original archives](goals.md#verify) and the weights in `multimodal` and `multimodal-practice`. The committed registration is checked again when reading the original archives. To generate it independently, run `python -m experiments.multimodal.reach --register` in a separate working tree with no existing registration.

```bash
for model in practice_slots practice_replay practice_short practice_cue unified_s0
do
  python -m experiments.multimodal.reach --model "models/multimodal/$model.pt"
done
python -m experiments.multimodal.reach_report --write
```

Pass `--verify` to the runner to replay saved commands without predicting them again. Omit `--write` to check the reported comparisons on CPU without the simulators or raw observations.
