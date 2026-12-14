# Do the proposed actions work on fresh episodes?

The [goal study](practice.md#what-happened) had a negative primary result. A secondary rule, using the model's own proposed actions without search, solved more goals. This follow-up tests that observation on different episodes with the same frozen networks. The first study informed this hypothesis. It has no role in the new totals.

**Primary comparison** is the success rate by command 50 of `practice_slots` with a direct inverse query minus that of `practice_replay` with its ordinary direct query. This tests the joint change to learning and use of the goal. We will include the mixed-distance inverse objective when training the joint model if the lower end of the matched 95% interval is positive both against replay and against the same model with incorrect goal images. Use the same objective and inverse rule across all domains.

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
