# Push-T Pro evidence

This directory records the first locked evaluation of the three final training seeds. Each file in `test/` comes from the same public task set with digest `3ccbb0b6d3c8`. The separate development set has digest `a59d7b7b2901`. See the [upstream rules and task definitions](https://github.com/halcdev/jepa-dojo/blob/24f06e93ef572a6c72ff5e7ee66b9609aec57e1b/jepa_dojo/pusht_pro/README.md).

## Read a run

- [The registry](lock.json) records the source files, training cache, response kernel, final checkpoints and upstream grader file digests. The primary seed is 0. The recorded timestamp predates all three test scores. This is a local record, without independent timestamp certification.
- [The call receipt](test/test0_receipt.json) identifies the checkpoint and command. We replaced the machine-specific interpreter path in the first argument with `python`. The arguments and hashes are preserved.
- [The result](test/test0.jsonl) is the original one-line output of the grader. Its `jepa_dojo` revision field says `unknown` because the grading environment had the upstream source files without Git metadata. Compare their hashes with the registry or use `--upstream` below.
- [The audit](test/test0_audit.json) records the result digest, trace digest, command counts and hit step for each task. A value of −1 denotes an unsolved task. The full recorded sequence was replayed after each run using the upstream Warp simulator and judge. Replays use the same physics implementation and do not constitute a separate replication by another team.

## Check the records

From the project root, run any applicable checks.

```bash
python tools/check_pro.py
python tools/check_pro.py --weights
python tools/check_pro.py --upstream
python tools/check_pro.py --traces results/pro
```

The first command uses only Python 3.11+ and the Git checkout. It validates hashes, task sets, options, run dates, counts, medians, step thresholds, grader flags and the pre-test source registry. The remaining commands additionally check local weights, upstream code or the original sensor archives. The offline checker does not simulate physics. [The replay code](../../scripts/pro_replay.py) does.

## How the detector changed

The first [development run](dev/dev0_audit.json) missed task 283. One pixel at the border matched the block's color band. Third moments weight a point by the cube of its distance from the center, so this pixel could dominate an orientation estimate. The inferred goal was 46.94° instead of 219.74°.

The revised detector estimates the center, removes candidates beyond a radius of 42 image pixels, then recomputes the moments. The estimated goal became 219.62°. The original miss solved in 28 commands in the revised seed-0 development run. The radius applies to every scene. The RGB training cache still uses the original untrimmed features.

All three revised models solved the development set. The public test run was then executed once per frozen checkpoint. A public task file and a local timestamp cannot prove secrecy. Keep future tuning on separate development tasks and disclose any reuse.

## Scope

Pro uses randomized goals, a play dataset and a block-only success rule. Standard PushT has a different goal distribution and also evaluates the pusher. A result in one cannot be substituted for a result in the other. The reference scores in the upstream README are development results.
