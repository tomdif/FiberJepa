# Checking four overlapping solver jobs

On December 13, 2026 at about 09:23 UTC, the sequential PushT process reached LeWM seed 44 while a second process was running that seed. Both processes could write the same single-task results for zero-based tasks 36–39. The upstream runner skips completed files and replaces outputs atomically. The extra worker was stopped during the next task. The continuing worker finished that next task and the rest of the schedule. We preserved its final set of 50 files.

After completion, a separate working directory received only the 46 unaffected chunk files. The [same runner](../../scripts/reference_h.py) filled the four missing files from scratch at seed 44. The copies of the other 46 files matched the original digests after the rerun.

| Task | First success in retained run | First success in rerun | Solver calls per run |
| ---: | ---: | ---: | ---: |
| 36 | 78 | 78 | 10 |
| 37 | 80 | 80 | 10 |
| 38 | 73 | 73 | 10 |
| 39 | 83 | 83 | 10 |

All four pairs matched in every non-timing field, including the number of iterations per solve. Elapsed times differed and have no bearing on success here. There is no second observation of any of these starts in the reported score. The [exact eight chunk records](replay.json) include their separate digests. They describe the retained and freshly rerun files. Intermediate versions replaced during the original overlap are unavailable.

```bash
python -m experiments.references.recheck
```

The [audit](../../experiments/references/recheck.py) can also compare the retained data to a normalized record with `--normalized results/references/pusht/lewm/seed44.json`.
