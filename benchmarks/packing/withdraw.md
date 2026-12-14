# Why can the hand fail after the blocks are in place?

During the first [32-cube evaluation](dense.md), the hand sometimes drifted down during the quiet period. Holding the inputs at zero did not maintain a fixed wrist height. We saw this before finishing the original run. Its protocol and results stay unchanged.

## Intervention

In 400 additional full scrambles at 32 cubes, run the frozen GripJEPA controller twice on each start. Keep the four layout families with 100 new assignments each and the 6,000-command budget. Require exact equality of the two action prefixes up to the original completion declaration. The same arm feedback remains active in both runs before the declaration.

1. In the **original** condition, use the same rule and 25 quiet commands.
2. In the **raised** condition, ask the existing controller to lift toward 240 mm with the fingers open. Give it at most 16 commands, ending the lift after observing at least 230 mm and issuing that step. Then require the original stop check and the same 25 quiet commands. If the scene moves outside the stopping tolerance before the quiet interval, resume the original controller. Charge every command, including the lift, against the same deadline.

Use a fresh stream called `repeat` in [the layout generator](../../experiments/packing/layouts.py). The primary comparison is the change in 40 mm settled success. Also record simultaneous hits, 10 mm precision, mean extra commands, clearance failures and missed grasps. Use 20,000 paired bootstrap draws within layout families. Replay all actions through the simulator with no policy.

We made one development check on an irregular flat arrangement with seed index 17. Both arms first reached the goal at command 3,154 and finished with the largest error at 12.37 mm. The extra nine commands raised the final hand height from 112.13 to 216.52 mm. The new trajectory passed clearance and both missed the 10 mm requirement. The development case is excluded from the evaluation.

[Study lock](withdraw.json) · [Controller and paired runner](../../experiments/packing/withdraw.py)

## Results

**Raising the wrist rescued 286 of 400 placements and lost none.** The full 40 mm check rose from 113 to 399. The paired change was +71.50 percentage points [69.75, 73.00]. The 10 mm check rose from 104 to 276, +43.00 points [39.25, 46.75]. All 400 starts had identical action histories up to the point of intervention. All 2,628,248 commands were replayed independently.

| Family | First hit, both | Original at 40 mm | Raised at 40 mm | Original at 10 mm | Raised at 10 mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Permutation | 100 | 0 | 100 | 0 | 29 |
| Scatter | 100 | 0 | 100 | 0 | 77 |
| Pairs | 100 | 14 | 100 | 10 | 76 |
| Towers | 99 | 99 | 99 | 94 | 94 |
| **All** | **399** | **113** | **399** | **104** | **276** |

Each run had 398 detected missed grasps. The lift used 2,794 extra commands in total, averaging 6.985 [6.970, 6.998] per start including the timeout. Among 399 completed waits the median minimum wrist height rose from 105.35 to 201.04 mm. The blocks alone met the 10 mm threshold on 276 starts under **both** rules. The change fixed clearance. It did not bring more objects into place. The [next protocol](precision.md) addresses this remaining error.

Both methods timed out on tower index 96 before a final lift was possible. At the cap, 31 of the 32 blocks were within 40 mm. The maximum goal discrepancy was less than 0.26 mm. The identical command history on this start rules out the withdrawal as its cause.

[All 800 runs](withdraw_results.csv) · [Paired contrasts](withdraw_results.json) · [Actions and grading traces](https://github.com/tomdif/FiberJepa/releases/download/research-v1/packing-withdraw.zip) · [Checksums](../artifacts/packing-withdraw.json)

```bash
python tools/artifacts.py fetch packing-withdraw
python -m experiments.packing.dense_report 32 --withdraw
```
