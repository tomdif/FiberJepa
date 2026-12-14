# Why can the hand fail after the blocks are in place?

During the first [32-cube evaluation](dense.md), the hand sometimes drifted down during the quiet period. Holding the inputs at zero did not maintain a fixed wrist height. We saw this before finishing the original run. Its protocol and results stay unchanged.

## Intervention

In 400 additional full scrambles at 32 cubes, run the frozen GripJEPA controller twice on each start. Keep the four layout families with 100 new assignments each and the 6,000-command budget. Require exact equality of the two action prefixes up to the original completion declaration. The same arm feedback remains active in both runs before the declaration.

1. In the **original** condition, use the same rule and 25 quiet commands.
2. In the **raised** condition, ask the existing controller to lift toward 240 mm with the fingers open. Give it at most 16 commands, ending the lift after observing at least 230 mm and issuing that step. Then require the original stop check and the same 25 quiet commands. If the scene moves outside the stopping tolerance before the quiet interval, resume the original controller. Charge every command, including the lift, against the same deadline.

Use a fresh stream called `repeat` in [the layout generator](../../experiments/packing/layouts.py). The primary comparison is the change in 40 mm settled success. Also record simultaneous hits, 10 mm precision, mean extra commands, clearance failures and missed grasps. Use 20,000 paired bootstrap draws within layout families. Replay all actions through the simulator with no policy.

We made one development check on an irregular flat arrangement with seed index 17. Both arms first reached the goal at command 3,154 and finished with the largest error at 12.37 mm. The extra nine commands raised the final hand height from 112.13 to 216.52 mm. The new trajectory passed clearance and both missed the 10 mm requirement. The development case is excluded from the evaluation.

[Study lock](withdraw.json) · [Controller and paired runner](../../experiments/packing/withdraw.py)
