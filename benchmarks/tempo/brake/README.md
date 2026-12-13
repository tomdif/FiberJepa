# Closing the last two gaps at 30 commands

On familiar starts, the new brake finished **2,043 of 2,080 by command 30 (98.22%)**. That restored both cases [Grace lost](../grace/lost.csv) and kept all eight of its gains over Recovery. By command 25 the new controller tied Grace at 1,833. By command 40 Recovery still led by one case. These are development results for fit 0.

[Stop rule](../../../experiments/tempo/brake.py) · [Two recovered holds](recovered.csv) · [Every changed outcome](comparison.json) · [16,640 rows](cases.csv) · [Trajectories](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-brake.zip)

## Why holding still can be hard

The finger keeps some of its velocity when commanded to stop. In the first loss the angular error grew from 18.31° past the 20° limit. In the second loss the finger interrupted a hold after nine qualifying moves. The agent had estimated that it was near the edge of the target and resumed pushing.

1. Keep the original entry rule. Once braking, stay stopped until the estimated error exceeds 8.63 image pixels or reaches 0.345 radians. This gives a small margin between entering and leaving the brake.
2. When braking starts, check which way the object is turning. If it is turning away from the target, raise the initial counter-command gradually near the edge of the allowed angle. Keep the usual impulse when it is turning toward the target. Limit the extra reversal to avoid a push in the opposite direction.
3. Change commands only after move 16. The controller has the same image inputs, model, training, 384 trajectories per step and goal as Grace. It receives no indication that a pose qualifies.

## All attempts

Each row uses the same 52 shape and camera pairs with 40 starts each. We inspected the two failures before testing these variants. A stronger reversal alone cost two extra successes by 30 relative to Grace.

| Rule | By 25 | By 30 | By 40 |
|---|---:|---:|---:|
| Recovery | 1,831 | 2,035 | **2,078** |
| Grace, five extra moves | 1,833 | 2,041 | 2,076 |
| Reverse at onset | 1,832 | 2,039 | 2,076 |
| Wider margin on exit | 1,833 | 2,042 | 2,077 |
| Both changes | 1,832 | 2,040 | 2,076 |
| Wider margin on entry too | 1,831 | 2,038 | 2,076 |
| Smaller reversal | 1,833 | 2,041 | 2,076 |
| Larger reversal | 1,831 | 2,036 | 2,076 |
| Taper by distance or angle | 1,833 | 2,042 | 2,077 |
| **Spin, taper by outward rotation** | **1,833** | **2,043** | 2,077 |

On draw 572923, pair 13, start 20, Spin completed the hold at 28 instead of 40. On draw 33460029, pair 12, start 20, it finished at 27 after previously failing through 40. The [full summary](summary.json) gives comparisons with Recovery, including shorter and longer deadlines.

## Reproduce

```bash
python -m experiments.tempo.extra_report brake
python -m experiments.tempo.brake_report brake
python tools/artifacts.py fetch tempo-brake tempo-development tempo-pace
python -m experiments.tempo.extra_report brake --root results
python -m experiments.tempo.brake_report brake --root results
```

Replay all commands in the [simulation environment](../README.md#run-the-comparison). Remove `--verify-only` and set a fresh `--directory` to rerun the controllers.

```bash
for draw in 572923 33460029
do
  python -m experiments.tempo.brake --draw "$draw" --verify-only reverse margin catch open soft pull taper spin
done
```
