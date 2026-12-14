# Why a pickup succeeds after the short deadline

**By command 15 all 150 trajectories had registered gripper contact, but only 29 had lifted the cube by a centimeter.** The median gap from cube center to goal was still 9.46 cm. The simulator grades a pickup only when that distance falls below 4 cm. This explains the [reversal against H-JEPA](../turn_return/limits.md) at the earlier deadline.

These are the 50 public Cube goals and three previously released Unified fits with revised timing and the boundary penalty. The original policy planned from images. We reopened the exact command files after the comparison and recorded physical measurements during a new replay. These measurements were never passed to the model.

[Every recorded step](replay.csv) · [Distributions and hashes](diagnosis.json) · [Source commands](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-clock.zip) · [Analysis and simulator replay](../../../experiments/shared/pickup_replay.py)

## Where do the moves go?

The median command of minimum hand height was 12. First nonzero gripper contact came at 13, the first centimeter of ascent at 17 and first success at 22. The earliest success was 17, the last was 26. A nonzero sensor reading does not establish a secure grasp. The ascent measurement is relative to the recorded cube height after the first command.

| By command | Registered contact | Raised at least 1 cm | Median distance to target |
| ---: | ---: | ---: | ---: |
| 5 | 0 | 0 | 10.19 cm |
| 10 | 9 | 0 | 10.20 cm |
| 12 | 62 | 0 | 10.07 cm |
| 13 | 101 | 5 | 10.02 cm |
| 15 | 150 | 29 | 9.46 cm |
| 17 | 150 | 99 | 8.20 cm |

## Can the same commands work sooner?

Take the successful recordings and replay them from the same starts with altered timing. Add adjacent command vectors, pad a final single command with zeros and clip each coordinate to its permitted range. This initially preserves displacement for an ideal incremental actuator under unsaturated motion. The simulator includes control dynamics, saturation and contact. The endpoint, grasp and final state can all change.

| Playback of completed plans | Success by 15 | Success before commands ran out | Median first contact |
| --- | ---: | ---: | ---: |
| Original | 0 | 150 | 13 |
| Merge the first 10 commands into 5 | 54 | 142 | 8 |
| Merge every pair and cap each coordinate at 0.8 | 39 | 39 | 7 |
| Merge every pair with the native bound of 1 | 100 | 100 | 7 |

The fifty failures of the last rule matter. Faster execution made some pickups possible by move 15 and lost other pickups. These replays borrowed commands that originally depended on later images. They stop as soon as the saved commands run out. They describe the physics of changing the timing and **cannot count as policy scores**. A deployable version must choose its pace using only information already available.

## Reproduce

The first command uses the committed records alone. For a native replay, use the [H-JEPA environment](../../hjepa/README.md), fetch the original logs and reload the same public goals.

```bash
python -m experiments.shared.pickup_replay verify
python tools/artifacts.py fetch unified-clock
source scripts/hjepa_env.sh
python -m experiments.shared.pickup_replay replay
```
