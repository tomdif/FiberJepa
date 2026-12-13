# Does the finger get stuck during the slide or the pry?

When an L is pressed into two walls, the finger can first slide it sideways and then drive under a tip. Which part is worth improving? We replayed two moments of the [completed corner test](../README.md#independent-test) with different short sequences. Changing the pry opened a gap much more reliably in the overall sample. On the starts the full controller actually missed, however, most failures resisted even the best choice in hindsight at that moment.

**These are privileged physics probes.** Each begins from the simulator state in the recorded trial. The only outcome is whether the object moves at least a finger diameter away from one of the two walls during the probe. We give no task credit for doing this. Some forks from late in the episode run past the original deadline. No fork changes the published controller score. The 64 groups have now been examined and are development data for any new recovery rule.

## Two different tests of the same 2,560 starts

For fit 0 with immediate Sweep, take the moment just before the first command of each type. The first slide occurred in 2,189 runs and the first pry in 2,557. Some fingers had enough initial space to go straight to a tip. Three never reached the pry. The two sets overlap, and the motion during one fork never feeds into another. Counts below use 30 board units as the clearance threshold.

| Fork | Starts | Repeat one action | Best common sequence | At least one sequence |
| --- | ---: | ---: | ---: | ---: |
| 16 moves from first slide | 2,189 | 92 | 303 | 418 |
| Same, only original misses | 68 | 8 | 14 | 22 |
| 8 moves from first pry | 2,557 | 1,183 | 2,487 | 2,496 |
| Same, only original misses | 65 | 7 | 13 | 18 |

Each row selects the best common sequence within its own subset. The last column allows a different sequence for each example with hindsight. The repeat control holds the original first command for every step. Ordinary Sweep changes its commands with the image and can hand control back to the planner. The repeat control therefore cannot estimate Sweep's actual performance.

- **Slide.** One sequence maintained full inward pressure and slowed lateral movement from 0.125 to 0.065. It opened 232 additional gaps and lost 21, a net gain of 211. But on pair 40 this same change went from 8 clearances to zero in the 34 applicable runs. A different common sequence opened 12. Speed 0.085 did best for the more modest thresholds of 18 and 21 units in the pooled data.
- **Pry.** Press in with full force and push toward the adjacent wall at 0.5 for two commands, then reverse the sideways push to 0.1 away for six. This opened 1,304 more gaps than continuing to press in the initial direction, without losing a clearance in this sample. It opened 13 gaps on original misses compared with seven by repetition. At most 18 of those 65 cases could open a full gap using any of the sampled pry sequences. Shortening the time spent on stalled contacts or changing the earlier approach may matter more on the remaining 47.
- **Limit.** None of the counts establishes physical impossibility, an optimal controller or an independent improvement. Opening a gap can even make later alignment harder. Full feedback runs must score position, angle and duration of the hold.

## Released evidence

The [slide program](../../../../experiments/tempo/slide_fork.py) uses five normal strengths, 15 lateral rates and four schedules for 656,700 forks. The [pry program](../../../../experiments/tempo/pry.py) uses seven strengths, 15 lateral rates and five schedules for 1,342,425 forks. Conditions that coincide are retained as controls. Each archive contains source rows and command numbers plus the finger position, velocity and object pose after every command. The signed commands are generated from the source controller's first action by the `alternatives` function in each program.

| Stage | Counts | Controls | Per-source responses | Raw traces |
| --- | --- | --- | --- | --- |
| Slide | [JSON](slide.json) | [300](slide-controls.csv) | [2,189](slide-responses.csv) | [Manifest](../../../artifacts/tempo-slide.json) · [ZIP](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-slide.zip) |
| Pry | [JSON](pry.json) | [525](pry-controls.csv) | [2,557](pry-responses.csv) | [Manifest](../../../artifacts/tempo-pry.json) · [ZIP](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-pry.zip) |

In each response string, character `k` gives the largest threshold reached under zero-based control index `k`. Code 0 is below 18, 1 means at least 18, 2 means at least 21 and 3 means at least 30. The [auditor](../../../../experiments/tempo/corner_forks.py) reconstructs each response string from the physical poses and checks the original trajectory until commands diverge. Repeated commands reproduced the archived states exactly over 14,457 matching steps for slides and 6,888 for pries. We also replayed every fork on the GPU, comparing all saved states.

The [phase reconstruction](../../../../experiments/tempo/finger_trace.py) independently ran Sweep against the recorded image measurements on CPU. It agreed on every start and first action index, and on every override flag. The largest absolute deviation in any checked command component was 0.000663. This is a phase and tolerance check. The separate physical replays used the archived commands.

## Reproduce

```bash
python -m experiments.tempo.corner_forks slide pry
python tools/artifacts.py fetch tempo-corners tempo-slide tempo-pry tempo-models
python -m experiments.tempo.corner_forks slide pry --traces results --phase
```

Use the [original Linux and CUDA environment](../../../../docs/push-t-pro.md#2-prepare-a-linux-environment) for physical replay.

```bash
python -m experiments.tempo.slide_fork --verify-only
python -m experiments.tempo.pry --verify-only
```
