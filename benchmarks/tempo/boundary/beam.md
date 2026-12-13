# Can a different first push save a command?

We restarted a search from the initial state of all 96 puzzles without a 25-command solution in our [first hindsight study](README.md). Starting fresh and refining promising paths recovered **two more**. Both had previously taken 26 commands. We now have a working sequence for **1,026 of 1,120 starts (91.61%)** under the strict limit. Of those, 988 were actual successes of Tempo fit 0 on this familiar development set. The remaining 38 are opportunities for improvement identified after seeing the results.

[Compact records](beam.json) · [All commands and poses](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-beam.zip) · [Search code](../../../experiments/tempo/beam.py) · [Regrade](../../../experiments/tempo/beam_report.py)

## Branching from reset

The [search](../../../experiments/tempo/branches.py) has true states, the goal pose, the contact simulator and knowledge of which trials failed. It never supplies training targets or online advice. For each of the 96 starts, keep 4,096, 8,192 or 12,288 partial sequences at each depth. Expand 24 moves from each, favoring different poses, contact positions and approaches. Score near-target branches by replaying the entire sequence plus a brake. Finally combine 72 partial paths per width and run 120 rounds of local improvement. The standard grader still requires ten consecutive successful post-command poses.

| Search | Solved / 96 | Pair, start (zero-based) |
| --- | ---: | --- |
| 4,096 branches | 0 | — |
| 8,192 branches | 1 | 13, 37 |
| 12,288 branches | 0 | — |
| Local improvement | 2 | 13, 37 and 22, 11 |
| Distinct solutions | **2** | |

Each width uses a different random seed. A larger beam can drop a good branch. The retained paths cannot establish a minimum time or rule out other solutions. In `beam.json` each `hold` is the command that completes a hold, or −1. Each `gap` is the smallest factor by which the two tolerances would have to be scaled together to accept a ten-frame window. Both new paths finish on command 25. For the second path the gap is 0.9874, just inside tolerance.

## A wedged L in the lower right

Pair 17, start 24 was the only puzzle still unresolved at 34 commands. The fingertip starts across the table, and neither gap behind the two arms can admit the full fingertip. A productive first push can briefly move the shape **away** from its goal. The finger turns one tip against the wall, travels around the free end and gets under the lifted arm. A straight push at the center tends to jam it tighter.

Five independent searches with more time found sequences that finished in 41, 40, 40, 41 and 43 commands. The [shortening experiment](../../../experiments/tempo/wedge.py) took each sequence's first 32 commands, tried dropping one at every position with and without redistributing that impulse, refined the results and repeated down to 21 entry commands. Four paths worked by command 40, one by 39. None of these shorter trials worked by 38. This is one case selected for difficulty.

**How forgiving are those solutions?** We perturbed every command of all ten successful replays, including the stop, without feedback. Gaussian perturbations on each axis were independent across commands, then clipped to the legal action interval [−1, 1]. Each path got 512 trials per noise scale. Scales reuse the same random draws and paths of the same horizon can share them.

| Noise SD per axis | Successful / 5,120 | Fraction |
| ---: | ---: | ---: |
| 0.0001 | 2,760 | 53.91% |
| 0.001 | 366 | 7.15% |
| 0.005 | 91 | 1.78% |
| 0.01 | 16 | 0.31% |

The shortest route survived just 12 of 512 trials at 0.001. A different 40-command path survived 90. These are counts of noisy replays of the same jam. They measure sensitivity of open-loop commands in this simulator, with no inference about real robot noise. The useful part to transfer to a controller is the sequence of contact sides. An image can tell it whether the first pivot actually opened the gap.

## Verify

The compact check runs without Warp. The second check reads and hashes the full new records and recomputes all clean holds from the saved poses. The final two commands require the [GPU environment](../README.md#run-the-comparison), replay all 25-command trajectories and the corner physics, then repeat the noise test. The release retains the noise counts and random seeds, without the 20,480 perturbed trajectories.

```bash
python -m experiments.tempo.beam_report
python tools/artifacts.py fetch tempo-beam tempo-boundary
python -m experiments.tempo.beam_report --root results
python -m experiments.tempo.branches --physical
python -m experiments.tempo.wedge --verify-only
```

For new searches, run in a clean directory under the same GPU environment. The following commands read the earlier boundary results and create the candidate records.

```bash
python -m experiments.tempo.branches --directory results/new-beam --physical --generate
python -m experiments.tempo.beam --directory results/new-beam
for seed in 1 2 3 4; do
  python -m experiments.tempo.beam --directory results/new-beam --seed "$seed" --width 12288 --max-entry 32
done
python -m experiments.tempo.wedge --folder results/new-beam
```
