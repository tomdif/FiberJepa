# Learning contact grip from the last push

[Experiment design](design.md) · [Code](../../experiments/slip/) · [All groups](practice.json) · [Archive index](../artifacts/slip-practice.json) · [Download training measurements](https://github.com/tomdif/FiberJepa/releases/download/research-v1/slip-practice.zip)

The [held-out forecast check](forecast.md) found grip information in memory after a push. Adding tangential impulse supervision to the normal-only model raised R² from 0.866 to 0.887. Its advantage on future pose accuracy was much smaller.

In the [calibration swap](swap/README.md), the same visual model reached 2.02 error nine actions ahead with its own history and 2.12 with a history from another start at the same grip. Using a different grip raised the latter error to 5.90. The current image-derived pose and next nine commands were held fixed.

In [a second task with a different shape and camera](calibration/README.md), carrying over visual evidence gained 43 successes at the same grip and lost 265 when grip changed. Fading the estimate as new motion arrived reduced this loss to 66. [Checking agreement](compatible/README.md) reduced it to ten, with a smaller gain when grip stayed the same. On [fresh job pairs](continuity/README.md), the same selective rule gained 0.26 points with unchanged grip and lost 0.28 when grip changed. The equally weighted comparison missed its threshold for benefit.

On the [development test](pilot/README.md), visual memory raised changed-grip success from 80.51% to 84.96% relative to the same mixed practice without memory. Adding both impulse targets reached 85.08%. The small difference was inconclusive.

[Waiting for motion](trust/README.md) before trusting the impulse predictor tied the best learned switch at 2,191 of 2,560 changed grips, 13 more than correcting from the outset. The interval includes zero.

The [registered comparison](transfer/protocol.md) found a **4.18-point gain** from visual memory at new grips. [All 291,840 trials](transfer/README.md) cover 18 trained models on 5,120 new puzzles and 256 new friction values. [The settings](transfer/settings.json), [grips](transfer/grip.json), [poses](transfer/cases.csv) and [hashes](transfer/lock.json) fix what each version sees. The six training conditions share a frozen Tempo backbone. Use the [first six fits](../artifacts/slip-fits.json) and [two additional seeds](../artifacts/slip-repeats.json) or repeat the training schedule below after building the [practice data](design.md).

```bash
for seed in 42 3072; do
    python -m experiments.slip.fit static visual pressure shear motion label --seed "$seed" --out models/slip-repeats
done
```

## Can the effects of grip be seen?

Yes. In the held-out practice groups, the same commands led to a mean final position difference of **36.15 image pixels** at the lowest grip and **39.83 pixels** at the highest, relative to the original setting. A target circle has a radius of 8.75 pixels after alignment. The 0.3 comparison is a replay check. Every measured pose in that replay was identical to its original.

| Coefficient | Pushes with fingertip load | Near friction limit | Pushes with wall load | Mean center change in pixels | Mean angle change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.025 | 97,683 | 84.8% | 9,638 | 36.15 | 49.99° |
| 0.125 | 103,326 | 67.4% | 9,414 | 26.86 | 40.16° |
| 0.3 | 115,215 | 46.6% | 8,510 | 0.00 | 0.00° |
| 0.55 | 105,068 | 33.8% | 15,119 | 28.09 | 44.32° |
| 1.05 | 99,395 | 21.7% | 17,443 | 39.83 | 57.37° |

Each row contains 12,288 sequences of 21 commands, on 64 shape and camera pairs. We reuse the exact start and command sequence across the rows. One command can have both kinds of contact. Every sequence made fingertip contact at least once. The percentage is conditional on positive fingertip load. For each command, we sum the absolute tangential impulses and divide by summed normal impulses. We classify ratios at or above 95% of the coefficient as near the friction limit, with a denominator floor of 0.000001. A large ratio can be consistent with sliding. The images alone cannot measure the applied forces.

We compare the final observation with the final observation at coefficient 0.3. These are accumulated changes of the observed pose along an open-loop sequence. They are neither task scores nor prediction errors. A planner allowed to change its later commands could correct the displacement.

## Would a different push have worked?

After seeing one push, a [learned correction](counter/README.md) reduced error on other paths by 25.98%. Its choice of path succeeded 44.73% of the time against 44.13% with visual memory alone. The motion-only control scored 44.74%. See the [frozen comparison](counter/lock.json), [development scores](counter/development.json) and [30 trained models](../artifacts/counter-models.json).

## Audit

The new archive stores 320 groups under `data/slip`. For each group `after` contains the next six visual coordinates for every command, `impulse` contains four training labels and `drift` contains the three worst differences between the original and instrumented solver states. Across all **6,451,200** transitions each difference was zero. Use the corresponding `tempo-tournament` file for the starting coordinates and command sequence. The [meter](../../experiments/slip/meter.py) checks the pinned upstream source before compiling a temporary copy. In the online controller the original RGB sensor supplies every new observation.

```bash
python -m experiments.slip.profile
python tools/artifacts.py fetch slip-practice tempo-tournament
python -m experiments.slip.collect --verify-only
python -m experiments.slip.profile --root data/slip
```
