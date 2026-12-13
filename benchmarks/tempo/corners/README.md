# Recovering a part pressed into a corner

A fingertip can push from the front or the side. How can it push an object *away* from two walls if it cannot fit behind either side? A useful first move can actually press toward one wall. Sliding along a long face at the same time opens a gap at the opposite tip. The finger can then get behind that tip and push it out.

[Problem that prompted the study](../boundary/beam.md#a-wedged-l-in-the-lower-right) · [Sweep code](../../../fiber/tempo/sweep.py) · [Independent test protocol](protocol.md) · [Test registration](lock.json) · [Settings](settings.json) · [All starts](cases.csv)

The [isolated recovery test](gap/README.md) shows what happens if no planner follows a handoff. A full gap may still require the next push.

The [pressure and slide comparison](rescue/README.md) follows the full planner on 640 selected starts. It also checks why most of the remaining time can go to repeated attempts.

On [5,120 fresh corner starts](handover/README.md), handing control back to the planner after one maneuver raised success at 80 from 96.23% to 97.27%. [Schedule and source digests](handover/lock.json).

[Suppressing a second maneuver](reclaim/README.md) gave the ordinary planner more time and improved 598/640 to 617/640 on the selected development starts.

## Compare the same push

[Download the interactive replay](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-corners.html) and open it locally in a recent browser. Use **Zoom into corner** and step from move 12 to 15. The side gap grows from 15.4 to 50.2 units, enough for the 30-unit finger. The recovery rule steers through command 14. At 15 the regular planner takes over. The second example shows the one development loss against early Ratchet by 80. For a new failure, switch to **Independent**, pair 40, start 0 and fit 0. Ratchet finishes at 75. Sweep never opens a full gap. The planner alone finishes at 37.

The [viewer](../../../experiments/tempo/corner_view.py) includes five controllers on all 320 development starts and all 2,560 independent starts across three fits. It draws 40,000 archived trajectories in board coordinates. These overhead poses are for inspection only. The controllers receive the goal image and current camera view. All success indicators are computed from full-precision records before drawing.

## Independent test

**Sweep completed 7,477 / 7,680 holds by move 80 (97.36%)**, compared with **6,332 / 7,680 (82.45%)** for Ratchet. Both could intervene at the first move. The difference was +14.91 percentage points with a paired 95% interval of **+9.38 to +20.73**. Sweep recovered 1,307 misses and gave up 162 successes. The two methods both solved 6,170 and both missed 41. Sweep led on 50 shape and camera pairs, tied on seven and trailed on seven. [Protocol fixed before evaluation](https://github.com/tomdif/FiberJepa/blob/abdcea2/benchmarks/tempo/corners/protocol.md) · [Every trial](test.csv) · [Counts by pair and fit](test.json) · [Trace inventory](../../artifacts/tempo-corners.json) · [Full records](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-corners.zip).

The 38,400 trials use 64 new shape and camera pairs, each with 40 puzzles, three fits and five controllers. The interval uses 50,000 paired resamples of whole shape and camera pairs. All other comparisons below are descriptive. The 80-command result measures the contribution of a hand-written recovery rule combined with an image-driven planner. All arms have the same learned weights and planner budget.

### The advantage comes late

At the original 25-command budget, immediate Sweep took enough time to forfeit quick solutions. The planner on its own reached **5.00%**, immediate Ratchet **2.89%** and immediate Sweep **1.20%**. Sweep's advantage over both emerged by 50. A long recovery horizon is a different capability from fast task completion.

| Controller | 25 | 30 | 35 | 40 | 50 | 60 | 70 | 80 | By 80 | Mean moves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Planner alone | 384 | 1,408 | 2,901 | 3,498 | 3,949 | 4,143 | 4,268 | 4,343 | 56.55% | 55.32 |
| Ratchet from 1 | 222 | 711 | 1,325 | 1,769 | 3,960 | 5,198 | 5,893 | 6,332 | 82.45% | 53.61 |
| Sweep from 1 | 92 | 414 | 1,289 | 2,381 | 5,945 | 6,938 | 7,345 | 7,477 | 97.36% | 45.49 |
| Ratchet from 17 | 384 | 1,408 | 2,901 | 3,489 | 3,872 | 4,487 | 5,303 | 5,967 | 77.70% | 52.53 |
| Sweep from 17 | 384 | 1,407 | 2,890 | 3,463 | 4,233 | 5,085 | 6,113 | 6,894 | 89.77% | 49.56 |

The mean counts each miss as 81. A success is the first completed ten-sample hold. The two late routines issued exactly the same first 16 actions as the planner. At 80, Sweep from 17 beat Ratchet from 17 by 927 holds (+12.07 points, 1,307 gained and 380 lost). Keeping the ordinary opening preserved the short-budget count. It also left less time to escape later.

### Opening a gap

The simulator lets us measure clearance after the fact. The table shows how many trials achieved at least a fingertip diameter on one of the two axes and how often a recovery routine took over. Each row represents 7,680 trials. Overrides count all 80 steps, including any after success.

| Controller | Clear by 16 | By 25 | By 40 | By 60 | By 80 | Used recovery | Commands overridden |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Planner alone | 3,294 | 3,762 | 4,138 | 4,336 | 4,427 | 0 | 0 |
| Ratchet from 1 | 1,481 | 2,692 | 5,301 | 6,356 | 6,600 | 6,094 | 206,188 |
| Sweep from 1 | 1,659 | 4,837 | 7,117 | 7,494 | 7,525 | 7,680 | 179,186 |
| Ratchet from 17 | 3,294 | 3,715 | 4,398 | 5,996 | 6,559 | 3,574 | 131,534 |
| Sweep from 17 | 3,294 | 3,731 | 5,175 | 6,978 | 7,370 | 4,298 | 120,637 |

Of the 203 immediate Sweep misses, 155 never achieved a full gap and 48 cleared but failed the hold. Immediate Sweep solved 2,492, 2,493 and 2,492 of 2,560 puzzles for fits 0, 42 and 3072. It finished every trial on 44 pairs. Pair 40 had just **45 / 120** successes and contributed 75 misses. Among the 2,560 unique puzzles, 2,487 worked for all three fits, 64 failed for all three and nine were mixed. A new model fit alone looks unlikely to cure those failures.

The run replayed the recorded commands against the physics engine. During a separate development edit I briefly overwrote a source file covered by the registration. I restored and verified the original and repeated every nearby batch from a clean process. All arrays matched for the 1,200 corner trials checked around that time. See the [timing, file hashes and replay receipts](../recheck.md). Those additional checks count zero times in the estimates.

## What went wrong after the slide?

In [1,999,125 short physics experiments](forks/README.md) we tested alternative slides and pries from the actual states reached in fit 0. Only 18 of the 65 original misses that reached a first pry could open a finger-width gap with any of the 525 alternatives from that point. These diagnostic runs used the simulator state and do not count toward the score. Any recovery rule informed by these trials needs fresh evaluation.

## Development results

We used the same **320 deliberately tucked starts** throughout development. Each starts with a different fingertip placement, object pose and goal. The starts are grouped by eight shape and camera pairs. These results are exploratory. We tried 27 configurations with fit 0, for 8,640 attempts, and used their results to choose the controller.

| Recovery | By 25 | By 40 | By 60 | By 80 | Reached a diameter of clearance by 80 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Continue planning | 12 | 134 | 154 | 165 | 166 |
| Ratchet from move 1 | 7 | 75 | 230 | 259 | 262 |
| Sweep, short slide limit (`drive`) | 1 | 61 | 295 | 307 | 309 |
| Sweep, longer limit (`long`) | 1 | 61 | 294 | 317 | 319 |
| Sweep, earlier handoff (`clear`) | 3 | 102 | 301 | 317 | 319 |
| Ratchet from move 17 | 12 | 134 | 188 | 258 | 277 |
| Sweep from move 17 (`sixteen`) | 12 | 132 | 209 | 294 | 317 |

The early Sweep rule won 59 starts and lost one against early Ratchet at 80. It also spent enough time repositioning to miss some quick solutions. By 25 the ordinary planner had solved 12 starts against Sweep's three. A user with a very short deadline has a good reason to defer the override. Wall clearance is a separate geometric diagnostic. All policy scores require the same position, orientation and ten-frame hold as [Tempo](../protocol.md).

[Every development attempt](development.csv) · [All counts](development.json) · [Configuration list](../../../experiments/tempo/corner_trial.py) · [Commands, poses and probes](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-pin.zip) · [Checksums](../../artifacts/tempo-pin.json)

## What the physics probes tell us

These two experiments start from positions we set using exact object geometry. They guide the design. During evaluation the controller estimates the geometry, angle, room and gaps from RGB.

- **Sliding.** On eight pilot outlines we chose a face, a contact point, inward pressure and speed along the bar. We repeated each on 48 starting poses, for 138,240 ten-command trials. With full inward pressure, contact at 30% of the accessible stretch on the second bar and lateral input 0.10, the largest gap increase during a trial averaged about 9.9 board units. Pressing on the other bar with the same settings gave about 4.6 units. A steady slide can run out of surface. The controller watches the end and repositions on the same face.
- **Getting underneath.** After the slide, how wide must the gap be to start the next push? We tried 133,120 nine-command sequences from idealized positions beside the wall. A unit drive with no lateral input cleared a finger diameter in about 32% of trials at a gap of 11 units, and 92% at 18. The fingertip itself has diameter 30. The opening can grow as the round tip wedges underneath. A 30-unit gap need not exist at the start.

[Probe results and axes](probes.json) · [Sliding experiment](../../../experiments/tempo/slide_test.py) · [Wedge experiment](../../../experiments/tempo/wedge_test.py)

## Reproduce

Run the compact checks on CPU from the repository root. The full development audit verifies the download, computes the position and angle tests directly from the trajectories, checks any unchanged action prefixes and reconstructs the two probe tables. The cross-platform calculation of the sliding probe has absolute tolerance `1e-12` board units for floating-point differences in generated gaps. Every saved file has an exact byte digest.

```bash
python -m experiments.tempo.corner_report --pilot
python -m experiments.tempo.corner_panel verify
python -m experiments.tempo.corner_report
python tools/artifacts.py fetch tempo-pin tempo-corners
python -m experiments.tempo.corner_report --root results
python -m experiments.tempo.corner_view
python -m experiments.tempo.corner_report --pilot --root results
python -m experiments.tempo.corner_view --pilot --out reports/Fiber-JEPA-corner-demo.html
```

For physical replay and a new run, use the [Linux setup](../README.md#run-the-comparison) with the original Tempo weights. The evaluation replays every recorded action sequence and checks exact equality of all object poses, fingertip positions and velocities. Use a new output directory for a new comparison.

```bash
python tools/artifacts.py fetch tempo-models contour-models
python -m experiments.tempo.corner_panel replay
python -m experiments.tempo.slide_test --replay results/tempo-pin/slide.npz
python -m experiments.tempo.wedge_test --replay results/tempo-pin/wedge.npz
python -m experiments.tempo.corner_trial --verify-only $(python -c 'from experiments.tempo.corner_trial import RULES; print(*RULES)')
python -m experiments.tempo.corner_panel run --directory results/my-corners
python -m experiments.tempo.corner_panel replay --directory results/my-corners
```

The [case audit](../../../experiments/tempo/corner_report.py) reconstructs the test from the registered seed. Each case row records the first entry, first completed hold, first full clearance, number and onset of overrides, and first command different from continued planning. Command indices are one-based and −1 indicates no such event. The override totals cover the entire 80-step trace even if success was reached earlier.
