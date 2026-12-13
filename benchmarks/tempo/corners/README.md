# Recovering a part pressed into a corner

A fingertip can push from the front or the side. How can it push an object *away* from two walls if it cannot fit behind either side? A useful first move can actually press toward one wall. Sliding along a long face at the same time opens a gap at the opposite tip. The finger can then get behind that tip and push it out.

[Problem that prompted the study](../boundary/beam.md#a-wedged-l-in-the-lower-right) · [Sweep code](../../../fiber/tempo/sweep.py) · [Independent test protocol](protocol.md) · [Test registration](lock.json) · [Settings](settings.json) · [All starts](cases.csv)

## Compare the same push

[Download the interactive replay](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-corner-demo.html) and open it locally in a recent browser. Use **Zoom into corner** and step from move 12 to 15. The side gap grows from 15.4 to 50.2 units, enough for the 30-unit finger. The recovery rule steers through command 14. At 15 the regular planner takes over. The second example shows the one loss against early Ratchet by 80.

The [viewer](../../../experiments/tempo/corner_view.py) packages five controllers on all 320 development starts. It draws 1,600 archived trajectories in board coordinates. These overhead poses are for inspection only. The controllers receive the goal image and current camera view. All success indicators are computed from full-precision records before drawing.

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
python tools/artifacts.py fetch tempo-pin
python -m experiments.tempo.corner_report --pilot --root results
python -m experiments.tempo.corner_view --pilot --out reports/Fiber-JEPA-corner-demo.html
```

For physical replay and a new run, use the [Linux setup](../README.md#run-the-comparison) with the original Tempo weights. The evaluation replays every recorded action sequence and checks exact equality of all object poses, fingertip positions and velocities. Use a new output directory for a new comparison.

```bash
python tools/artifacts.py fetch tempo-models
python -m experiments.tempo.slide_test --replay results/tempo-pin/slide.npz
python -m experiments.tempo.wedge_test --replay results/tempo-pin/wedge.npz
python -m experiments.tempo.corner_trial --verify-only $(python -c 'from experiments.tempo.corner_trial import RULES; print(*RULES)')
python -m experiments.tempo.corner_panel run --directory results/my-corners
python -m experiments.tempo.corner_panel replay --directory results/my-corners
```

The [case audit](../../../experiments/tempo/corner_report.py) reconstructs the test from the registered seed. Each case row records the first entry, first completed hold, first full clearance, number and onset of overrides, and first command different from continued planning. Command indices are one-based and −1 indicates no such event. The override totals cover the entire 80-step trace even if success was reached earlier.
