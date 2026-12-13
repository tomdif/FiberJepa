# Compare a push on the same start

[Download the offline viewer](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-turns.html) and open the file in a browser. It includes every attempt from the [15-controller study](../benchmarks/shared/turn_return/README.md), with all three fits. No model files, network access or installation are needed. The download is 25,831,093 bytes with SHA-256 `c6ff47a0c177c7e48422fd671efea8bf2d54e1fb9cd32f2a8dd3d6847de7c282`.

Try **Unified + boundary** against **Unified**, with both at five moves per image. Keep run 1 and use the case number to jump between 769 and 768. The first comparison favors adding the boundary cost. The second favors leaving it out. Both successes come at command 89. Switch the outcome filter to see all the reversals, including cases where neither solves the task. The aggregate counts always include every outcome in the selected motion group and run.

### What is on screen?

A fingertip pushes a T. The small ring and dashed T show their targets. The position readout combines all four coordinate errors in one Euclidean norm. To solve a case, that distance must fall below 20 board units while the angle error is below 20°. Each panel freezes at first success or command 90. The bottom ticks show camera observations, the extra dark rim means contact in the preceding step, and a triangle at the edge marks a center outside the image.

The viewer uses measured poses from a separate replay, with every command retained. It displays up to ten commands per second at normal speed. The original physics engine determines contacts and outcomes. No interpolated frames, simulator observations or score displays feed back into planning.

### Reproduce the viewer

Install the [simulation environment](../benchmarks/shared/unified.md). Run these commands from the checkout root. Reconstructing the poses from recorded controls requires the simulator and original motion draw. It needs neither a training GPU nor any policy weights.

```bash
python tools/artifacts.py fetch unified-turn
python -m experiments.shared.turn_return independent
python -m experiments.shared.turn_report --raw results/shared/turn-return
python -m experiments.shared.turn_view generate
python -m experiments.shared.turn_view verify
python -m experiments.shared.turn_export
```

The output is `output/visualizations/Fiber-JEPA-unified.html`. Rendering checks the simulator's object polygons, fingertip radius, reset pose, action digests and joint first-hit time against the [ledger](../benchmarks/shared/turn_return/outcomes.csv). The exporter checks those first-hit times again before rounding the coordinates to 1/16 board unit and angles to 1/4096 radian. It packs the deltas between frames with signed variable-length coding. The original grade is stored separately.

To test the exported file with a local Chrome installation, make `playwright-core` available to Node and run the following. The browser exercises the controls at six viewport widths, then decodes all 45 fit and controller combinations. The Python check compares a digest of all **2,774,513** frame records including initial poses and contact flags against the independent simulator replay.

```bash
node viewer/check.cjs
python -m experiments.shared.turn_frames
```
