# How a path changes a push

[Download the 17-second video](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-paths.mp4) · [Static illustration](../../docs/assets/paths.svg) · [All commands and measurements](motion.json) · [How the model works](../../docs/method.md)

![Three pushers follow an upper arc, a straight line and a lower arc. All approach the same spot in free motion. Repeating the commands with a T in the way results in one clockwise turn and two counterclockwise turns.](../../docs/assets/fiber.gif)

## What the example shows

The dot on the T marks its center of mass. Imagine that our task is to turn the T clockwise. First we take the block out of the way. The three pushers finish at the same spot to within 0.02 table pixel. As far as the endpoint is concerned, there is little to choose between them. But the middle route is 73 pixels shorter.

Put the T in the middle and run exactly the same three command sequences. The straight path starts moving it after half a second. The upper arc comes back to the crossbar from above. The lower arc catches the stem. **Only the upper arc turns the block clockwise.** Fiber-JEPA makes this prediction from a synthetic starting image and the three proposed action sequences, before the physics replay.

| Route | First block motion | Predicted turn | Simulated turn | Block displacement |
| --- | ---: | ---: | ---: | ---: |
| Upper arc | 1.09 s | 31.4° clockwise | 31.2° clockwise | 25.8 px |
| Straight | 0.50 s | 8.9° counterclockwise | 9.4° counterclockwise | 97.8 px |
| Lower arc | 0.77 s | 77.9° counterclockwise | 77.3° counterclockwise | 47.2 px |

The ring marks the common endpoint **predicted under free motion**. Contact can move the pusher away from it. The straight route finishes about 8.4 pixels from the ring in the second replay. The dashed T marks the starting pose. The animation uses a 512-pixel table coordinate system. The [static figure](../../docs/assets/paths.svg) reports predictions in 224-pixel image coordinates. Multiply its distances by 512 / 224 to compare them with the table.

## What it establishes

This is an explanatory example with three designed proposals and one scene. We use the same commands as the original diagram from [the seed-0 model](../pusht-pro/lock.json). A cosine perturbation creates the two arcs. A [projection](../../fiber/anchor.py) gives all three plans the same predicted endpoint. The model rolls out 14 steps without seeing the simulation. The example illustrates how a planner can use those predictions. It does not evaluate the odds of success or imply that the full controller always fixes the pusher endpoint. The [registered transfer study](../transfer/README.md) tests planner performance with that endpoint free.

## Replay and verify

[Install Fiber-JEPA](../../README.md#try-it-on-cpu), then run these commands at the repository root. They check the simulator and model files against the original registry. The replay runs on CPU.

```bash
python tools/fetch_pro.py
python tools/checkout.py jepa-dojo
python -m tools.record_paths
python -m tools.plot_paths
```

[The recorder](../../tools/record_paths.py) executes three pairs of trials. In the free case the T stays at rest outside the path. In the contact case the T starts at the measured center. The [JEPA Dojo PyTorch simulator](../../THIRD_PARTY.md) resolves ten physical steps per command. The recorder checks the positions, velocities and block poses against the simulator's public step function after every action. The first block motion is the first 0.01-second sample more than 0.001 table pixel from the original center.

[The renderer](../../tools/animate_paths.py) only needs the saved [motion data](motion.json), Pillow, DejaVu Sans and FFmpeg with H.264 support. It slows down motion for readability. The displayed clock is simulation time. Install Matplotlib for its bundled fonts or pass `--fonts` with the directory containing `DejaVuSans.ttf` and `DejaVuSans-Bold.ttf`. Choose new output names to keep the included GIF unchanged.

```bash
python -m pip install -e '.[images]' matplotlib
python -m tools.animate_paths --gif reports/paths.gif --mp4 reports/paths.mp4
```

The `frames` column order in the JSON header applies to every numerical row. Each route has 141 physical samples, including the starting state, 14 normalized command pairs, 14 predicted free positions and 14 post-command contact forecasts. Angles are clockwise radians with the image y-axis pointing down.

The animation and original recorded results are by Thomas DiFiore, 2026, [CC BY 4.0](../../NOTICE). The published MP4 has SHA-256 `3d3dc4adbf7030f4c73cfd17307535b7c8cdcb92bd544c36e4de1f5e32c2d2e9`. Different font or encoder versions can change the media bytes.
