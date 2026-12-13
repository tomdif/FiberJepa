# Fiber-JEPA Shared

**One 3,008,653-parameter policy** controls four simulators. It uses the same weights, 225 path forecasts per decision and five-command feedback for navigation, reaching, cube manipulation and planar pushing. A global model proposes commands. A second predictor tracks two regions of the image, one that tends to follow commands and another that can move through interaction. Both are parts of one checkpoint.

[Download seed 0](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-policy.zip) · [SHA-256 manifest](../artifacts/shared-policy.json) · [Inference code](../../fiber/shared/policy.py) · [Search](../../fiber/shared/passage.py) · [Example](../../examples/shared.py) · [Unit tests](../../tests/test_shared_tracker.py)

[Public comparison across three fits](familiar.md) · [First report](familiar-first.md) · [Independent check](confirmation/README.md)

## Try the model

Run from the repository root with Python 3.11 or later. The example needs no archive data or simulator.

```bash
python -m pip install -e ".[contour]"
python tools/artifacts.py fetch shared-policy
python -m examples.shared
```

| Current image | Goal image |
| --- | --- |
| ![Fingertip below and to the right of a tilted T](arrangements/first.png) | ![T moved toward upper left while the fingertip returns](arrangements/last.png) |

This is [practice task 128](arrangements/README.md), the first return example. The grey block must move even though the blue fingertip starts near its own destination. The green marking appears in both frames. It is the second image that specifies the goal. The example loads two PNGs and prints the first five commands. A complete trial needs fresh images from the environment.

```python
from fiber.shared.policy import Session, controller

agent = controller("models/shared/tracker_shared_full_0_local.pt", device="cpu")
episode = Session(agent, goal_rgb, actuators=2)
commands = episode.advance(current_rgb)
# After the simulator executes this block, provide the next observation.
next_commands = episode.advance(next_rgb, executed=commands)
```

Inputs are H × W × 3 uint8 RGB. The policy resizes images to 112 × 112 and pads action history to five coordinates. The adapter discards unused control outputs only after planning. A fresh session starts with zero history unless five earlier actions are supplied via `past`. Supply the commands actually executed if the actuator changed them. Each session should end at success or after 50 commands on this benchmark. This software has only been tested in simulation and on offline data.

## What changed?

The [earlier pooled model](base.md) often brought the fingertip to the right position while leaving the block behind. Linear endpoint control alone cannot tell whether two paths have the same effect on an object.

1. **Find what moves.** A shared palette fitted to 768 training images gives 24 soft regions. Their area, center, spread and angular moments describe each frame. The [attention model](../../fiber/shared/roles.py) learns from correlations between changes in those measurements and the recorded commands. It selects two distinct regions. A robust fit estimates the effect of a command across three time steps. The [orientation estimate](../../fiber/shared/parts.py) combines second and third angular harmonics. There is no table of named objects, colors or angles per environment.
2. **Predict contact from pixels.** The [motion network](../../fiber/shared/interaction.py) predicts displacement, turn and a 32-dimensional future code in the moving region's frame. It trains on individual transitions followed by five-step sequences. It can be rolled forward 25 times to estimate what alternative approaches will do. The state variables are derived from images. Their geometric interpretation and the locality of contact are design assumptions.
3. **Make alternative routes.** The first round has the inverse controller's proposal, 32 smooth variations, 16 detours and 80 paths through intermediate points. The latter allocate time according to the estimated length of each leg. A saved suffix can replace one smooth variation. Another 96 proposals refine the best four. Every proposed alternative is projected to bounded controls with the same per-axis sum as the current base. This preserves a linear estimate of the endpoint. Impacts and inertia change real endpoints.
4. **Use a new observation.** The policy executes a five-command block, then measures the change. A 25-command plan shortens through 20, 15, 10 and 5 before starting another cycle. At elapsed time 35 or later it can increase the difference between the commands for moving to the goal and for staying put. At time 45 it can add effort on axes where repeated requests failed to produce the expected change. These adjustments precede the projection. If the controlled region disappears off screen, a separate visibility check can replace the selected action with a probe toward the image interior.

All tasks use both prediction modules and the same decision rule. They can be distinguished from appearance or control history. A learned reliability score controls how much to use the regional forecast. In practice its effect is strongest in PushT. This is an important inductive bias. The system is trained in stages, includes engineered image processing and uses supervised action imitation as well as joint embedding prediction.

## Which variant is fixed?

We selected the seed-0 development configuration called `offset`. The deployment rule is [`PRIMARY`](../../fiber/shared/policy.py). Keep the same configuration for fits 0, 42 and 3072. The larger [FiberOne](one.md) alternative uses a learned flow and paired interventions. The released primary instead uses demonstration images and controls alone. It has 2,861,448 parameters in the global model, 44,705 in attention and calibration, and 102,500 in local prediction. Counts exclude buffers and proposals.

For the [public rerun](../../experiments/shared/standard.py) use the same four tasks and all draws from the [E5 feedback comparison](peer.md). Score the original 300 starts per task with five earlier commands when available, then remove the earlier commands on exactly those starts. Score the 50-start cold panel separately. Compare the full policy, the earlier `paths` rule and the released INTACT E5 Direct actor, all with five-command feedback. Preserve the original E5 trials and all preceding results. The public panels are familiar. They do not select the rule for any later evaluation.

## Reproduce a fit

Follow the [standard data setup](../../docs/standard.md#environment-and-data). Use the [restricted split](design.md). Obtain the split files using `python tools/artifacts.py fetch clear-models`. Then run the following on a machine with sufficient device memory. The original setup used an A100 with 80 GB.

```bash
source scripts/env.sh
for task in tworoom reacher cube pusht
do
    python -m scripts.small_rgb "$task"
done
python -m experiments.shared.palette
python -m experiments.shared.fit --variant full --seed 0
python -m experiments.shared.parts_cache
python -m experiments.shared.roles --seed 0
python -m experiments.shared.local_fit --seed 0
python -m experiments.shared.combine models/shared/shared_full_0.pt
```

The caches use 1,337,626 frames from 11,993 episodes. The global model trains for 32,000 steps, the regional attention and reliability networks for 6,000 total and the motion predictor for 20,000. Training the latter two needs only the source metadata from the global checkpoint. For additional fits, repeat the training and assembly with the corresponding seed. The seed-0 global metadata supplies a common check on training rows for all fits.

Two developmental training schedules failed. The first unbounded recursive model produced nonfinite training values. Lengthening the bounded training rollout from five to 25 steps also destabilized the objective. We stopped that experiment. Neither partial checkpoint enters an evaluation. The [stable schedule](../../experiments/shared/local_fit.py) uses one and five steps. Its full-horizon rollouts are an extrapolation in planning.
