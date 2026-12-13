# Learning how to get there

See [Fiber-JEPA Unified](../unified.md) for the selected controller, its 1,920 retry trials and a runnable example.

**A learned library of possible paths improved long pushes.** On 128 development cases across 16 starting layouts, the same 641-candidate search solved 365 of 384 attempts with learned proposals and 313 without them. In a second experiment, learning which surfaces the robot could travel across let it go around a wall in an unfamiliar four-room maze. These are development measurements. The choices here benefited from inspecting other runs on these cases.

[All 12,928 proposal attempts](proposals.csv) · [Detailed counts and model settings](proposals.json) · [Three complete fitted checkpoints and actions](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-proposals.zip) · [Manifest](../../artifacts/shared-proposals.json) · [5,376 earlier route trials](routes.csv) · [Earlier results](routes.json) · [Route weights and actions](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-routes.zip) · [Manifest](../../artifacts/shared-routes.json)

## Why a path helps

A fingertip may need to pass behind the block, press on one corner, then return almost to where it started. The final fingertip location reveals very little about how to do that. With the earlier 641-candidate search on an A100, 22 long pushes failed. In all 22 the fingertip got within 20 units of its goal at some point. In none did the combined fingertip and block position error drop below 20. Rotating the object while positioning both centers was the problem.

We tried four changes in simulation.

1. **Search again near several promising routes.** Keep different contacts in the running. Perturb the survivors with smooth changes of decreasing amplitude. Enforce the same bounded action sum after each modification. This improves search and costs more forecasts.
2. **Recover a route from the scene.** From earlier videos, measure how each visual region responds to controls and which appearances it later passes over. If a reliably controlled region tends to avoid an appearance in both input images, try routing around it. Compare that with pointing straight at the goal.
3. **Learn the shape of a path.** Express a demonstrated trajectory in the coordinate frame of the moving region. Fit a small network that turns random coefficients into likely deviations given the current and desired images. Exclude the constant component so the proposed deviation integrates to zero. Restore actuator limits and the inverse model's requested sum. A common endpoint in this representation is approximate in the physical simulator.
4. **Predict which paths will work.** Both the global prediction and the existing local movement forecast score these candidates alongside the ordinary ones. At execution the controller sees a fresh image every five actions. No target state, object name, task indicator or simulator query enters the controller.

The [model](../../../fiber/path_prior.py) adds **580,340 parameters** to the 3,008,653-parameter [Shared checkpoint](../policy.md), for **3,588,993** in the combined policy. The [traversability tables](../../../fiber/mobility.py) add 1,464 stored numbers outside the neural parameter count. The archive includes all components in one file per seed.

### What was learned and what was programmed

The attention and movement predictors, the path distribution and the command response are fitted. The choice of cosine basis, route costs, confidence thresholds, deadline cycles, population sizes and number of refinement rounds are programmed. The [path network](../../../experiments/shared/prior_fit.py) uses 18,000 more training updates with batches of 1,536 from exactly the same four sources. It sees 10–75-command windows within already eligible episodes. This increases the lengths and compute used for training. The global and local predictors remain frozen. The [motion calibration](../../../experiments/shared/mobility.py) uses 8,192 sampled windows per source.

Equal sampling across four archives does not imply equal influence. We weight each path loss by the reliability of the observed motion plus a small floor of 0.002. For seed 0, average single-frame reliability at training starts was about 0.960 in PushT, 0.004 in TwoRoom and below 0.001 in Cube and Reacher. The new prior therefore specializes strongly in visible contact through its learned confidence. All four sources use exactly the same mechanism. A gain here cannot be attributed solely to the JEPA training objective.

## Holding the number of paths fixed

Each attempt starts without earlier commands. The goal is a frame 75 commands after the opening frame. The simulator allows 90 commands. Each of 16 layouts contributes eight episodes outside the training prefix. No training layout is used in this draw. All repeated fits use the same image pairs. Every trial in the table ran on the RTX PRO 6000 Blackwell Server Edition, in batches of 16.

| Method | Scored paths | Fit 0 | Fit 42 | Fit 3072 | By 25 | By 50 | By 90 | Mean commands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Shared](../policy.md) | 225 | 81 | 78 | 76 | 152 | 206 | 235 | 56.97 |
| One refinement, prior off | 225 | 84 | 90 | 84 | 161 | 222 | 258 | 54.50 |
| One refinement, `prior_full` | 225 | 118 | 123 | 113 | 266 | 333 | **354** | 36.30 |
| Four refinements, prior off | 641 | 101 | 110 | 102 | 193 | 273 | 313 | 46.66 |
| Four refinements, `prior_focus` | 641 | 121 | 124 | 120 | 270 | 338 | **365** | 35.28 |

Turning the learned proposals on at 225 evaluations recovered 112 misses and lost 16 successes. At 641 it recovered 63 misses and lost 11 successes. The prior-off controls load the same checkpoint and do not invoke the new head. The control replaces the learned proposals with the earlier geometric candidates. We match how many paths the model scores and the feedback rate. The learned generator costs additional computation. These are paired attempts with repeated starts. Costs charge all misses 90.

The 641-path rule replaces 64 of 129 initial routes, then scores 128 new candidates in each of four rounds. The 225-path rule replaces 80 of 129, then scores 96 new candidates once. Every fit of the larger rule solved at least 120 cases. Its 19 misses came from 19 different cases. Choosing the correct fit after seeing the outcome would be an oracle and is excluded.

### What happened on shorter pushes?

For these checks use the initial fit only and a 25-command image offset with a 50-command budget. Each cell reports success by 25 followed by success by 50. These inputs also guided design. We did not select the best method separately for each task.

| Controller | Original 64 | Additional 256 | Generated 256 |
| --- | ---: | ---: | ---: |
| Shared | 63 / 64 | 253 / 255 | 246 / 249 |
| `prior_full` | 63 / 64 | 250 / 253 | 233 / 238 |
| `prior_focus` | 63 / 63 | 251 / 254 | 247 / 249 |

The strongest long-push result therefore comes with small short-push regressions. The 225-path variant that replaces all 80 geometric approaches is especially weak on the generated starts. In the first 225-path pilot (`prior_fair`), replacing 64 instead solved 249 generated tasks and 114 of 128 long pushes. The [compact results](proposals.json) cover every trial, including unsuccessful alternatives. The first fit screened 46 variants on the long cases. Five of those were repeated for the two additional fits.

## Navigation outside the training environment

The original shared controller transferred poorly from TwoRoom to [public FourRoom](../horizon.md). We used 64 **different** FourRoom episodes for development, sampled from source IDs 950 onward. Both coordinates of the agent had to change sides of the center line within the 75-step demonstration. This condition uses simulator state to choose cases. Only the endpoint images and the robot's own commands are available during planning. The world contains a moving distractor. The planner gets no wall coordinates, doors, actor positions or successful actions.

| Method | Scored paths | By 75 | By 210 | Command cost |
| --- | ---: | ---: | ---: | ---: |
| Shared | 225 | 5 | 21 | 180.83 |
| Larger search, no map | 641 | 5 | 21 | 180.83 |
| Fitted motion, straight to the target | 641 | 33 | 33 | 124.50 |
| Fitted motion and a route around barriers | 641 | **64** | **64** | **52.12** |

This test used seed 0 and the [calibrated route model](../../../fiber/mobility.py), before adding the learned path proposals. No FourRoom frames or actions trained the model. We developed the route rule after seeing the public failures. The training and development environments share a visual vocabulary. Transfer to a new style or real robot remains open.

The source archive stores one distractor. The simulator accepts five slots and treats NaN entries as absent. An initial attempt stopped on this shape mismatch before scoring. We padded the four missing slots using the simulator convention, isolated the input from simulator writes and repeated from the start. See also the [separate public reset correction](../horizon.md#fourroom-correction).

## Other checks and failures

- **Search alone on the A100.** On the 128 development pushes the earlier paths solved 16, Shared solved 80 and two other 225-candidate variants solved 83 and 85. Raising the count to 641 gave 106 solves, and 1,537 gave 108. Splitting a large turn into a [halfway target](../../../fiber/milestones.py) solved 84. A shorter repeated 15-command clock solved 75.
- **Curves and contact timing.** On the RTX, 1,537 candidates gave 111 solves without [curved approaches](../../../fiber/sweep.py) and 114 with them. A longer follow-up path with a lag-aware endpoint reached 115, but performed worse on short tasks. We retain [the endpoint experiment](../../../fiber/continuation.py) and [its combination with curves](../../../fiber/fused.py).
- **Hardware matters.** On the RTX, Shared solved 81 rather than the A100's 80, and the 641-candidate unguided search solved 101 rather than 106. Turning route guidance on or off on the RTX gave identical recorded actions in all 128 long episodes. Small numerical differences can change which route wins and change subsequent observations. Both machines used the original simulator to verify action traces. The measurements above keep each comparison within one device.
- **Other skills.** On the A100 the original and route-augmented medium rules both solved 64 of 64 on each of the four development tasks and 256 of 256 on the separate elbow-angle check. These numbers precede the path-prior experiment. The larger rule solved 253 of 256 additional short pushes, versus 254 for Shared.

## Verify

```bash
python -m experiments.shared.exploration routes
python -m experiments.shared.exploration proposals
python tools/artifacts.py fetch shared-routes shared-proposals
python -m experiments.shared.exploration routes --raw results/shared
python -m experiments.shared.exploration proposals --raw results/shared
```

The raw checks verify the manifests, weight identity, ordering, command bounds, padded command hashes and timing windows. All runs were replayed from reset. The 24 original long-push runs were also checked on the second machine with the [portable evaluator](../../../experiments/shared/portable.py). The release omits original archive frames and simulator state. Build private caches from the [four sources](../../../docs/standard.md) and [training subset](../design.md). The [FourRoom evaluator](../../../experiments/shared/breadth.py) runs in the [separate H-JEPA environment](../../hjepa/README.md).

```bash
python tools/artifacts.py fetch shared-base shared-policy shared-replication shared-discovery
for seed in 0 42 3072; do
    python -m experiments.shared.mobility --seed "$seed"
    python -m experiments.shared.prior_fit --seed "$seed"
done
python -m experiments.shared.portable export
python -m experiments.shared.portable run --panels distance --names shared prior_focus no_prior_641
```

Use a clean model directory for fitting. Downloading `shared-routes` or `shared-proposals` first installs those outputs. Both trainers refuse to overwrite an existing fit. The [trial runners](../../../experiments/shared/) expose the individual settings and additional panels. All results here are exploratory. The [original shared study](../confirmation/protocol.md) retains its original policy, source files and analysis.
