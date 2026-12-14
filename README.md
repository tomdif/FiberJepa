# Fiber-JEPA

**Many paths can reach the same point. What will each path move along the way?**

[Run the multimodal checkpoint](benchmarks/multimodal/thirteen.md#run-on-cpu) · [Try a photo and voice recording](benchmarks/multimodal/predictor.md#rank-your-own-descriptions) · [Predict from local files](benchmarks/multimodal/json.md) · [Python interface](benchmarks/multimodal/predictor.md) · [What sets Fiber apart](docs/differences.md) · [All benchmarks](benchmarks/README.md) · [Model size and latency](benchmarks/performance/README.md) · [Weights and trial data](benchmarks/artifacts/README.md) · [Method](docs/method.md) · [Model card](MODEL_CARD.md) · [Corrections](docs/release-audit.md) · [Training](docs/push-t-pro.md) · [Evidence](benchmarks/pusht-pro/README.md) · [JEPA research index](docs/survey/README.md) · [Related work and licenses](docs/related-work.md)

**[Fiber-JEPA Multimodal](benchmarks/multimodal/thirteen.md) uses one 5M-parameter network for vision, speech, text, motion, actions, sound and contact.** The same checkpoint selected 1,011 of 1,024 simulated paths from spoken cues, reached 758 of 1,024 image goals and improved wrist forecasts with stereo sound on all 32 real recordings. Its spoken description retrieval fell to 1.06% on a different robot collection. [Results and limitations](benchmarks/multimodal/integration.md) · [Download weights](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-thirteen.zip) · [Earlier eleven-source demo](benchmarks/multimodal/README.md#run-the-released-checkpoint) · [Replay spoken decisions](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-listen.html)

```bash
python -m pip install -e '.[unified]'
python tools/artifacts.py fetch multimodal-thirteen
fiber-jepa predict examples/forecast.json --compact
```

**[Compare paths in one observation](benchmarks/multimodal/trajectory.md)** · The 5.24M-parameter extension uses one motor predictor across seven systems. Hold the sum of the commands fixed and change their order. It predicted which plan moved a simulated cart farther in [93.65% of pairs](benchmarks/multimodal/motor.md#change-the-sequence-keep-the-total), up from 74.87% for its parent. With [missing force readings](benchmarks/multimodal/instruments.md#results) it scored 90.40%. [Cube-count transfer test](benchmarks/packing/kinetic.md).

[Combine a spoken pace with a silent reach](benchmarks/multimodal/tempo.md#held-out-results) · [Recognize an unseen combination of speed and smoothness](benchmarks/multimodal/tempo.md#what-movement-alone-reveals)

[**Can a spoken instruction turn inside Fiber-JEPA?**](benchmarks/multimodal/geometry.md) Three coordinates changed quarter-turn success from 64.54% to 96.88% on additional recordings. A four-word lookup reached 98.28%. The finer-angle test exposed a limit. A [shared displacement map](benchmarks/multimodal/potential.md) handles image goals, programs, text and speech on a subsequent development test. A simple statistic still wins on images.

**[From one cube to sixteen](benchmarks/packing/kinetic.md#sixteen-cubes)** · Using a single motor checkpoint and a hand-written pick-and-place planner, Fiber reached every target on 2,000/2,000 simulated starts. It received object positions and goals, with eight actions per observation. The numeric control tied on success and saved 11.77 commands per full sixteen-cube rearrangement. [Move a placed cube mid-task](benchmarks/packing/recovery.md#results) · [Watch a related planner in action](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-cubes.html) · [What matches W0](benchmarks/packing/kinetic.md#five-sizes-together)

**[Sixteen cubes from pictures](benchmarks/packing/cameras.md#sixteen-cubes)** · With RGB images of the scene and goal, calibrated cameras, a geometric detector and arm sensors, the same motor system solved 400/400 starts with four views and 399/400 with two. Only 120 of the 320 full scrambles finished inside half the 3,000-command allowance with four views. [How this compares to W0](benchmarks/packing/cameras.md#sixteen-cubes)

[Two-camera replication](benchmarks/packing/seam_counts.md#sixteen-cubes) · [Keeping track between frames](benchmarks/packing/memory.md#sixteen-cubes) · [Keep all 32 placements within a centimetre](benchmarks/packing/parking.md#results) · [Time a multimodal forecast](benchmarks/multimodal/timing.md#shared-predictors) · [Time an eight-action plan](benchmarks/packing/kinetic.md#eight-action-planner-latency) · [Solve every Lights Out board difference](benchmarks/packing/distance.md#results)

**[Can two cameras learn the same commands from different games?](benchmarks/packing/sensors.md#results)** In a separate structured model, each press becomes one coordinate. Squared Euclidean distance counts the fewest presses connecting two boards. Given wrist locations and event times, carrying visual evidence through each action raised exact cross-camera plans from 1,102 to 1,820 out of 1,835. This offline switch test assumes independent, reversible effects. [With the simulated arm in control](benchmarks/packing/press.md#results), memory raised success from 266 to 400 out of 400. A simpler motor with the same memory tied and was faster.

## How the visual controller plans

The visual controllers below are earlier, separate models. A robot can reach the same point by taking many paths. In a pushing task, one path misses the object, one slides it, and another spins it. Fiber-JEPA learns how a control moves the part of the scene the robot can influence directly. It uses that response to construct plans, then predicts what else will move along each path.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/paths.svg">
  <img src="docs/assets/fiber.gif" alt="Three paths reach the same point in free motion. With a T in the way, only the upper arc turns it clockwise, just as the model predicts.">
</picture>

**Which path turns the T clockwise?** Only the upper arc. Fiber-JEPA predicted 31.4° clockwise. The simulator measured 31.2°. The other two routes turned the block the opposite way. All three share a predicted pusher endpoint in free motion.

[Watch or pause the 17-second video](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-paths.mp4) · [Static diagram](docs/assets/paths.svg) · [Replay these three examples](benchmarks/illustration/README.md)

## How Fiber differs from other JEPAs

[LeWorldModel](https://arxiv.org/abs/2603.19312) learns to predict future visual features and scores candidate actions by their distance to a goal. [H-JEPA](https://arxiv.org/abs/2610.06805) connects predictions at different time scales. **Fiber changes how the planner constructs candidate actions.** It first estimates how commands move a directly controlled feature, such as the center of a pusher. Many paths share a predicted endpoint under that estimate. We call that family a *fiber*. The interaction model predicts how each path changes the object.

The example above holds the predicted endpoint fixed. Push-T Pro leaves the pusher endpoint free, so the controller instead converts whole approach paths into commands. On its development tasks those paths saved 2.94 commands on average over smooth random proposals. A simpler conversion performed almost identically. [Compare nine related methods and inspect the controls](docs/differences.md).

We also tested what happens when another group supplies the plans. On [D-JEPA’s independent PushT choices](benchmarks/decision/README.md), a supervised Fiber selector picked **246 / 256** successful pushes against **223 / 256** for the released relational checkpoint. A direct predictor and a command-only selector both picked **245**. The result supports the selector in this setting. It leaves open whether our extra training target helps or whether the gain carries over to online control.

## How does it compare on the same tasks?

**[At the published deadlines](benchmarks/shared/turn_return/limits.md), Fiber-JEPA Unified solved 448 of 450 attempts, H-JEPA solved 288 and LeWM solved 163.** These local runs used the same public Cube, PushT and FourRoom goals, command limits and reference camera schedule. Each controller ran on 150 familiar starts three times. Fiber used revised timing and a cost for predicted motion out of frame. Training and compute differed.

The choice of deadline changes the answer on Cube. By command 15, H-JEPA led 79–0. By command 30, Fiber led 150–82. [See both deadlines, uncertainty intervals and other timing choices](benchmarks/shared/turn_return/limits.md).

On [new short T and L tasks](benchmarks/shared/silhouettes/results.md), training the visual controller on varied pushes and adding directional shape features raised success from **3.16% to 68.68%** by command 25, with a new view every five moves. The same version reached **94.14%** by 90. The practice collection contained related shapes.

## One model across four tasks

**[Fiber-JEPA Unified](benchmarks/shared/unified.md)** learns alternative approaches from demonstrations and routes around visible obstacles. On [new episodes](benchmarks/shared/transfer/README.md) it raised long PushT success from **71.19% to 96.29%** and FourRoom success from **32.42% to 100%** over Shared. The same 3.59M-parameter fit handles both. The study used 1,024 pushes and 512 routes, each repeated with three fits. At a fixed search size, learned proposals added **9.96 percentage points** on long pushes. The longer retry improved success by command 90 but hurt it at 75. A [second study](benchmarks/shared/deadlines/README.md) recorded **96.08%** on another 834 push episodes and **100%** on 856 additional room crossings.

```bash
python -m pip install -e ".[unified]"
python tools/artifacts.py fetch shared-proposals
python examples/unified.py
```

If the camera updates only every ten moves, run `python examples/unified.py --interval 10`. On the three [public H-JEPA panels](benchmarks/shared/interval/README.md#public-h-jepa-starts-with-ten-commands-per-observation), this mode reached **438/450** compared with **288/450** for H-JEPA and **163/450** for its LeWM baseline. These are local repeats of 150 familiar starts. Training and search budgets differ. The released solvers also [replan with five moves left](benchmarks/shared/interval/decisions.json). On 834 additional pushes the same mode solved 91.93%, below the five-move default.

[Download Unified weights](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-proposals.zip) · [All 27,648 attempts](benchmarks/shared/transfer/outcomes.csv) · [Public comparisons](benchmarks/shared/transfer/public.md) · [Analysis and caveats](benchmarks/shared/transfer/README.md) · [Speed by device](benchmarks/performance/README.md)

**How hard is it to bring the fingertip back?** The [turn and return study](benchmarks/shared/turn_return/README.md) used 1,024 new goals with verified solutions. Unified scored 91.44% across three fits. Penalizing predicted excursions beyond the image raised it to 93.39%. The hardest group required turning the object at least 120° and returning the fingertip to its start. The [offline viewer](viewer/README.md) replays 47,616 attempts, including the two reference planners on the [256 matched starts](benchmarks/shared/turn_return/README.md#matched-reference-starts). On this subset, the registered Fiber solver solved 682 of 768 attempts, LeWM 338 and H-JEPA L2 144. These are local results with different training and search budgets. A [separate replay](benchmarks/shared/candidates/README.md) tests every one of 492,288 candidate paths to see where planning breaks down.

### Earlier shared policy

[Fiber-JEPA Shared](benchmarks/shared/policy.md) uses one 3.01M-parameter checkpoint for navigation, reaching, cube manipulation and pushing. It receives RGB images and a short action history. Its planner has the same settings across tasks and receives no task ID.

On [familiar public starts](benchmarks/shared/familiar.md) Shared solved **3,583 of 3,600 attempts** across three training seeds. PushT improved from 631 to 886 solves out of 900. INTACT E5 Direct solved 803 of those pushes with the same feedback cadence. These totals repeat 300 draws per task. On the [longer H-JEPA goals](benchmarks/shared/horizon.md), the same weights reached 150 of 150 on Cube, 98 on PushT and only 7 on FourRoom. The [new evaluation protocol](benchmarks/shared/confirmation/README.md) sets aside other episodes and generated scenes.

```bash
python -m pip install -e ".[contour]"
python tools/artifacts.py fetch shared-policy
python -m examples.shared
```

## Try it on CPU

Use Python 3.11 or 3.12. This example fits a delayed response to 2,048 simulated transitions and constructs two plans. It needs no GPU, checkpoint, simulator or dataset.

```bash
git clone https://github.com/tomdif/FiberJepa.git
cd FiberJepa
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
fiber-jepa demo
python tools/check_pro.py
```

The demo's two paths separate by about 4.83 units at the midpoint. Both end within 0.00001 units of the target. The offline checker verifies the published results and frozen source files using the Python standard library.

### Reproduce a simulator score on CPU

From a clean checkout with Git, [uv](https://docs.astral.sh/uv/) and a working MuJoCo renderer, run the 50 published single-cube pickup trials in the H-JEPA evaluator. The script fetches a pinned checkout, the task file and the trained Fiber weights. On a headless Linux system install OSMesa first.

```bash
uv run --python 3.11 tools/reproduce_cube.py
```

On an M3 Max, all 50 final grades matched our A100 run for each of three fits. Twenty of 150 first-hit times differed by one command. [Setup details and CPU traces](benchmarks/hjepa/cpu/README.md)

## Run the trained model

The [Push-T Pro release](https://github.com/tomdif/FiberJepa/releases/tag/pusht-pro-v1) includes three checkpoints and replay traces. Downloads work without a GitHub account.

```bash
python tools/fetch_pro.py
python examples/pusht_pro.py
make check
```

The model returns a two-dimensional simulator command from a goal image and a current observation. See the [model card](MODEL_CARD.md) and the [training and replay guide](docs/push-t-pro.md). Each trained network has **112,869 parameters**. Search and visual preprocessing add computation.

The [research catalog](benchmarks/artifacts/README.md) lists additional models, per-episode results, timings and controls. Choose a single bundle or download all the archives with checksum verification.

```bash
python tools/artifacts.py list
python tools/artifacts.py fetch standard-models multi-models
```

## What the models do

- **Fit a response.** Estimate how recent commands move a controllable feature, such as the pusher center. The response can include delayed motion.
- **Construct candidate actions.** In the simplest case, a *fiber* is the family of action sequences with the same endpoint under that response. The [projection operator](fiber/anchor.py) keeps a path on the fiber. In Push-T Pro the planner also inverts entire approach paths and then refines candidates.
- **Predict interactions.** A [shared encoder and action-conditioned predictor](fiber/pro/model.py) learn future embeddings alongside explicit motion targets. Hand-designed visual features, task geometry and search contribute to the result.
- **Execute and observe.** The [Push-T Pro controller](fiber/pro/policy.py) executes one action and replans from the next RGB observation. Other tasks use their own control intervals.

The earlier benchmark systems use task-specific weights and planning rules. [Fiber-JEPA Shared](benchmarks/shared/policy.md) uses one 3,008,653-parameter checkpoint across four tasks. [Download it](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-policy.zip) or [run the example](examples/shared.py).

The [initial shared model experiment](benchmarks/shared/README.md) asked how much survives without those choices. One set of weights, no task ID and one fixed schedule solved **247 of 256 validation starts** across TwoRoom, Reacher, Cube and PushT. The specialists solved 254. All seven additional misses were on PushT. The [replays](benchmarks/shared/pilot-misses.json) show why reaching the fingertip target alone is insufficient. On those same validation starts, the [new controller](benchmarks/shared/discovery.md) solved 256 of 256. These cases guided development.

## Push-T Pro

The [official grader](https://github.com/halcdev/jepa-dojo/tree/24f06e93ef572a6c72ff5e7ee66b9609aec57e1b/jepa_dojo/pusht_pro) checks that the block stays within 20 simulator pixels and 20 degrees of its goal for 10 consecutive steps. Each episode allows 300 commands. The policy receives only current and goal RGB images from the benchmark.

| Training seed | Public test tasks solved | Median commands | Slowest success | Score |
| --- | ---: | ---: | ---: | --- |
| 0 · primary | 500 / 500 | 26 | 65 | [Grader output](benchmarks/pusht-pro/test/test0.jsonl) |
| 42 | 500 / 500 | 25 | 68 | [Grader output](benchmarks/pusht-pro/test/test42.jsonl) |
| 3072 | 500 / 500 | 26 | 70 | [Grader output](benchmarks/pusht-pro/test/test3072.jsonl) |

**500 distinct test tasks** were repeated across three trained models. The primary run's grader-reported 95% Wilson interval is 99.2–100%. The test set is public. The team recorded [code, data and checkpoint hashes](benchmarks/pusht-pro/lock.json) before evaluating it. The grader reported no privileged access or nonfinite commands. Action replays reproduced the scores and difficulty groups.

The first development run solved [499 of 500](benchmarks/pusht-pro/dev/dev0.jsonl). A single distant pixel corrupted the estimated orientation. We changed the detector on development data and retained the original result. The [evidence guide](benchmarks/pusht-pro/README.md) explains the separation between development and test.

### Which part helped?

On the **development** set, contact paths saved an average of 2.94 commands over smooth random proposals. Using a static gain for the same paths came within 0.05 commands of the full controller. Removing direct embedding agreement during training also left success at 100%. The [matched controls](benchmarks/pusht-pro/controls/README.md) separate the choice of path, the response model and the training objective.

### Can the newer controller finish sooner?

In a [registered return to the same public tasks](benchmarks/tempo-pro/README.md), **Tempo** completed the hold by command 25 in 1,313 of 1,500 test attempts (87.53%). Contour reached 74.73% and the archived Pro fits reached 49.40%. By command 40 the earlier Pro fits had caught up. Every controller tied at 100% under the official 300-command limit. The repeats use three fits on the same 500 tasks. Training and search differ from the original Pro runs.

A [one-thread CPU version](benchmarks/tempo/latency/README.md) returned the same actions on all 3,000 recorded frames in a median **38 ms** per call on an M3 Max. Seven calls exceeded 100 ms. Skipping unused searches during braking brought the median to 29 ms, with two calls above 100 ms. This measures one feedback decision with images already in memory.

## What happens when the object and camera change?

With just **25 commands** including the hold, Fiber solved **52.22%** on the original T and view. Changing both the outline and the camera brought it down to **125 of 4,320 attempts (2.89%)**. The same encoder and scorer solved 1.99% with smooth proposals and 1.34% after flattening the contact paths to match their predicted endpoints. Both paired differences cleared zero. The 2.55% result from a simpler conversion of the same paths was statistically inconclusive against Fiber.

[Read the registered study and failure analysis](benchmarks/transfer/README.md) · [Explore all 34,560 trials offline](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-transfer.html)

**Did the advantage replicate?** On [60 new shape and camera pairs](benchmarks/replication/README.md) the raw-image advantage over smooth paths disappeared. Estimating the board coordinates from its visible edges changed the picture. Fiber rose from **1.19% to 20.19%** and improved on every pair. With identical image alignment for all planners, Fiber beat smooth paths by 5.50 percentage points and straightened paths by 8.10. The difference from the simpler path conversion remained inconclusive.

### Can it finish in time?

On a further **60 new shape and camera pairs**, the earlier aligned planner solved **19.46%** and **Fiber-JEPA Contour solved 75.22%** of the same 7,200 attempts. Contour estimates the object's outline, predicts contact in a moving frame and aims for a usable push early. The last possible start of a ten-frame hold is command 16. Using the old training trajectories with the new controller gave **57.67%**. Switching to short pursuit episodes with varied shapes and a new command calibration added 17.56 percentage points.

The strongest evidence is for the complete controller. Curved contact paths beat smooth and straightened paths, but simpler command conversion gave a comparable result. Removing the future embedding agreement loss yielded 75.97%. Neither of those two differences was conclusive.

[See the two input images and all 12 comparisons](benchmarks/contour/README.md) · [Watch the first puzzle from the cameras](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-first-puzzle.html) · [Inspect all 108,000 trials offline](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-contour.html)

### Which moves cost the most time?

[Tempo](benchmarks/tempo/README.md) predicts how many moves a push leaves for the rest of the job. On [development starts](benchmarks/tempo/development/README.md) its three fits completed 5,489 of 6,240 attempts in 25 commands. They struggled when the finger needed to cross the board, get behind the object and push it back. In a [paired diagnostic](benchmarks/tempo/opening/README.md) all 247 failures of fit 0 missed the entry deadline. None first arrived in time and then lost the hold.

In [291,840 trials with different grips](benchmarks/slip/transfer/README.md), remembering how the object moved raised success from 80.82% to 85.00% at unfamiliar grips. Supervising extra contact impulses reached 84.83%. All versions used images and command history at test time.

On [9,600 fresh starts](benchmarks/tempo/results.md) with three fits, **Tempo reached 87.56% by 25** and Contour reached 74.57%. Tempo improved on all 240 outline and camera pairs. A pose-only motion fit reached 87.55%. With a longer horizon and a separate recovery rule, 28,799 of 28,800 attempts succeeded by 100. [Watch any of the 691,200 attempts](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-tempo.html).

A [separate test of six timing rules](benchmarks/tempo/extensions/README.md) used 5,120 new puzzles. With the same ten-frame hold, one rule reached **87.14% by 25**, **99.16% by 30** and **99.88% by 40** over three fits. That budget comparison is exploratory. The primary test of a braking change was inconclusive. On the strict controller, 1,959 of 1,976 misses never entered the target region in time.

A [second timing study](benchmarks/tempo/clock/README.md) confirmed the effect on 6,400 different starts. The early switch completed 88.14% by 25, **99.20% by 30** and 99.92% by 40. Relative to the same policy without early switching it gained 144 and lost 16 successes at 30 across three fits, a net 0.67 points [0.51, 0.84].

In a [separate stress test](benchmarks/tempo/corners/README.md#independent-test), every L-shaped part started next to two walls. A sliding maneuver increased success from 82.45% to **97.36% by move 80**. It needed time to make room for the finger. By 25 commands it solved just 1.20%. [Watch Sweep and Ratchet side by side](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-corners.html). The recovery rule is hand-written. Both controllers used the same learned planner.

<!-- size-latency:start -->
## Model size and planning latency

[Optional search skipping](benchmarks/performance/bounded/README.md) reduced median first-call time on the M3 Max CPU to 7.23 ms on Cube and 7.56 ms on Reacher. It changed 13 first-hit times in 1,050 paired checks, with no change in success. It provided no speedup on PushT.

Times are for one input at a time after warm-up. The 95th percentile (p95) shows how long the slower calls took. FP32 size counts four bytes per parameter. Runtime memory also includes activations, search buffers and other state.

| Task and controller | Device | Output per call | Parameters | FP32 MiB | Median ms | p95 ms |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [PushT · Unified](benchmarks/performance/shared/apple/pusht_unified.json) | Apple M3 Max | 25-command plan | 3,588,993 | 13.69 | 86.25 | 88.37 |
| [PushT · Unified graph](benchmarks/performance/shared/rtx/pusht_unified_graph.json) | RTX PRO 6000 | 25-command plan | 3,588,993 | 13.69 | 38.32 | 38.46 |
| [PushT · Shared graph](benchmarks/performance/shared/a100/pusht_captured.json) | A100 | 25-command plan | 3,008,653 | 11.48 | 21.01 | 21.26 |
| [PushT · Unified graph](benchmarks/performance/shared/a100/pusht_unified_graph.json) | A100 | 25-command plan | 3,588,993 | 13.69 | 48.31 | 48.94 |
| [PushT · INTACT E5 Direct](benchmarks/performance/shared/a100/pusht_e5.json) | A100 | 25-command plan | 21,144,386 | 80.66 | 49.72 | 58.74 |
| [Tempo, traced](benchmarks/tempo/latency/native.json) | Apple M3 Max | 1 command | 938,353 | 3.58 | 38.12 | 58.92 |
| [Tempo, traced with brake skips](benchmarks/tempo/latency/brake_trace.json) | Apple M3 Max | 1 command | 938,353 | 3.58 | 28.94 | 51.76 |
| [Contour](benchmarks/tempo/latency/cpu_1_contour.json) | Apple M3 Max | 1 command | 80,741 | 0.31 | 46.76 | 69.64 |
| [Tempo, CUDA graph](benchmarks/tempo/latency/cuda_1_tempo.json) | NVIDIA RTX PRO 6000 Blackwell Server Edition | 1 command | 938,353 | 3.58 | 19.98 | 20.38 |
| [TwoRoom · Fiber](benchmarks/latency/tworoom.json) | CPU on A100 host | 25-command plan | 30,428 | 0.12 | 4.74 | 7.41 |
| [Reacher · Fiber](benchmarks/latency/reacher.json) | CPU on A100 host | 25-command plan | 22,110 | 0.08 | 4.45 | 5.22 |
| [Cube · Fiber](benchmarks/latency/cube.json) | A100 | 25-command plan | 2,655,791 | 10.13 | 7.51 | 11.75 |
| [Cube · LeWM](benchmarks/latency/cube.json) | A100 | 25-command plan | 18,034,628 | 68.80 | 562.15 | 567.36 |
| [PushT · Fiber Covered](benchmarks/performance/covered.json) | A100 | 25-command plan | 1,869,742 | 7.13 | 572.12 | 608.91 |
| [PushT · LeWM repeat](benchmarks/performance/covered.json) | A100 | 25-command plan | 18,034,478 | 68.80 | 555.71 | 560.34 |
| [PushT · H-JEPA L2](benchmarks/performance/first-pusht.json) | A100 | Fresh 10-command block | 23,222,714 | 88.59 | 4721.72 | 8113.23 |
| [PushT · LeWM (H-JEPA release)](benchmarks/performance/first-pusht.json) | A100 | Fresh 10-command block | 11,288,046 | 43.06 | 8643.02 | 15438.44 |
| [PushT · Unified graph, ten commands](benchmarks/performance/sparse/pusht.json) | A100 | Fresh 10-command block | 3,588,993 | 13.69 | 50.08 | 54.17 |

[Results by model and device](benchmarks/performance/README.md) · [Download timing summary](benchmarks/performance/calls.csv)

For the 25-command plans, Unified, Shared and E5 reobserve after five commands. The [longer public tasks](benchmarks/shared/interval/README.md) use ten-command blocks for the matched comparisons. Graph times exclude setup. Covered and the LeWM repeat are a separate standard PushT comparison. Tempo and Contour return a single command. A plan time cannot be divided by its length to estimate feedback latency.
<!-- size-latency:end -->

## Standard visual control

A [local comparison](benchmarks/standard/README.md) covers TwoRoom, Reacher, Cube and standard PushT. With no action history at the start, three Fiber fits solved all 200 starts each in the native evaluator. The released LeWorldModel checkpoints solved 163 of the same 200. These are familiar public tasks with different training and search procedures.

On a separate **1,607-episode PushT panel**, the final planner solved 4,820 of 4,821 attempts across three fits. A control without the direct embedding loss in the contact model solved 4,819. The one-success difference came from a single episode. Read the [paired results](benchmarks/standard/prospective.json), [reproduce the suite](docs/standard.md) or run `python tools/check_standard.py` to recompute all three panels offline.

**A limitation of standard PushT** is that 18,685 episodes start from just 185 distinct recorded states. The longer specialist training pool covers all of them. These results measure new episodes with familiar starting arrangements. The [reset audit](benchmarks/shared/families.md) checks the shared and specialist models separately.

[PAARBench](benchmarks/paarbench/README.md) exposes a harder transfer problem. With the upstream optimizer and observations every five commands, [Delta](benchmarks/paarbench/delta.md) solved 194 of 450 unfamiliar shapes and 245 of 450 PushT cases. [Continuing training](benchmarks/paarbench/slope.md) reached **200 / 450** on unfamiliar shapes. The new ordering objective scored 193. The interval for the change was −4.07 to +0.90 percentage points. The published batched AdaJEPA v2 reference solved 184.

The [Space controller](benchmarks/paarbench/revisit/README.md) solved **1,336 of 1,350** attempts across three fits on those familiar draws with a catalog of silhouettes, supervised motion training, a different planner and feedback after every command. Its motion-only control solved 1,342. On [1,350 unused episodes](benchmarks/paarbench/turns/README.md), Space reached **98.81%** by command 100, up 9.73 points over the original controller [8.67, 10.77]. The motion-only control reached 99.23%.

In [two PAARBench maze experiments](benchmarks/paarbench/maze/README.md), changing how the world model interpreted commands improved success when the simulated robot was lighter or more heavily damped. The matched control solved 232 of 300 attempts. Fiber Transport solved 246. On diverse layouts, where we did not run that paired control, Transport solved 92 / 150 and the published AdaJEPA v2 reference solved 109 / 150.

[**Replay the same arm with two planners**](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-cubes.html) · The [16-cube comparison](benchmarks/packing/README.md#watch-one-matched-episode) holds the 199,032-parameter model fixed. A [harder release test](benchmarks/packing/dense.md#twenty-four-and-thirty-two-cubes) checks 32 cubes after the hand moves away.

With [eight commands per observation](benchmarks/packing/chunks.md#sixteen-cubes), GripJEPA and its direct state-prediction control each reached 2,000 of 2,000 first placements across five cube counts. The controller uses simulator state, explicit XYZ goals and a programmed rearrangement rule. A learned wrist forecast saved 581 commands per full sixteen-cube scramble. The [effect of the embedding objective](benchmarks/packing/forecast.md#results) depended on which controller supplied the actions.

The [benchmark index](benchmarks/README.md) also covers the four H-JEPA environments, [two through sixteen cubes with state inputs](benchmarks/packing/README.md#all-five-sizes), [visual control of up to sixteen cubes](benchmarks/packing/cameras.md#sixteen-cubes), a simulated precision test and batch-one latency. On the matched eight-cube experiment, all four controllers solved every task. A fitted affine response used slightly fewer commands than the neural controller.

## A mobile robot in a simulated home

On Stanford’s [BEHAVIOR-1K radio task](benchmarks/behavior/public.md), the R1Pro found and turned on the radio in **10 of 10 public instances** using its head RGB-D camera and robot measurements. Both simpler reach controls also scored 10 / 10. Almost all variation in the mean number of steps occurred before the controller selected an arm path. This was an unofficial Isaac Sim 6.2 pilot on one task.

## Research code

| Area | Entry points |
| --- | --- |
| Response fitting and action projection | [Operators](fiber/anchor.py) · [CPU example](examples/paths.py) |
| Push-T Pro | [Perception](fiber/pro/optics.py) · [Dynamics](fiber/pro/model.py) · [Search](fiber/pro/search.py) · [Training](scripts/train_pro.py) |
| Shape and camera transfer | [Outline fit](fiber/contour/outline.py) · [Contact frame](fiber/contour/model.py) · [Deadline](fiber/contour/search.py) · [Controller](fiber/contour/controller.py) |
| Standard PushT | [Path proposal](fiber/pathflow.py) · [Contact](fiber/contact.py) · [Hidden endpoints](fiber/posterior.py) |
| TwoRoom, Reacher and Cube | [Grid planning](fiber/grid.py) · [Reacher](fiber/reach.py) · [Neural control](fiber/neural.py) |
| Multi-object manipulation | [Visual tracking](fiber/multi/memory.py) · [Controllers](fiber/multi/responses.py) · [Evaluation](fiber/multi/bench.py) · [Reproduction](docs/manipulation.md) |
| Other evaluation protocols | [H-JEPA](scripts/native_h.py) · [CLEAR](scripts/clear_eval.py) · [DROID](scripts/test_droid.py) |

## Scope and rights

The work evaluates research systems in simulation and on offline data. The results do not establish physical robot reliability, universal superiority over other JEPAs, or the individual effect of the embedding loss. Inspect matched controls before attributing a difference to the model.

The original code and Fiber-JEPA weights use the [MIT license](LICENSE). The original research report, figures and experiment results use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [NOTICE](NOTICE) for scope and [third-party acknowledgments](THIRD_PARTY.md) for data and software sources.

If you use Fiber-JEPA in research, please cite [Thomas DiFiore, Fiber-JEPA (2026)](CITATION.cff) and identify the checkpoint, benchmark and protocol. If you reproduce a result or find a failure, please [open an issue](https://github.com/tomdif/FiberJepa/issues) with the revision, environment, model digest and commands you ran.
