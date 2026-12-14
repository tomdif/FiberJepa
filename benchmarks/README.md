# Benchmark index

**[Thirteen-source results](multimodal/integration.md)** · One 4,998,714-parameter checkpoint achieved 758/1,024 on image goals, up 9.86 points [7.13, 12.60] with goal practice. It improved wrist predictions from event sounds in 32/32 recordings. SpokenCOCO speech to text retrieval fell by 7.98 points. [Weights and limitations](multimodal/thirteen.md) · [14,336 action streams](artifacts/multimodal-joint-action.json)

**[One motion predictor for seven systems](multimodal/motor.md#forecasts-across-seven-systems)** · The 5.24M-parameter extension reduced mean relative error by 31.46% versus its parent. The numeric control was competitive. The [missing touch repair](multimodal/instruments.md#results) raised simulated order accuracy from 49.69% to 90.40% with the same weights. [Run the example](multimodal/trajectory.md) · [Control with sparse feedback](packing/kinetic.md)

**[Can the same model learn a scene and remember the words?](multimodal/aspects.md#results)** · Across three SpokenCOCO fits, protecting speech and text increased exact speech-to-text retrieval from 71.09% to 87.39%. The photo-to-speech score fell from 0.95% to 0.47%. A second rule reached 80.58% and 0.92%.

## Earlier eleven-source model

**[Multimodal prediction](multimodal/README.md)** covers robot state, vision, speech, text, action and physical contact. One checkpoint solved 1,006 of 1,024 spoken decisions, scored 74.4% on paired sliding interventions and trailed the phone classifier by 9.37 points. [Held-out results](multimodal/results.md) · [Three fits and a mean-only control](multimodal/scores/shared.csv) · [Independent phone study](multimodal/external.md). [Voice transfer](multimodal/voice.md) tests whether a spoken instruction can select between motion paths. Earlier image-control scores belong to the checkpoints named in those studies.

[Results by task](#results-by-task) · [Corrections and reproducibility](../docs/release-audit.md) · [Model size and timing data](performance/README.md) · [Download weights and trial records](artifacts/README.md) · [How Fiber differs](../docs/differences.md) · [License and credit](../NOTICE)

These are local research runs. A row is a particular evaluation contract. Repeated training seeds on one task are repeated measurements. Different observation rules, command limits and success tests make a pooled ranking misleading.

**[Matched camera schedule on public tasks](shared/turn_return/limits.md)** · On 150 familiar Cube, PushT and FourRoom starts repeated three times, Unified with revised timing and a boundary cost solved 448/450, H-JEPA 288/450 and LeWM 163/450 by the published limits. H-JEPA led on Cube at half the limit. Training and compute differed.

**[One controller on new episodes](shared/transfer/README.md)** · Unified solved 2,958 of 3,072 long pushes and 1,536 of 1,536 FourRoom attempts. These are three training fits evaluated on the same 1,536 cases. [Method](shared/unified.md) · [All commands](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-transfer.zip).

<!-- size-latency:start -->
## Model size and planning latency

[Optional search skipping](performance/bounded/README.md) reduced median first-call time on the M3 Max CPU to 7.23 ms on Cube and 7.56 ms on Reacher. It changed 13 first-hit times in 1,050 paired checks, with no change in success. It provided no speedup on PushT.

Times are for one input at a time after warm-up. The 95th percentile (p95) shows how long the slower calls took. FP32 size counts four bytes per parameter. Runtime memory also includes activations, search buffers and other state.

| Task and controller | Device | Output per call | Parameters | FP32 MiB | Median ms | p95 ms |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [PushT · Unified](performance/shared/apple/pusht_unified.json) | Apple M3 Max | 25-command plan | 3,588,993 | 13.69 | 86.25 | 88.37 |
| [PushT · Unified graph](performance/shared/rtx/pusht_unified_graph.json) | RTX PRO 6000 | 25-command plan | 3,588,993 | 13.69 | 38.32 | 38.46 |
| [PushT · Shared graph](performance/shared/a100/pusht_captured.json) | A100 | 25-command plan | 3,008,653 | 11.48 | 21.01 | 21.26 |
| [PushT · Unified graph](performance/shared/a100/pusht_unified_graph.json) | A100 | 25-command plan | 3,588,993 | 13.69 | 48.31 | 48.94 |
| [PushT · INTACT E5 Direct](performance/shared/a100/pusht_e5.json) | A100 | 25-command plan | 21,144,386 | 80.66 | 49.72 | 58.74 |
| [Tempo, traced](tempo/latency/native.json) | Apple M3 Max | 1 command | 938,353 | 3.58 | 38.12 | 58.92 |
| [Tempo, traced with brake skips](tempo/latency/brake_trace.json) | Apple M3 Max | 1 command | 938,353 | 3.58 | 28.94 | 51.76 |
| [Contour](tempo/latency/cpu_1_contour.json) | Apple M3 Max | 1 command | 80,741 | 0.31 | 46.76 | 69.64 |
| [Tempo, CUDA graph](tempo/latency/cuda_1_tempo.json) | NVIDIA RTX PRO 6000 Blackwell Server Edition | 1 command | 938,353 | 3.58 | 19.98 | 20.38 |
| [TwoRoom · Fiber](latency/tworoom.json) | CPU on A100 host | 25-command plan | 30,428 | 0.12 | 4.74 | 7.41 |
| [Reacher · Fiber](latency/reacher.json) | CPU on A100 host | 25-command plan | 22,110 | 0.08 | 4.45 | 5.22 |
| [Cube · Fiber](latency/cube.json) | A100 | 25-command plan | 2,655,791 | 10.13 | 7.51 | 11.75 |
| [Cube · LeWM](latency/cube.json) | A100 | 25-command plan | 18,034,628 | 68.80 | 562.15 | 567.36 |
| [PushT · Fiber Covered](performance/covered.json) | A100 | 25-command plan | 1,869,742 | 7.13 | 572.12 | 608.91 |
| [PushT · LeWM repeat](performance/covered.json) | A100 | 25-command plan | 18,034,478 | 68.80 | 555.71 | 560.34 |
| [PushT · H-JEPA L2](performance/first-pusht.json) | A100 | Fresh 10-command block | 23,222,714 | 88.59 | 4721.72 | 8113.23 |
| [PushT · LeWM (H-JEPA release)](performance/first-pusht.json) | A100 | Fresh 10-command block | 11,288,046 | 43.06 | 8643.02 | 15438.44 |
| [PushT · Unified graph, ten commands](performance/sparse/pusht.json) | A100 | Fresh 10-command block | 3,588,993 | 13.69 | 50.08 | 54.17 |

[Results by model and device](performance/README.md) · [Download timing summary](performance/calls.csv)

For the 25-command plans, Unified, Shared and E5 reobserve after five commands. The [longer public tasks](shared/interval/README.md) use ten-command blocks for the matched comparisons. Graph times exclude setup. Covered and the LeWM repeat are a separate standard PushT comparison. Tempo and Contour return a single command. A plan time cannot be divided by its length to estimate feedback latency.
<!-- size-latency:end -->

## Results by task

| Experiment | Inputs and task | Result | Records |
| --- | --- | --- | --- |
| [Shared and Unified on short tasks](shared/confirmation/results.md) | 5,376 pairs in four simulators | Later PushT 98.88% and 98.96%. Generated pushes 97.72% and 98.08% | [164,352 original](shared/confirmation/summary.json) · [16,128 Unified](shared/transfer/short.md) |
| [Unified on additional episodes](shared/transfer/README.md) | Long pushes and opposite-quadrant crossings | PushT 96.29%, FourRoom 100% | [27,648 trials](shared/transfer/outcomes.csv) |
| [When to try another path](shared/deadlines/README.md) | 834 more pushes, 856 more crossings | Unified 96.08% at 90, shorter retries 94.68% | [15,210 trials](shared/deadlines/outcomes.csv) |
| [Unified on familiar tasks](shared/transfer/public.md) | Five moves per image | 3,590 / 3,600 short, 448 / 450 long | [All checks](shared/transfer/public.json) |
| [Ten moves per image](shared/interval/README.md) | Same fits and 641 candidates, longer intervals between real observations | Additional pushes 91.93%, public long tasks 438 / 450 | [21,180 trials](shared/interval/summary.json) |
| [Why the block missed](shared/diagnosis/README.md) | Post hoc native replay | Both public misses failed position at the best joint step | [Command diagnostics](shared/diagnosis/initial.csv) |
| [Learning detours and visible routes](shared/routes/README.md) | 18,304 development runs, including controls and failures | Learned proposals 365 / 384 vs 313 off on long pushes. Route guidance 64 / 64 vs 21 without a map | [Pushes](shared/routes/proposals.csv) · [Navigation and controls](shared/routes/routes.csv) |
| [Long goals with the same shared policy](shared/horizon.md) | Three public H-JEPA panels, five-command feedback | Out of 150 per task, Cube 150, PushT 98, FourRoom 7 | [By start](shared/horizon.csv) · [Reset audit](shared/horizon.md#fourroom-correction) |
| [Shared public comparison](shared/familiar.md) | Five-command feedback, 300 familiar draws per task repeated with three fits | Fiber-JEPA Shared 3,583 / 3,600, earlier planner 3,314, INTACT E5 Direct 3,226 | [All draws](shared/familiar.csv) · [Prior work](shared/peer.md) |
| [One policy across four tasks](shared/README.md) | One checkpoint, same planner and no task ID, no initial actions | 247 / 256 validation starts. Separate specialists solved 254 | [Every first hit](shared/pilot.csv) · [Failures](shared/pilot-misses.json) |
| [Push-T Pro](pusht-pro/README.md) | RGB, replan every action, 10-step hold | 500 / 500 for each of three fits | [Registry](pusht-pro/lock.json) · [Test](pusht-pro/test) · [Models and traces](https://github.com/tomdif/FiberJepa/releases/tag/pusht-pro-v1) |
| [Tempo on Push-T Pro](tempo-pro/README.md) | Familiar T, 500 tasks per split, official 300-command evaluation | Four controllers tied at 100%. Test holds by 25 averaged 87.53% for Tempo and 74.73% for Contour. | [Every first hold](tempo-pro/first.csv) · [Comparisons](tempo-pro/summary.json) · [Grader output](tempo-pro/runs.json) |
| [Push-T Pro controls](pusht-pro/controls/README.md) | Five systems on 500 shared development tasks | 1,500 / 1,500 per arm. Contact paths saved 2.94 commands over smooth random paths. | [Intervals](pusht-pro/controls/summary.json) · [Receipts](pusht-pro/controls/dev) |
| [Early switch confirmation](tempo/clock/README.md) | 6,400 fresh puzzles, three fitted models and three timing rules | Early switch 88.14% by 25, 99.20% by 30 and 99.92% by 40. +0.67 points over the matched rule by 30. | [57,600 attempts](tempo/clock/attempts.csv) · [Intervals](tempo/clock/summary.json) |
| [Extra planning time](tempo/extensions/README.md) | Six rules, 5,120 new puzzles at three budgets | Early switch 87.14% by 25, 99.16% by 30, 99.88% by 40. Inconclusive brake comparison | [92,160 trials](tempo/extensions/attempts.csv) |
| [Choosing a second path](slip/counter/README.md) | 1,536 puzzles, exact reset, seven alternatives per observed push | Forecast error fell 25.98% against visual memory. Hits rose by 0.60 points. Motion-only training tied within uncertainty |
| [Across-job memory](slip/continuity/README.md) | 286,720 simulated attempts, including 10,240 prior jobs | Checking similarity gained 0.26 points at unchanged grip and lost 0.28 when grip changed | [All attempts](slip/continuity/attempts.csv) |
| [Prior task memory](slip/calibration/README.md) | Carry evidence across a different shape and camera | A quickly fading estimate solved 2,224 / 2,560 with the same grip and 2,109 when grip changed. Reset solved 2,175. | [Paired pilot](slip/calibration/summary.json) |
| [Changing the calibration history](slip/swap/README.md) | 61,440 trajectories at five grips, with 16 history assignments | Error at nine commands with visual memory from another start was 2.12 at matched grip vs 5.90 at a different grip | [Paired contrasts](slip/swap/summary.json) |
| [Learning from contact impulses](slip/transfer/README.md) | 291,840 trials with a hidden grip coefficient | Visual memory 85.00% vs 80.82% without memory at unfamiliar grips, +4.18 points [3.48, 4.91] | [Results](slip/transfer/summary.json) · [Protocol](slip/transfer/protocol.md) |
| [Shape and camera transfer](transfer/README.md) | Four matched planners, 25 commands including the hold | New shapes and views together. Fiber 125 / 4,320, Smooth 86, Chord 58, Static 110. | [Paired analysis](transfer/summary.json) · [Replays](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-transfer.html) |
| [Corner handoff](tempo/corners/handover/README.md) | 128 new L-shaped parts and cameras, 5,120 starts | By 80, handing back after one attempt reached 97.27% vs 96.23% with retries. Only 1.24% by 25. | [Results](tempo/corners/handover/summary.json) · [Monitoring disclosure](tempo/corners/handover/monitoring.md) |
| [Tempo transfer](tempo/results.md) | 240 fresh outline and camera pairs, 40 starts each, three fits | 87.56% by command 25 vs 74.57% for Contour. The pose-only motion fit reached 87.55%. | [Every result](tempo/outcomes.csv) · [Full analysis](tempo/summary.json) · [Replays](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-tempo.html) |
| [Tempo development](tempo/development/README.md) | Earlier shapes and cameras used for selection and failure analysis | 5,489 / 6,240 under 25 commands. All three fits missed 223 of the 2,080 starts. | [Practice and weights](tempo/README.md) · [All pilot scores](tempo/development/pilots.csv) · [Fresh study protocol](tempo/protocol.md) |
| [Contour](contour/README.md) | 60 fresh pairs with the same 25-command limit and 60 pairs repeated separately | Fresh panel, 5,416 / 7,200 for Contour and 1,401 for the prior aligned policy. Removing the latent matching loss produced 5,470. | [Twelve contrasts](contour/summary.json) · [Fresh grades](contour/fresh.csv) · [Replays](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-contour.html) |
| [Transfer replication](replication/README.md) | 60 new shape and camera pairs, 25 commands, four planners and two views of each start | Fiber 86 / 7,200 raw and 1,454 / 7,200 aligned. No clear advantage over the simpler conversion. | [All seven contrasts](replication/summary.json) · [Every attempt](replication/trials.csv) · [Figure](../docs/assets/replication.svg) |
| [Reacher transfer](decision/reaching/) | PushT selector applied to a separate task, cached Reacher calibration | Terminal 113 / 128, simple rank blend 112, task-specific D-JEPA 115 | [All fits](decision/reaching/scores.json) · [Paired patterns](decision/reaching/patterns.json) |
| [D-JEPA driving subset](decision/road/) | 200 held-out simulated scenes, 32 proposals, five logs | PDMS out of 100. Field 96.00, native 95.91, D-JEPA fusion 96.63 | [All fits](decision/road/scores.json) · [Paired log totals](decision/road/log-totals.json) |
| [D-JEPA option selection](decision/README.md) | 256 independent PushT episodes, 63 fixed plans each | Neighborhood selector 246, reference relational model 223, direct predictor 245. One of two primary comparisons passed. | [Paired results](decision/confirmation.json) · [Code](../experiments/decision/) |
| [Space on unused PushObj episodes](paarbench/turns/README.md) | 1,350 new episodes from three known outlines, three fits | Space 98.81% vs Orbit 89.09% by 100, +9.73 points [8.67, 10.77]. Motion control 99.23%. | [20,250 grades](paarbench/turns/reserve.csv) · [Contrasts](paarbench/turns/reserve.json) |
| [Space on public PushObj](paarbench/revisit/README.md) | Separate controller with known shapes and new RGB every command | 1,336 / 1,350 on Shift by 100 (98.96%). Motion-only 1,342. Public samples used before. | [All replays](paarbench/revisit/summary.json) · [Independent design](paarbench/turns/protocol.md) |
| [Branch opening test](paarbench/branch/README.md) | 1,750 new PushObj episodes plus 1,050 public draws | On fresh regular starts, 80.94% by ten against 79.13%. The gain fell short of two points |
| [PAARBench adaptation](paarbench/response.md) | Frozen predictor corrected online with the episode’s measured command response | Shift 153 / 450 (34.00%), up 4.00 points on Frozen and 6.89 behind AdaJEPA v2 | [Trials](paarbench/response-first.csv) · [Paired intervals](paarbench/response-results.json) |
| [PAARBench Bridge](paarbench/bridge.md) | Online motion feedback plus row-specific predictor updates | Shift 181 / 450 (40.22%), PushObj 420 / 600 (70.00%), PushT 229 / 450 (50.89%) | [First hits](paarbench/bridge-first.csv) · [Additional metrics](paarbench/frontier/bridge.json) |
| [PAARBench Chart](paarbench/chart.md) | Bridge plus visual corrections fitted on optional training videos | Shift 192 / 450 (42.67%), regular 417 / 600, PushT 199 / 450. Transfer to PushT was weaker than Bridge. | [Adaptation records](paarbench/chart-panels.json) · [By shape](paarbench/chart-switches.csv) |
| [PAARBench Delta](paarbench/delta.md) | Match visual changes along the path | Shift 194 / 450, regular 429 / 600, PushT 245 / 450 | [Scores](paarbench/delta-results.json) |
| [PAARBench Slope](paarbench/slope.md) | Add an ordering loss with equal continued training | Shift 193 / 450 vs 200 without the term, −1.56 points [−4.07, +0.90] | [Paired by shape and budget](paarbench/slope-switches.csv) |
| [PAARBench point mazes](paarbench/maze/README.md) | Same planner with and without action correction | 246 / 300 vs 232 / 300 on changed dynamics. On diverse layouts, 92 / 150 vs 109 for AdaJEPA v2. | [Paired outcomes](paarbench/maze/paired.json) · [All settings](paarbench/maze/results.json) |
| [PAARBench controller](paarbench/README.md) | PushObj and held-out PushObj Shift, joint pose and pusher target by 100 | Shift 338 / 1,350 (25.04%), regular 991 / 1,800 (55.06%) | [First hits](paarbench/frozen-first.csv) · [Upstream records](paarbench/upstream.csv) |
| [Standard public draws](standard/README.md) | TwoRoom, Reacher, Cube and PushT. Up to five prior actions for Fiber and INTACT. | Fiber 3,600 / 3,600, INTACT 3,437 / 3,600. Familiar public tasks. | [First hits](standard/official.csv) · [Splits](standard/split.json) |
| [Single-cube controls](cube/README.md) | 1,000 reserved starts, three fits and four ways to train or correct a 25-command plan | Fiber, Unprojected and Aligned 3,000 / 3,000 each. Inverse 2,999. | [Paired action errors](cube/summary.json) · [Trials](cube/trials.csv) |
| [Native evaluation](standard/README.md) | Same four environments without previous dataset actions | Fiber 600 / 600, LeWM 163 / 200 on 200 common starts | [First hits](standard/native.csv) |
| [Prospective PushT](standard/README.md) | 1,607 reserved source episodes | Covered 4,820 / 4,821, control 4,819 / 4,821 | [First hits](standard/prospective.csv) · [Failures](standard/prospective.json) |
| [CLEAR-LeWM](clear/README.md) | Four tasks, episode-restricted retraining and 50 commands | Strict PushT 900 / 900, Cube 789, Reacher 900, TwoRoom 894 | [First hits](clear/trials.csv) · [Published comparisons](clear/summary.json) · [Audits](clear/provenance.json) |
| [Endpoint constraints](standard/README.md) | Matched planner with fixed, slack or free endpoints | Fixed 5,821 / 6,000, calibrated free 5,826 / 6,000 on reserve | [Clustered estimates](standard/anchor.json) |
| [DROID](droid/README.md) | Offline prediction of a 36-step robot demonstration from the endpoint images | Mean skill 0.5310 on 16 curated clips. Uniform confirmation −3.1570 full, 0.4855 gated. | [Clip scores](droid/windows.csv) · [Fits and controls](droid/summary.json) |
| [H-JEPA tasks](hjepa/README.md) | Cube, PushT, Visual AntMaze and FourRoom in the authors' evaluator | Fiber 600 / 600, H-JEPA 392 / 600, LeWM 188 / 600 on 200 tasks with three fits each | [Matched first hits](hjepa/reference-first.csv) · [Checkpoints](hjepa/reference-runs.json) |
| [Faster Cube pickup](hjepa/stride/README.md) | 100 new pickup tasks, three fits, custom 15-command check | Retimed Fiber 300 / 300, H-JEPA L4 139 / 300, LeWM 33 / 300 | [First hits](hjepa/stride/first.csv) |
| [One motor model at five sizes](packing/kinetic.md#five-sizes-together) | 6,000 trials, 400 starts per size and model, first hit | Joint, Numeric and Physical each solved 2,000/2,000. Numeric saved 11.77 commands per full sixteen-cube rearrangement versus Joint. | [Replay](../docs/packing.md#shared-motor-transfer) · [Full call timings](packing/kinetic.md#eight-action-planner-latency) |
| [Surprise displacement](packing/recovery.md#results) | Move an already placed cube after 200 actions on 400 eight-cube starts | Joint and Numeric each recovered 400/400. Replaying the undisturbed actions recovered none. | [Audit all interventions](../docs/packing.md#displaced-cubes) |
| [A useful action from incomplete images](packing/ambiguity.md#can-the-agent-act-with-incomplete-evidence) | 1,024 further games with independent camera rigs | Stricter colors and early views gave 14,721/14,723 complete plans. With only the latest views, common presses gave 14,396 correct first choices with 249 deferrals. | [Decisions](packing/partial.json) · [All errors](packing/ambiguity_blind.csv) |
| [Align two unrelated camera streams](packing/sensors.md#results) | 128 episodes of switch play, two separately learned visual sensors with shared wrist coordinates | 1,820/1,835 exact shortest press sets across rigs using action history, 1,102 with single observations. | [Errors](packing/sensors_misses.json) · [Rebuild](../docs/packing.md#cross-camera-switches) |
| [RGB-to-RGB switch control](packing/press.md#results) | 400 matched simulator starts, no button state or event labels at inference | Same neural motor with action memory 400/400, latest view 266/400, initial view 383/400. With memory a simple gain tied and used 11.92 fewer commands. | [All four runs](packing/press_results.csv) · [Recompute](../docs/packing.md#visual-press-execution) |
| [Lights Out](packing/lights.md#results) | Five 4 × 6 boards with 80 resets each, state observations | 400 / 400 for all four methods. GripJEPA saves 8.27 commands over affine. | [Replay all actions](../docs/packing.md#lights-out) · [Every relative board](packing/distance.md#results) |
| [Keeping 32 placements within 10 mm](packing/parking.md#results) | 400 new layouts including 100 dense permutations, release and settling required | Rim and Shelf each passed 400, Graph 395. Shelf saved 986.61 commands on permutations. | [All 1,600 trials](packing/parking.csv) |
| [Twelve-cube image goals](packing/cameras.md#twelve-cubes) | Calibrated RGB input and arm sensors | 397/400 four views and 393/400 two views. An optical filter later corrected 8 of the 10 timeouts. | [Trials](packing/cameras12.csv) · [Diagnostics](packing/seam_twelve.csv) |
| [Sixteen-cube image goals](packing/cameras.md#sixteen-cubes) | Current and desired poses inferred from calibrated RGB views | 400/400 four views, 399/400 two views. Of 320 full scrambles only 120 finished by 1,500 commands with four views. | [Replay](../docs/packing.md#camera-inputs) · [Trials](packing/cameras16.csv) |
| [Fresh eight-cube camera test](packing/seams.md#fresh-results) | 400 new starts with two or four cameras | A five-pixel opening raised two-view success from 379/400 to 399/400. The remaining timeout also occurred on four views. | [Substep audit](packing/seams.md#the-shared-failure) |
| [Eight-cube image goals](packing/cameras.md#eight-cubes) | Calibrated RGB views and arm sensors, shared motor network, no live object coordinates | 397/400 with four views, 380/400 with two. Four cameras plus XYZ goals reached 400/400. | [Reproduction](../docs/packing.md#camera-inputs) · [Three misses](packing/seams.md) |
| [New 32-cube layouts](packing/dense.md#twenty-four-and-thirty-two-cubes) | 400 full rearrangements, 6,000 actions, ten final checks with the hand clear | GripJEPA reached 399, passed 112 after settling. Affine passed 110. | [Follow-up](packing/withdraw.md) |
| [Object-count transfer](packing/README.md#all-five-sizes) | 2, 4, 8, 12 and 16 cubes. Official state and XYZ goals. | 1,999 / 2,000 for GripJEPA, affine and static gain with the new planner. [One tower failure](packing/supports.md). | [Replay all 10,000 evaluations](../docs/packing.md) |
| [Eight commands between observations](packing/chunks.md#sixteen-cubes) | Seven controllers, five sizes, 14,000 episodes, state and XYZ goals | GripJEPA and its state-loss control each reached 2,000 / 2,000. Learned forecasts saved 581 commands per full sixteen-cube rearrangement. | [Compare on identical actions](packing/forecast.md#results) · [Shared motor predictor](multimodal/motor.md#transfer-to-sixteen-cubes) |
| [Sixteen-cube rearrangement](packing/README.md#sixteen-cube-results) | W0 custom tasks, state and XYZ goals, 3,000 actions | New planner 400 / 400 with each of four responses. Basic rule 265 / 400 with the same local network. | [Replay and controls](packing/cube16.json) |
| [OGBench manipulation](multi/README.md) | RGB, arm measurements and XYZ goals for 2, 3, 4 or 8 cubes | 750 / 750 for each smaller set, 749 / 750 for eight cubes | [Breakdown](multi/ogbench.json) |
| [Image-only execution](multi/README.md#what-changes-with-just-the-images) | Current and goal RGB without live arm measurements or goal coordinates | 747 / 750 with two cubes, 746 / 750 with three | [RGB breakdown](multi/rgb.json) |
| [Eight-cube controls](multi/README.md) | Same 250 independent resets and target coordinates | Four systems tied at 750 / 750. The affine controller used the fewest actions. | [Paired results](multi/paired.json) |
| [Simulated fixture](multi/README.md) | Withdraw and settle within 10 mm under prescribed disturbances | Four cubes 500 / 500, eight cubes 200 / 200 | [Development and confirmation](multi/fixture.json) |
| [BEHAVIOR-1K radio](behavior/public.md) | Public simulation, head RGB-D and proprioception, unofficial Isaac Sim 6.2 run | 10 / 10 for each of Fiber, Linear and Direct | [Every trial](behavior/public.csv) · [Selected paths](behavior/reach-pairs.csv) |
| [Tempo CPU latency](tempo/latency/README.md) | One new RGB frame to one action, Apple M3 Max | A one-thread trace matched 3,000 actions at a median 38.12 ms. Skipping unused searches reduced this to 28.94 ms. | [Full search](tempo/latency/native.json) · [Skipping](tempo/latency/brake_trace.json) |
| [Latency](latency/README.md) | One image pair to 25 actions | 50 timed examples after five warm-ups per model | [Raw timings](latency) |

## What limits transfer under 25 commands?

- [The original experiment](transfer/README.md) and [replication](replication/README.md) separate shape and camera changes. [Contour](contour/README.md) learns contact motion with an estimated silhouette.
- [Tempo](tempo/README.md) adds an estimate of time remaining. [Search variations](tempo/followup/README.md), [contact proposals](tempo/impact/README.md), [repeated practice](tempo/tournament/README.md) and [opening actions](tempo/opening/README.md) show what happened on familiar problems. Only two of the sixteen wins from changing the first search involved earlier object movement at the two-unit threshold.
- [Hindsight search](tempo/boundary/README.md) and [branching search](tempo/boundary/beam.md) use the simulator to find feasible paths. The hindsight searches have access to the true state and previous attempts. The scored controllers receive images.
- [Pacing](tempo/pacing/README.md), [recovery](tempo/grace/README.md), [braking](tempo/brake/README.md) and [early switching](tempo/backup/README.md) compare time budgets. The [corner pilot](tempo/corners/README.md) examines a deliberately difficult start distribution.

## Evaluation still in progress

- [Memory across two tasks](slip/continuity/README.md) found no clear benefit from selective memory when half of the contacts changed.
- [H-JEPA reference runs](../scripts/reference_h.py) rerun upstream checkpoints. The [DROID comparison](droid/references.md) covers all 16 clips, three released checkpoint families and a separate learning rate check. The [four simulator comparisons](hjepa/README.md) report success by command count.

## Verify the results

Use `make check` after [installation](../README.md#try-it-on-cpu) for unit tests and offline result checks. Consult the guide for each suite to distinguish raw records, recomputed summaries and independent replications. Download large files from [GitHub Releases](https://github.com/tomdif/FiberJepa/releases). The [third-party index](../THIRD_PARTY.md) identifies external data and reference implementations.
