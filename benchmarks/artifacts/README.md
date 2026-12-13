# Checkpoints and trial records

Use the [research release](https://github.com/tomdif/FiberJepa/releases/tag/research-v1) for the standard, long-horizon and manipulation studies. The [Push-T Pro release](https://github.com/tomdif/FiberJepa/releases/tag/pusht-pro-v1) has the three primary Push-T Pro checkpoints and traces. Both are public. You can inspect a manifest before downloading any large file.

## Download and verify

Start in a clean checkout with Python 3.11 or later. The two downloaders use only the standard library. The research installer checks the archive and each payload against the hashes in this repository. It reuses matching files and refuses to replace a conflicting file.

```bash
python tools/artifacts.py list
python tools/artifacts.py fetch standard-models multi-models
python tools/artifacts.py verify standard-models multi-models
```

For the full collection including exploratory and superseded experiments, use a clean directory. The last two commands verify the primary Pro traces and the separate development controls.

```bash
python tools/artifacts.py fetch --all
python tools/artifacts.py verify --all
python tools/fetch_pro.py --with-traces
python tools/check_pro.py --weights --traces results/pro
python tools/check_ablations.py --traces results/pro
```

To keep your own experimental outputs separate, use `python tools/artifacts.py fetch --root archive standard-runs` or specify `--from-dir` with a directory of downloaded ZIPs. Run evaluation scripts in a different checkout to avoid mixing published trials with new ones. A fresh run can differ across devices and simulator versions.

## Research release contents

<!-- inventory -->
113 ZIP archives contain **74,265 files** including **250 PyTorch checkpoints**. Downloading all of them takes 7,044.4 MB. The installed files occupy 9.11 GB. Counts include controls and exploratory models. The three primary Pro checkpoints are separate.

| Download | MB | Files | Contents | Digests |
| --- | ---: | ---: | --- | --- |
| [branch-fresh](https://github.com/tomdif/FiberJepa/releases/download/research-v1/branch-fresh.zip) | 286.3 | 1,085 | Five-command replanning on the fresh PushObj population with action sequences, checkpoint errors, frame digests and proposal receipts | [SHA-256](branch-fresh.json) |
| [branch-models](https://github.com/tomdif/FiberJepa/releases/download/research-v1/branch-models.zip) | 17.5 | 36 | Five ways of learning the consequences of each first push, three training seeds and matched decision-tree validation. Requires orbit-controls | [SHA-256](branch-models.json) |
| [branch-pilot](https://github.com/tomdif/FiberJepa/releases/download/research-v1/branch-pilot.zip) | 18.5 | 66 | Five-command replanning on the pilot PushObj population with action sequences, checkpoint errors, frame digests and proposal receipts | [SHA-256](branch-pilot.json) |
| [branch-points](https://github.com/tomdif/FiberJepa/releases/download/research-v1/branch-points.zip) | 6.6 | 12 | Six Branch score controls with either a single endpoint target or three follow-up quantities at the nominal pose | [SHA-256](branch-points.json) |
| [branch-public](https://github.com/tomdif/FiberJepa/releases/download/research-v1/branch-public.zip) | 73.6 | 273 | Five-command replanning on the public PushObj population with action sequences, checkpoint errors, frame digests and proposal receipts | [SHA-256](branch-public.json) |
| [clear-models](https://github.com/tomdif/FiberJepa/releases/download/research-v1/clear-models.zip) | 51.5 | 46 | Restricted retraining, episode lists and model digests for transfer experiments | [SHA-256](clear-models.json) |
| [clear-runs](https://github.com/tomdif/FiberJepa/releases/download/research-v1/clear-runs.zip) | 5.1 | 76 | CLEAR-LeWM strict and moderate task outcomes, control streams and protocol audits | [SHA-256](clear-runs.json) |
| [contour-models](https://github.com/tomdif/FiberJepa/releases/download/research-v1/contour-models.zip) | 3.7 | 12 | Twelve contact-frame checkpoints, including the T-only and representation-loss controls | [SHA-256](contour-models.json) |
| [contour-pilots](https://github.com/tomdif/FiberJepa/releases/download/research-v1/contour-pilots.zip) | 78.1 | 1,576 | Development only, 76 exploratory settings with 54,880 recorded attempts, three swept models and their play data | [SHA-256](contour-pilots.json) |
| [contour-play](https://github.com/tomdif/FiberJepa/releases/download/research-v1/contour-play.zip) | 22.7 | 402 | 40,000 synthetic episodes, measured outlines, RGB-derived states and actions for training and validation | [SHA-256](contour-play.json) |
| [contour-runs](https://github.com/tomdif/FiberJepa/releases/download/research-v1/contour-runs.zip) | 129.3 | 5,400 | 108,000 replayed attempts across 11 fresh and 4 repeated conditions including measured shapes and action traces | [SHA-256](contour-runs.json) |
| [counter-0](https://github.com/tomdif/FiberJepa/releases/download/research-v1/counter-0.zip) | 626.3 | 273 | Alternative-path predictions from the 64 reserved practice groups, fit 0 and shared references | [SHA-256](counter-0.json) |
| [counter-3072](https://github.com/tomdif/FiberJepa/releases/download/research-v1/counter-3072.zip) | 534.0 | 170 | Alternative-path predictions from the 64 reserved practice groups, fit 3072 | [SHA-256](counter-3072.json) |
| [counter-42](https://github.com/tomdif/FiberJepa/releases/download/research-v1/counter-42.zip) | 534.3 | 170 | Alternative-path predictions from the 64 reserved practice groups, fit 42 | [SHA-256](counter-42.json) |
| [counter-dev](https://github.com/tomdif/FiberJepa/releases/download/research-v1/counter-dev.zip) | 314.0 | 145 | Development predictions for an observed path and a different course from the same reset. Seed 0 plus all six reference rules | [SHA-256](counter-dev.json) |
| [counter-models](https://github.com/tomdif/FiberJepa/releases/download/research-v1/counter-models.zip) | 33.3 | 30 | Thirty fitted alternative-path predictors, each with its training history. Requires tempo-models and slip-fits | [SHA-256](counter-models.json) |
| [counter-sectors](https://github.com/tomdif/FiberJepa/releases/download/research-v1/counter-sectors.zip) | 136.3 | 322 | Simulated practice contacts in eight angular sectors. Positions, impulses, moments and solver consistency checks for 6,451,200 commands | [SHA-256](counter-sectors.json) |
| [cube-commands](https://github.com/tomdif/FiberJepa/releases/download/research-v1/cube-commands.zip) | 15.9 | 72 | Cube control study, 19,800 regenerated plans, deviations from demonstrated actions and action hashes | [SHA-256](cube-commands.json) |
| [cube-controls](https://github.com/tomdif/FiberJepa/releases/download/research-v1/cube-controls.zip) | 59.5 | 6 | Aligned and inverse-only Cube retraining controls | [SHA-256](cube-controls.json) |
| [cube-runs](https://github.com/tomdif/FiberJepa/releases/download/research-v1/cube-runs.zip) | 1.4 | 102 | Single Cube trials including all three control fits | [SHA-256](cube-runs.json) |
| [development-models](https://github.com/tomdif/FiberJepa/releases/download/research-v1/development-models.zip) | 64.4 | 7 | Exploratory fits including an intermediate Cube pilot, excluded from primary comparisons | [SHA-256](development-models.json) |
| [droid-crossbuild](https://github.com/tomdif/FiberJepa/releases/download/research-v1/droid-crossbuild.zip) | 0.1 | 6 | Independent A100 reproduction of all 144 alternate step-size H-JEPA predictions on DROID. Compare with solver-droid | [SHA-256](droid-crossbuild.json) |
| [droid-models](https://github.com/tomdif/FiberJepa/releases/download/research-v1/droid-models.zip) | 112.4 | 7 | Recorded robot path prediction and controls | [SHA-256](droid-models.json) |
| [droid-runs](https://github.com/tomdif/FiberJepa/releases/download/research-v1/droid-runs.zip) | 53.9 | 7 | DROID action forecasts, comparison paths, metrics and disjoint split registry | [SHA-256](droid-runs.json) |
| [fixture-runs](https://github.com/tomdif/FiberJepa/releases/download/research-v1/fixture-runs.zip) | 50.3 | 37 | Simulated precision tests, perturbations, development and confirmation | [SHA-256](fixture-runs.json) |
| [long-models](https://github.com/tomdif/FiberJepa/releases/download/research-v1/long-models.zip) | 23.8 | 7 | Visual AntMaze and corrected FourRoom policies | [SHA-256](long-models.json) |
| [long-runs](https://github.com/tomdif/FiberJepa/releases/download/research-v1/long-runs.zip) | 3.3 | 42 | Fiber on H-JEPA tasks, auxiliary comparisons and episode audits | [SHA-256](long-runs.json) |
| [multi-models](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multi-models.zip) | 31.8 | 17 | Multi-cube sensing, arm and grip models, state-only controls and calibration | [SHA-256](multi-models.json) |
| [multi-runs](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multi-runs.zip) | 144.2 | 76 | OGBench two, three, four and eight cubes, RGB controls and development runs | [SHA-256](multi-runs.json) |
| [orbit-controls](https://github.com/tomdif/FiberJepa/releases/download/research-v1/orbit-controls.zip) | 0.6 | 3 | Orbit predictors without the next-embedding objective, matched seeds and fitting schedule | [SHA-256](orbit-controls.json) |
| [orbit-models](https://github.com/tomdif/FiberJepa/releases/download/research-v1/orbit-models.zip) | 0.6 | 3 | Three contact predictors trained on four PAARBench shapes, with learned actuator coefficients | [SHA-256](orbit-models.json) |
| [orbit-pilots](https://github.com/tomdif/FiberJepa/releases/download/research-v1/orbit-pilots.zip) | 4.9 | 28 | PAARBench controller development and quick checks on the regular selection draws with exact replay | [SHA-256](orbit-pilots.json) |
| [orbit-test](https://github.com/tomdif/FiberJepa/releases/download/research-v1/orbit-test.zip) | 59.1 | 252 | Image-only Orbit and matched control trials with commands, frame hashes and regraded distances | [SHA-256](orbit-test.json) |
| [paar-bridge](https://github.com/tomdif/FiberJepa/releases/download/research-v1/paar-bridge.zip) | 1.3 | 51 | PAARBench Bridge test and selection with per-replan metrics | [SHA-256](paar-bridge.json) |
| [paar-chart](https://github.com/tomdif/FiberJepa/releases/download/research-v1/paar-chart.zip) | 0.8 | 30 | Fixed Fiber Chart evaluation on the three PAARBench pushing settings | [SHA-256](paar-chart.json) |
| [paar-charts](https://github.com/tomdif/FiberJepa/releases/download/research-v1/paar-charts.zip) | 2.8 | 2 | PushObj and PushT visual correction networks fitted to the optional PAARBench training data | [SHA-256](paar-charts.json) |
| [paar-control](https://github.com/tomdif/FiberJepa/releases/download/research-v1/paar-control.zip) | 0.3 | 9 | PAARBench Bridge ablation on shifted targets with per-replan metrics | [SHA-256](paar-control.json) |
| [paar-delta](https://github.com/tomdif/FiberJepa/releases/download/research-v1/paar-delta.zip) | 0.8 | 30 | Fiber Delta fixed-parameter runs across the three PAARBench pushing settings | [SHA-256](paar-delta.json) |
| [paar-deltas](https://github.com/tomdif/FiberJepa/releases/download/research-v1/paar-deltas.zip) | 3.7 | 2 | PushObj and PushT residual predictors trained on visual displacements. Also requires paar-charts | [SHA-256](paar-deltas.json) |
| [paar-frozen](https://github.com/tomdif/FiberJepa/releases/download/research-v1/paar-frozen.zip) | 8.7 | 63 | PAARBench PushObj and PushObj Shift, 3,150 replayed controller trials, commands and errors | [SHA-256](paar-frozen.json) |
| [paar-maze](https://github.com/tomdif/FiberJepa/releases/download/research-v1/paar-maze.zip) | 0.5 | 22 | Four PAARBench maze settings with Transport, standard selection and two matched ablations | [SHA-256](paar-maze.json) |
| [paar-response](https://github.com/tomdif/FiberJepa/releases/download/research-v1/paar-response.zip) | 1.4 | 51 | PAARBench Response test and selection with per-replan metrics | [SHA-256](paar-response.json) |
| [paar-slope](https://github.com/tomdif/FiberJepa/releases/download/research-v1/paar-slope.zip) | 1.0 | 39 | Fiber Slope and matched continuation under the PAARBench planner | [SHA-256](paar-slope.json) |
| [paar-slopes](https://github.com/tomdif/FiberJepa/releases/download/research-v1/paar-slopes.zip) | 7.4 | 4 | Directional training and equal-duration controls on the visual correction for PushObj and PushT. Requires paar-charts and paar-deltas | [SHA-256](paar-slopes.json) |
| [paired-runs](https://github.com/tomdif/FiberJepa/releases/download/research-v1/paired-runs.zip) | 113.5 | 16 | Matched eight-cube runs, including action arrays, call times, goal and initial hashes | [SHA-256](paired-runs.json) |
| [pro-controls](https://github.com/tomdif/FiberJepa/releases/download/research-v1/pro-controls.zip) | 33.7 | 51 | Development-only Push-T Pro training controls and all proposal traces | [SHA-256](pro-controls.json) |
| [radio-models](https://github.com/tomdif/FiberJepa/releases/download/research-v1/radio-models.zip) | 0.1 | 2 | R1Pro arm prediction, fitted link geometry and two residual networks trained on public demonstrations | [SHA-256](radio-models.json) |
| [radio-public](https://github.com/tomdif/FiberJepa/releases/download/research-v1/radio-public.zip) | 1.6 | 48 | Thirty BEHAVIOR-1K radio evaluations with raw scores, commands, initial observation hashes and run receipts | [SHA-256](radio-public.json) |
| [replication-runs](https://github.com/tomdif/FiberJepa/releases/download/research-v1/replication-runs.zip) | 70.0 | 2,880 | 60 new shapes and cameras, 57,600 paired raw and rectified replays with all fitted matrices | [SHA-256](replication-runs.json) |
| [revisit](https://github.com/tomdif/FiberJepa/releases/download/research-v1/revisit.zip) | 29.8 | 126 | Space controller and objective control on the original public PAARBench PushObj and Shift draws | [SHA-256](revisit.json) |
| [shared-base](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-base.zip) | 22.8 | 66 | Matched shared models trained on narrower source episodes. Both weights and every validation action under all sixteen settings | [SHA-256](shared-base.json) |
| [shared-feedback](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-feedback.zip) | 2.5 | 48 | Local comparison with the released INTACT E5 actors under five-command visual feedback. Every action on the original public starts, no external weights | [SHA-256](shared-feedback.json) |
| [shared-peer](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-peer.zip) | 2.4 | 48 | Re-evaluation of INTACT Direct shared-encoder E5 on the public draws. No upstream weights | [SHA-256](shared-peer.json) |
| [shared-pilot](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-pilot.zip) | 12.2 | 65 | Four-task feasibility study with a single pooled policy, six schedules, specialist comparisons, every validation action and trained shared weights | [SHA-256](shared-pilot.json) |
| [slip-calibration](https://github.com/tomdif/FiberJepa/releases/download/research-v1/slip-calibration.zip) | 20.7 | 448 | A visual history from a different object. Paired calibration, reversed grip and reset controls on 16 development groups | [SHA-256](slip-calibration.json) |
| [slip-compatible](https://github.com/tomdif/FiberJepa/releases/download/research-v1/slip-compatible.zip) | 17.7 | 384 | Visual agreement across paired histories. Six memory conditions on 2,560 development attempts each | [SHA-256](slip-compatible.json) |
| [slip-fits](https://github.com/tomdif/FiberJepa/releases/download/research-v1/slip-fits.zip) | 2.2 | 6 | Matched visual memory, impulse, material and control fits for contact transfer. Requires tempo-models | [SHA-256](slip-fits.json) |
| [slip-pilot](https://github.com/tomdif/FiberJepa/releases/download/research-v1/slip-pilot.zip) | 25.1 | 640 | 25-command camera feedback on the same sixteen shape and camera groups at five grips, with eight controllers | [SHA-256](slip-pilot.json) |
| [slip-practice](https://github.com/tomdif/FiberJepa/releases/download/research-v1/slip-practice.zip) | 103.0 | 322 | Paired RGB measurements and training-only impulses from replays at five friction settings. Commands and initial frames are in tempo-tournament | [SHA-256](slip-practice.json) |
| [slip-repeats](https://github.com/tomdif/FiberJepa/releases/download/research-v1/slip-repeats.zip) | 4.4 | 12 | Two additional seeds for each of the six matched memory and impulse predictors. Requires tempo-models | [SHA-256](slip-repeats.json) |
| [slip-swap](https://github.com/tomdif/FiberJepa/releases/download/research-v1/slip-swap.zip) | 97.2 | 16 | Fifteen trained grip memories on matched and exchanged calibration histories, forecast errors for 64 groups | [SHA-256](slip-swap.json) |
| [slip-trust](https://github.com/tomdif/FiberJepa/releases/download/research-v1/slip-trust.zip) | 18.7 | 482 | Learned interpolation between the nominal predictor and contact memory, including six development runs and two risk models | [SHA-256](slip-trust.json) |
| [solver-droid](https://github.com/tomdif/FiberJepa/releases/download/research-v1/solver-droid.zip) | 0.5 | 24 | Upstream trajectory optimizers on the 16 curated DROID clips, action predictions and solver records | [SHA-256](solver-droid.json) |
| [solver-simulator](https://github.com/tomdif/FiberJepa/releases/download/research-v1/solver-simulator.zip) | 1.1 | 24 | Released H-JEPA and LeWM controllers on 200 public tasks, 24 sets of solver and first-hit records | [SHA-256](solver-simulator.json) |
| [standard-models](https://github.com/tomdif/FiberJepa/releases/download/research-v1/standard-models.zip) | 53.7 | 29 | Four standard environments, contact controls and fitted priors | [SHA-256](standard-models.json) |
| [standard-runs](https://github.com/tomdif/FiberJepa/releases/download/research-v1/standard-runs.zip) | 49.7 | 645 | Local, native and prospective results, planner controls, diagnostic panels and timing records | [SHA-256](standard-runs.json) |
| [stride](https://github.com/tomdif/FiberJepa/releases/download/research-v1/stride.zip) | 1.7 | 86 | Cube pickup timing study, 16 development rules, two checks and two solver pilots, all public Fiber reruns and reserved cases including released solvers | [SHA-256](stride.json) |
| [superseded](https://github.com/tomdif/FiberJepa/releases/download/research-v1/superseded.zip) | 0.1 | 7 | Excluded FourRoom fits with training overlap, retained only for provenance | [SHA-256](superseded.json) |
| [tempo-additional](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-additional.zip) | 51.2 | 966 | Three further development-only sets from the Tempo teacher, excluded from registered training and evaluation | [SHA-256](tempo-additional.json) |
| [tempo-backup](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-backup.zip) | 15.1 | 312 | Timing decisions and a direction-aware brake on two familiar development draws | [SHA-256](tempo-backup.json) |
| [tempo-beam](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-beam.zip) | 0.2 | 44 | Hindsight development searches with fresh branches for 96 cases, plus corner replays and perturbation counts | [SHA-256](tempo-beam.json) |
| [tempo-boundary](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-boundary.zip) | 0.1 | 28 | Exact development replays of hindsight searches on 132 misses with 25 through 34 commands | [SHA-256](tempo-boundary.json) |
| [tempo-brake](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-brake.zip) | 20.2 | 416 | Stopping rules on RGB-derived poses for both development draws at 40 commands | [SHA-256](tempo-brake.json) |
| [tempo-clock](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-clock.zip) | 69.7 | 1,440 | Independent timing comparison on 6,400 previously unused starts, 160 shape and camera pairs and three fits | [SHA-256](tempo-clock.json) |
| [tempo-corners](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-corners.zip) | 104.0 | 960 | Independent boundary challenge with five controllers on tucked starts, including paired command records | [SHA-256](tempo-corners.json) |
| [tempo-development](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-development.zip) | 154.5 | 3,576 | Tempo development, 143,040 attempts across 131 exploratory controller fits and draws | [SHA-256](tempo-development.json) |
| [tempo-diagnostics](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-diagnostics.zip) | 23.2 | 462 | Development only, including extra time, simulator-assisted hindsight and corner probes | [SHA-256](tempo-diagnostics.json) |
| [tempo-diversity](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-diversity.zip) | 22.9 | 468 | Using predicted contact codes, movement or actions to retain varied branches for the next search round | [SHA-256](tempo-diversity.json) |
| [tempo-echo](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-echo.zip) | 23.0 | 468 | Using disagreement between the predicted contact code and the code of the predicted motion to rank planned pushes | [SHA-256](tempo-echo.json) |
| [tempo-extensions](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-extensions.zip) | 111.8 | 2,304 | Paired trials for six braking and timing policies at 25, 30 and 40 commands on 128 new shape and camera pairs | [SHA-256](tempo-extensions.json) |
| [tempo-followup](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-followup.zip) | 42.2 | 836 | Pushing follow-ups on familiar development draws, all paths, timing models and inverse proposals | [SHA-256](tempo-followup.json) |
| [tempo-fractional](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-fractional.zip) | 23.2 | 468 | Image measurement ablations with matching board transforms, outlines and 384 forecasts | [SHA-256](tempo-fractional.json) |
| [tempo-gap](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-gap.zip) | 28.7 | 64 | Sixteen RGB recovery rules without the main planner on 64 familiar corner groups | [SHA-256](tempo-gap.json) |
| [tempo-goalset](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-goalset.zip) | 25.5 | 520 | Aiming candidate pushes at the near side, edges, and past the goal with unchanged costs and grading | [SHA-256](tempo-goalset.json) |
| [tempo-grace](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-grace.zip) | 15.1 | 312 | Post-deadline planning development trials at 40 commands | [SHA-256](tempo-grace.json) |
| [tempo-impact](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-impact.zip) | 15.7 | 269 | Contact-aligned model, development paths and timing on original tasks for fit 0 | [SHA-256](tempo-impact.json) |
| [tempo-knots](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-knots.zip) | 34.4 | 472 | Approach, half-motion and terminal image events for allocating corrections to command proposals | [SHA-256](tempo-knots.json) |
| [tempo-latency](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-latency.zip) | 6.2 | 3 | Common RGB input streams for policy timing from 120 development episodes | [SHA-256](tempo-latency.json) |
| [tempo-lookahead](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-lookahead.zip) | 17.8 | 364 | Timing forecasts at predicted movement events, on the same 384 candidate budget | [SHA-256](tempo-lookahead.json) |
| [tempo-models](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-models.zip) | 14.2 | 21 | Twenty-one registered Tempo checkpoints, including contact predictors, time estimators, inverse flows and controls | [SHA-256](tempo-models.json) |
| [tempo-opening](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-opening.zip) | 17.8 | 364 | Paired trajectories after replacing the first one or three decisions of Tempo | [SHA-256](tempo-opening.json) |
| [tempo-pace](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-pace.zip) | 28.3 | 584 | Exploratory 40-command RGB pacing policies, two development draws with seed 0 | [SHA-256](tempo-pace.json) |
| [tempo-pin](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-pin.zip) | 45.2 | 218 | Tucked corner development trials with commands and separate sliding and wedging probes | [SHA-256](tempo-pin.json) |
| [tempo-practice](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-practice.zip) | 80.5 | 1,489 | 20,000 play and 153,600 practice episodes, including validation groups, generated from simulated RGB and commands | [SHA-256](tempo-practice.json) |
| [tempo-pro](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-pro.zip) | 71.8 | 96 | Public Push-T Pro grading, RGB measurements and physical replay for four controllers | [SHA-256](tempo-pro.json) |
| [tempo-pry](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-pry.zip) | 143.5 | 64 | Privileged eight-command forks at the first pry on completed corner trials. Requires tempo-corners | [SHA-256](tempo-pry.json) |
| [tempo-rail](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-rail.zip) | 22.9 | 468 | Change the contact point while protecting the more strongly driven command axis | [SHA-256](tempo-rail.json) |
| [tempo-rally](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-rally.zip) | 20.4 | 416 | Action proposal and temporal subgoal comparisons on two practice draws | [SHA-256](tempo-rally.json) |
| [tempo-reclaim](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-reclaim.zip) | 17.1 | 160 | Reserve uninterrupted planning time after one corner recovery on sixteen known groups | [SHA-256](tempo-reclaim.json) |
| [tempo-rescue](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-rescue.zip) | 17.2 | 160 | Full controller pressure and slide variation on sixteen development corner groups | [SHA-256](tempo-rescue.json) |
| [tempo-runs-0](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-runs-0.zip) | 290.4 | 11,520 | Tempo registered transfer, all 24 arms and physical trajectories for seed 0 | [SHA-256](tempo-runs-0.json) |
| [tempo-runs-3072](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-runs-3072.zip) | 290.6 | 11,520 | Tempo registered transfer, all 24 arms and physical trajectories for seed 3072 | [SHA-256](tempo-runs-3072.json) |
| [tempo-runs-42](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-runs-42.zip) | 290.6 | 11,520 | Tempo registered transfer, all 24 arms and physical trajectories for seed 42 | [SHA-256](tempo-runs-42.json) |
| [tempo-secant](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-secant.zip) | 23.2 | 468 | Paired trials using the first forecast population to estimate local command corrections | [SHA-256](tempo-secant.json) |
| [tempo-select](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-select.zip) | 30.5 | 624 | Fixed candidate reranking sweeps and paired paths on two practice draws | [SHA-256](tempo-select.json) |
| [tempo-slide](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-slide.zip) | 221.4 | 64 | Sixteen-command forks from the first recorded slide of wedged L shapes with physical response logs. Requires tempo-corners | [SHA-256](tempo-slide.json) |
| [tempo-swivel](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-swivel.zip) | 21.1 | 419 | Paired tests of contact and rotation residuals with frozen proposals and scoring | [SHA-256](tempo-swivel.json) |
| [tempo-teachers](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-teachers.zip) | 17.2 | 12 | Six earlier time and action models including the practice teachers, with six additional development checkpoints | [SHA-256](tempo-teachers.json) |
| [tempo-tournament-fits](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-tournament-fits.zip) | 16.1 | 7 | Four continuation models and three action proposals trained on repeated attempts, with diagnostic curves | [SHA-256](tempo-tournament-fits.json) |
| [tempo-tournament](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-tournament.zip) | 192.3 | 1,026 | Eight opening attempts per practice start, containing image measurements, proposals and commands | [SHA-256](tempo-tournament.json) |
| [transfer-runs](https://github.com/tomdif/FiberJepa/releases/download/research-v1/transfer-runs.zip) | 39.7 | 288 | Shape and camera transfer, 34,560 replayed trials with all actions, poses, measurements and receipts | [SHA-256](transfer-runs.json) |
| [turns-practice](https://github.com/tomdif/FiberJepa/releases/download/research-v1/turns-practice.zip) | 15.5 | 56 | Source-disjoint PushObj practice trials with image hashes, full commands and checkpoint errors for the rectangle study | [SHA-256](turns-practice.json) |
| [turns-reserve](https://github.com/tomdif/FiberJepa/releases/download/research-v1/turns-reserve.zip) | 101.4 | 405 | Source-disjoint PushObj reserve trials with image hashes, full commands and checkpoint errors for the rectangle study | [SHA-256](turns-reserve.json) |
<!-- end inventory -->

Each manifest specifies the filename, size and SHA-256 digest for the ZIP and for every installed file. When available, checkpoint entries also include the seed, training step and configuration fields. Each ZIP includes attribution and a `SHA256SUMS` list. The installer extracts payload files into `models/` and `results/`. Synthetic play archives also install the numeric groups and manifests in `data/contour/`.

## Choose the right records

- **Push-T Pro.** Use [the main release](https://github.com/tomdif/FiberJepa/releases/tag/pusht-pro-v1) for test performance. The `pro-controls` archive contains development runs. See the [protocol and replay instructions](../../docs/push-t-pro.md).
- **Standard control.** The [standard guide](../../docs/standard.md) distinguishes the official draws, native resets and reserved episodes. The `standard-models` archive includes the training control and priors. Single Cube shares its main model with the longer tasks.
- **Long-horizon control.** The [H-JEPA guide](../hjepa/README.md) identifies each model and the observations it uses. Get both `standard-models` and `long-models` for all four tasks. The original FourRoom fit included overlapping training episodes. Its separately archived `superseded` files are excluded from every headline result.
- **Manipulation.** See [the task definitions](../multi/README.md) for the difference between native simultaneous success, the paired comparison and the precision fixture. Multiple fits on a reset are correlated. Some files are exploratory and do not enter a main table.
- **Reproducibility.** A matching digest establishes file identity. The [benchmark index](../README.md) links to the actual task definitions, result checkers and known limits. The archives exclude external checkpoints, source datasets and simulator installations. Follow [third-party setup and credit](../../THIRD_PARTY.md) for these dependencies.

The original code, model weights and fitted parameters are distributed under [MIT](../../LICENSE). Original experiment results use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [notice](../../NOTICE) for scope and attribution.
