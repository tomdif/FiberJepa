# Can the same arm controller rearrange a scene from pictures?

We first gave the [shared motor controller](kinetic.md) the numerical location and heading of every object. The harder test is to withhold those readings **and** the requested coordinates. We now provide photographs of the desired arrangement and let the controller look at the current arrangement through the same cameras. It still gets the 19 ordinary arm readings, including touch. This is a controlled simulation, with known cameras, block shapes and paints.

## What the system knows

The released 5,244,250-parameter model, seed 0, estimates local motion from the hand readings and previous commands. It received single-cube play during training. We keep the same [planner](../../experiments/packing/kinetic.py) and weights at all sizes. Object selection, pick and place, and visual geometry are hand-written. Color calibration used labeled simulated development images. The neural network has **no direct camera input in this study**. Perception changes the goal and object table used by the planner.

Each [camera](../../experiments/packing/cameras.py) sees a 448 × 448 RGB image from a fixed position. All have a 40° vertical field of view, 54° depression and 1.135 m viewing distance. Their azimuths are 146°, −146°, 56° and −56°. We remove diagnostic coloring and visible target markers, turn off shadows, reflections and antialiasing, and halve all light intensities at rendering to reduce clipping. We use the environment's goal rendering hook while it is in its desired state at reset. These are special observation conditions. We never request depth, masks, object IDs or projected labels from the renderer.

For a colored square on the table, the top is 40 mm high. On a support it would be 80 mm high. [Project each visible top back to each possible height](../../experiments/packing/sight.py) and check where the views agree on position, size and the angle of the edges. Keep the strongest matches. A high block needs supports. Match the remaining colors to the predicted support sites by comparing their darker side panels across views. Remember the last position of a missing object if available. A later scan can refine it after the upper block is removed. This assumes upright, rigid 40 mm cubes in stacks of up to three. It exploits the scene's geometry.

Arm readings arrive once per eight actions. The [visual interface](../../experiments/packing/visual.py) requests new photographs only on those boundaries at which another object may be selected. Once committed to a grasp, the planner follows its ordinary state machine. It receives no additional view inside a burst.

## Development exposure

Use group 42 of the development stream, tasks 1–5, indices 0–4, for visual diagnostics. Flat tasks 1–3 at eight and sixteen supply per-color medians, using the projected top centers of known development cubes. The twelve-cube palette is a prefix of sixteen. A first rendering at full brightness saturated several colors. After reducing exposure, the combined views localized 840 exposed blocks to within 0.4 mm on these same 75 scenes. The 60 hidden supports were within 20 mm. With two views (146° and 56°), three of the 900 locations were missed. Earlier work on these tasks and sensors informed all design choices.

Pilot control used index 2 on the five development tasks for each size, with pictures for both the goals and the current scene. It solved 15/15. Two detected misses occurred in the eight-cube stack on task 4. These are development results only. We use a neutral central location when a color has never been seen and no support assignment is available. Later missing measurements retain the prior observation.

## Plan before evaluation

Use the 400 previously defined [sparse-control starts](chunks.md) per size at eight, twelve and sixteen cubes. There are 80 per task. Use the official first simultaneous hit, even before release. The caps are 1,500, 2,500 and 3,000 commands. Include timeouts at the cap, without substitutions. No fitting or scene calibration from the evaluation episodes. Compare against the existing Joint trajectories with direct positions and goals. Check initial state and goal identity for every comparison.

| Condition | Current objects | Requested arrangement |
| --- | --- | --- |
| Pictures | Four RGB cameras | Four RGB cameras |
| Coordinates | Four RGB cameras | XYZ |
| Two views | RGB from 146° and 56° | RGB from 146° and 56° |
| State, previous study | Positions and angles | XYZ |

The **primary result** is Pictures success on the 320 full sixteen-cube scrambles, tasks 2–5, with a Wilson 95% interval and paired change against State. Use 20,000 paired bootstrap draws stratified by task for command and success differences. Report companion counts at each size, half budgets, comparison with Coordinates and Two views, and the actual pose errors at object choices. Interpret the interval for these layouts with the trained model fixed. The same reset stream has been evaluated with numerical inputs.

Store all proposed and executed commands, pose estimates, arm samples, chosen objects, target images' hashes and all scan hashes. Include sample RGB images and provide a script to regenerate every view. Independently replay all actions through the simulator with the policy absent. Recheck images on the original hardware and reconstruct the proposals from the logged observations for the first group. Numeric state and errors are logged outside the planner for scoring only. The [W0 technical note](https://w0-world-model.pages.dev/technical-note.html) describes state-input scores and a separate exploratory point-cloud setup. Neither is a matched comparator for this visual protocol.

## Eight cubes

**Pictures solved 397/400** (99.25%, Wilson 95% interval 97.82% to 99.74%). It used 2,992 current-scene scans across 26,858 arm observations. The four-camera result was 4.25 percentage points above Two views [2.50, 6.25] on the same resets. Its change relative to State and Coordinates was −0.75 points [−1.75, 0] each.

| Method | Solved | By command 750 | Commands | Scans after goal | Grasp misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pictures | 397 | 397 | 213,487 | 2,992 | 59 |
| Coordinates | 400 | 399 | 210,594 | 2,942 | 59 |
| Two views | 380 | 374 | 232,222 | 3,382 | 442 |
| State | 400 | 394 | 211,308 | — | 65 |

For the chosen cube the median position error in Pictures was 0.084 mm and the 95th percentile was 0.245 mm. Five individual choices exceeded 10 mm. The two-view median was 0.109 mm but the 95th percentile reached **104.75 mm**. The two-camera observer sometimes lost a cube and then repeatedly tried to grasp its last remembered location.

All three Pictures timeouts occurred on task 2. All three were the cases with a goal error above 10 mm. The observer placed the gray goal at the center of the table, 100 mm away. Its maximum error for a selected live object in those three runs was under 0.25 mm. With two views, 17 of the 20 failures involved large errors on a chosen live object and three involved large goal errors. The [image diagnosis and fresh test](seams.md) measure what happens when the gray cube is separated from thin markings.

All 656,303 executed commands in the three new conditions were independently replayed, with each view checked by hash. All proposed commands on the first 150 episodes across modes and tasks were reconstructed from the stored optical estimates, arm readings and inferred goals. The released examples include **41 lossless strips** of four RGB views. The report checks that the images reproduce their logged estimates.

[Trial records](cameras8.csv) · [Detailed results](cameras8.json) · [Inputs, views and replay data](../artifacts/packing-cameras-8.json) · [Reproduction](../../docs/packing.md#camera-inputs)

## Checking the target

The goal image and numerical goal come from a short settled simulation. The official hit test uses fixed scoring sites. A fresh extraction of the physical sites at all 1,200 resets found a maximum difference of 0.0961 mm. This small difference matters when a cube is just at the boundary. We keep the simulator's first-hit labels. The report independently recomputes terminal success using the scoring sites, never passing them to the planner. Position error for the goal estimator is measured against the settled goal.

[Calibration](calibration.json) · [Scoring sites for eight](targets8.json) · [Twelve](targets12.json) · [Sixteen](targets16.json) · [Code and weights lock](cameras.json)

## Sixteen cubes

**Pictures solved 320/320 full scrambles**, the registered primary outcome (95% Wilson interval 98.81% to 100%). Its paired success change against direct state was zero on every start. Resampling those outcomes gives [0, 0] percentage points. That cannot exclude a real difference on other starts. Pictures saved 1.41 commands per full scramble [−2.01, 4.87] relative to State.

| Input | All 400 | Full 320 | Full by 1,500 | Commands, all | Grasp misses | Arm observations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pictures | 400 | 320 | 120 | 567,055 | 7 | 71,060 |
| Coordinates | 400 | 320 | 118 | 566,989 | 8 | 71,051 |
| Two views | 399 | 319 | 115 | 571,283 | 71 | 71,580 |
| State | 400 | 320 | 120 | 567,510 | 7 | 71,117 |

The largest position error for any selected cube in all 7,245 four-view Pictures scans was under 0.547 mm. All 5,120 goal estimates on the 320 full scrambles were within 0.31 mm of the settled target. **Two large goal errors were hidden by a success score** on the easier first task. Those cubes already occupied their targets and the controller never selected them. The largest discrepancy was 105 mm. This explains why first-hit success alone cannot certify that a controller understood the whole picture.

The two-view miss was task 2, group 42, index 4. Its worst goal error was under 0.392 mm. One live cube estimate was off by 138.24 mm. The policy chose the same cube 40 times. In a [diagnostic rerun](../../experiments/packing/seam_transfer.py) the eight-cube filter solved this case in 1,378 commands with no detected grasp misses. The score remains 399/400. Pictures saved 13.24 commands [4.17, 26.21] on average versus Two views on full scrambles.

[W0's technical note](https://w0-world-model.pages.dev/technical-note.html) reports 35/320 full scrambles for its frozen eight-cube model using state. The [environment files](https://github.com/Skalvv12/w0/tree/bc42ea1298456a30eeb7e9664aea786e4ac87869/envs), command cap and first-hit test are common. W0's internal controller and reset stream were unavailable. We used several cameras, labeled development colors, a geometric detector and an explicit grasp routine. The learned module handles short-range motion. The results compare whole systems under different assumptions.

We replayed 1,705,327 commands and checked the RGB hashes. The group-42 proposals also matched on 150 trials. The downloadable archive includes 94 sample RGB strips. With the packing dependencies run `python tools/artifacts.py fetch packing-cameras-16` and `python -m experiments.packing.visual_report 16`.

[All trials](cameras16.csv) · [Paired comparisons](cameras16.json) · [Traces and pictures](../artifacts/packing-cameras-16.json) · [Reproduction](../../docs/packing.md#camera-inputs)
## Twelve cubes

All methods used the same 400 starts as the [motor study](kinetic.md). We replayed 1,110,210 camera-controlled commands, verified the goal and input image hashes and reproduced the first group's 150 sets of proposed actions.

| Input | Solved | Solved by 1,250 | Commands | Grasp misses | Arm observations |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pictures | 397 | 394 | 366,646 | 44 | 46,049 |
| Coordinates | 397 | 393 | 367,024 | 86 | 46,097 |
| Two views | 393 | 385 | 376,540 | 318 | 47,287 |
| State | 400 | 397 | 363,263 | 8 | 45,623 |

The Pictures score changed by −0.75 percentage points [−1.75, 0.00] versus State and by +1.00 [−0.25, 2.50] versus Two views. Pictures saved 24.74 [4.31, 46.80] commands on average against Two views. All three Pictures failures were on task 4. In two trials the controller selected a cube more than 220 mm from its true location. In the other the goal estimate for one cube was off by 80 mm. The median selected-position error across 4,697 scans was only 0.073 mm. A few extreme mistakes dominated the timeouts.

[All trials](cameras12.csv) · [Paired comparisons](cameras12.json) · [Action logs and 63 sample camera strips](../artifacts/packing-cameras-12.json) · [The next test](seam_counts.md)
### Revisit the timeouts

Applying the eight-cube filter to all ten twelve-cube image-goal failures solved two of the three four-view timeouts and six of the seven two-view timeouts. The remaining estimates of a selected cube were wrong by as much as 226 and 329 mm. There was no success-based selection within this diagnostic, but **only missed episodes** entered it. Results above are unchanged. Compare all incoming cases in the [fresh experiment](seam_counts.md). Run `python -m experiments.packing.seam_twelve --workers 4` in the rendering environment with `multimodal-motor` and the upstream simulator sources.

[Before and after](seam_twelve.csv) · [Regenerate and replay](../../experiments/packing/seam_twelve.py)
