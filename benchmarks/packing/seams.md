# When a block becomes part of the table

The three four-camera [timeouts with eight cubes](cameras.md#eight-cubes) had a common failure. The gray top and a thin gray line on the table touched in the color mask. In one example that turned a cube top about 25 pixels across into components 76, 74 and 95 pixels wide. The last camera could not see its center behind the arm. The estimator rejected all the candidates and used its default goal, the center of the table. In each failure that was **100 mm** from the intended location. Even an accurate arm would place the block in the wrong spot.

## Intervention

Before processing the photographs, find connected foreground regions wider or taller than 48 pixels. For those regions only, use a five-pixel elliptical opening to break thin connections. Leave all smaller components untouched. It is a [short RGB filter](../../experiments/packing/seams.py). It never sees object identities, goal coordinates, task number or robot state. The optics, learned motor model and high-level planner are as in the [original experiment](cameras.md).

We inspected all failures, regenerated the three four-camera goal images, examined two-view examples and tried image processing on the development photographs. [Rerunning all 23 original timeouts](seam_pilot.csv) on another machine reproduced all 23 original image and action digests. Filtering then led to success on **3/3** with four views and **20/20** with two. These are diagnostic reruns selected by outcome, with some resets common to both sets. They do not measure generalization. Both versions were replayed and their actions reconstructed.

## Protocol before the fresh comparison

Use 400 new reset seeds, disjoint from all three prior eight-cube streams. Retain the five familiar tasks, 80 starts each. Reuse each reset for all four conditions. Keep the same first-hit score, 1,500-command cap, model file, every-eight-command feedback and camera angles.

| Arm | Number of RGB views at each scan and goal | Filter |
| --- | ---: | --- |
| Raw two | 2 | Off |
| Clean two | 2 | On |
| Raw four | 4 | Off |
| Clean four | 4 | On |

The **primary** comparison is the change in success percentage points between Clean two and Raw two. We will use 20,000 paired bootstrap resamples within task and a two-sided 95% percentile interval. Include each absolute rate, paired gains and losses, commands with timeouts charged at the cap and the corresponding four-camera test. Report changes in optical errors for chosen objects and target images. All comparisons beyond the primary one are descriptive.

Replay every action stream without using the policy. Recompute each visual estimate from the freshly rendered RGB frames during replay and match it to the stored observation. Reconstruct every planned burst, including any unused suffix on group 42. Match initial state and goal, physical sites and visible image identities between arms. The counts refer to masked policy inputs. The renderer produces all four views even in the two-view control.

[Lock](seams.json) · [Runner](../../experiments/packing/seam_study.py) · [Pilot](../../experiments/packing/seam_pilot.py)

## Fresh results

**The filter raised two-camera success from 379/400 to 399/400.** On the same 400 starts it recovered 20 failures and lost no successes. The paired change was **+5.00 percentage points** [3.00, 7.25]. It saved 49.74 commands [30.05, 72.04] per attempt. Filtering with four views recovered three starts. Its +0.75-point interval [0.00, 1.75] includes zero.

| Views | Filter | First hit, 95% Wilson interval | By 750 | Grasp misses | Commands | Chosen locations off by >10 mm |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Two | Off | 379/400 [92.11%, 96.54%] | 377 | 447 | 231,160 | 409/3,369 |
| Two | On | 399/400 [98.60%, 99.96%] | 396 | 82 | 211,263 | 35/2,965 |
| Four | Off | 396/400 [97.46%, 99.61%] | 396 | 67 | 213,106 | 25/2,997 |
| Four | On | 399/400 [98.60%, 99.96%] | 398 | 74 | 210,833 | 26/2,957 |

Both filtered observers solved the same 399 starts. All six goal estimates with errors above 10 mm across the two original conditions disappeared with the filter. On four views, live large errors and detected grasp misses increased slightly. This is narrow evidence for separating thin markings from colored surfaces under known lighting and calibration.

We checked the actual starts against the earlier 400, replayed all **866,362 commands**, re-rendered every scan and goal, and reproduced every optical estimate. All 200 first-group episodes also reproduced the proposals from arm measurements and optical estimates. The [report](../../experiments/packing/seam_report.py) regenerated these statistics from the public download.

## The shared failure

All four arms timed out on task 2, group 6174731, index 2. On substep 22 of command 28, MuJoCo 3.3.7 reported a contact distance of −74.489 mm between cubes 2 and 7. Each cube is 40 mm wide. We examined the recorded box poses on the three face axes of each box and the nine edge cross products. The smallest overlap was about **0.0000005 mm**. The contact record lists a normal force of 324.87 N. The translational velocity vector of cube 2 changed by 6.30 m/s in one 2 ms physics step. Its center went from x = 441 mm to x = 1,025 mm by the next camera scan.

The gripper was moving toward another object. No finger made contact with cube 2 at that step. Holding a vertical arm command from the same reset also reproduced the displacement, while a zero command for 96 steps left the pair in place. The [substep check](../../experiments/packing/seam_contact.py) verifies the command-level positions against ordinary replay and stores the poses, extents, forces and contact pairs. This is a reproducible inconsistency on this setup. We have not located its cause inside the physics engine. **The miss still counts.** Once the block left the camera region, the controller repeatedly tried to grasp its stale location.

[1,600 trials](seams_results.csv) · [Paired intervals](seams_results.json) · [Substep data](seam_contact.json) · [Action archive](../artifacts/packing-seams.json) · [Reproduction](../../docs/packing.md#filtering-thin-markings)
