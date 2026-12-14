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
