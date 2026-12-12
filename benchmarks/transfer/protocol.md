# Shape and camera transfer protocol

**Status at registration** · Prospective local experiment. We specified the comparison before running the held-out tasks. The source, case manifest, fitted weights and evaluator will be hashed before scoring. This is a custom simulation based on [JEPA Dojo](https://github.com/halcdev/jepa-dojo/tree/24f06e93ef572a6c72ff5e7ee66b9609aec57e1b/jepa_dojo/pusht_pro) at revision `24f06e93`. Its results are separate from the original Push-T Pro grader.

## Question

Do contact-oriented proposals help a frozen visual controller when both the object and the camera change? Can a simpler command sequence reach the same predicted free-motion destination and succeed just as often?

The main outcome is the fraction of episodes solved within **25 commands** at 10 Hz. The actual center of mass must stay within 20 simulation pixels of the goal and its orientation within 20 degrees for **10 consecutive commands**. The final pusher position is free. First contact, a single frame inside tolerance and eventual success under a longer budget do not count. A system has at most 16 commands to enter tolerance and still complete the hold.

## Four planners, one scoring model

Use the three original [Push-T Pro models](../pusht-pro/lock.json), with training seeds 0, 42 and 3072. They were trained on the same 380,000 play transitions of the original T. Reuse the original RGB moment detector with a 42-pixel trimming radius, the learned representation, motion predictor, command response, training trajectories and [candidate scorer](../../fiber/pro/search.py) without updating any parameters or geometry. Every planner still predicts contacts with a T. No new training, calibration, shape labels or earlier demonstration actions are available.

| Arm | First 144 candidates |
| --- | --- |
| `fiber` | Draw contact approaches and strokes. Invert the three-tap response over each path. |
| `chord` | Take the same proposals **after clipping**, replace their first 12 command vectors by their mean and leave the last two commands untouched. |
| `smooth` | Draw the existing [smooth control](../../experiments/pro_policy.py) with six low-frequency cosine components and a constant translation. |
| `static` | Draw the same approach geometry as Fiber. Convert each segment using the steady response with no command history. |

**Why the chord comparison is informative.** In a 14-step rollout with a three-tap linear response, commands 1 through 12 each contribute through the sum of all three taps. Replacing these vectors by their mean preserves their sum and keeps every component within bounds. Commands 13 and 14 experience fewer taps, so both remain unchanged. The first-stage endpoint is therefore the same in the learned free-motion approximation, up to numerical precision, on a shared input. The true pusher can move differently after contact. The initial velocity and final two commands also mean the comparator need not trace a perfectly straight line.

All four arms use 48 additional candidates from the previous winners, 192 first-round and 192 second-round scores, 8 retained plans, a 14-command prediction horizon, the same refinement noise and the same target, stopping and escape rules. Replan after each command. Evaluate all 384 candidates even when the shared braking rule overrides the recommendation. Continue recording for 25 commands in every episode. Count the first completed hold only. Match random-number consumption for proposals and refinement, reset the random stream for each cell and keep the task order fixed. Matching the initial proposal noise does not force observations, later proposals or winners to match once the systems take different actions.

## Objects and cameras

Use four rigid outlines built from touching rectangles of area 6,300 square pixels in total and unit mass. Their centers of mass and inertia follow the dimensions below. Use the same rectangles for rendering and collision. The second rectangle begins immediately below the first. Positive offsets go to the right.

| Outline | Upper width × height | Lower width × height | Lower center offset in x |
| --- | ---: | ---: | ---: |
| Original T | 120 × 30 | 30 × 90 | 0 |
| Mallet | 88 × 45 | 26 × 90 | 0 |
| Elbow | 120 × 30 | 30 × 90 | −45 |
| Step | 100 × 36 | 60 × 45 | +50 |

Cross all four outlines with three views. Render a 512-pixel planar tabletop into 224 × 224 RGB images. Both endpoints and every current observation use the same camera within an episode. The original camera is an identity projection. The two held-out views use perspective on the table plane. All table corners must remain visible. The policy receives no camera metadata, rectification or simulator state. Commands stay in the original table axes.

| View | Roll | Tilt axis | Tilt | View distance | Center scale | Principal point shift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0° | 0° | 0° | Orthographic | 1.00 | (0, 0) |
| A | +10° | 0° | +12° | 1,800 | 0.81 | (−7, +8) |
| B | −21° | 90° | −25° | 1,400 | 0.71 | (+5, −6) |

The projections model a flat board. They do not model object height, shadows, lens distortion or sensor noise. View A and B intentionally change several camera properties at once. The comparison identifies the influence of these particular views as a group.

## Matched tasks and analysis

Generate **240 new base tasks** with NumPy PCG64 seed 162783041. Use random positions, angles and pusher locations, rejecting any scene that is invalid for any outline. Require one pixel of wall clearance, two pixels of pusher clearance and a starting discrepancy of at least 40 pixels or 40 degrees. Match center-of-mass positions, orientation, initial and goal pusher locations across shapes, cameras, fits and planners. No original Pro tasks enter the analysis. Use a disjoint seed for development checks of the simulator and bookkeeping. Never use transfer scores for model or hyperparameter selection.

- **Primary panel.** Average equally across the six combinations of three new outlines with two new cameras, and over the three fits. Each arm has 4,320 measurements on this panel. The full factorial experiment has 34,560 measurements on 240 base tasks. The repetitions do not create additional independent starts.
- **Primary contrasts.** Measure Fiber minus smooth, and Fiber minus chord, in percentage points. For each base task, average its paired binary differences across the three fits and six joint changes. Resample the 240 base tasks with replacement 20,000 times with PCG64 seed 906324. Report paired percentile intervals with 97.5% coverage per contrast, using Bonferroni for these two comparisons. Treat a positive lower bound as evidence for the corresponding advantage on this panel. Publish losses, ties and uncertain outcomes.
- **Diagnostics.** Also show the original T with original camera, new outlines with original camera, original T with new cameras, all twelve individual cells, every fit and the same-path static alternative. Report first entry and final hold, the change in advantage relative to the original setting and visual estimates against the known start and goal. These are descriptive. A shared visual error can hurt all planners. Associations with error do not establish a unique cause.
- **Evidence.** Keep every action stream, initial and goal state, per-step pose and visual estimate, first-hold time and the record of the fixed inputs. Check each stored outcome against a replay of its commands in the same simulator. Describe any technical failures and preserve the original registration. Exclude no valid episode based on its score.

A positive outcome would support a proposal method under specific changes in simulation. It would not establish transfer to arbitrary objects, an advantage for the embedding loss, autonomous operation on hardware or a ranking against systems trained under different conditions.
