# Does a contact model transfer to an unfamiliar outline?

This is a prospective comparison on the project's own [shape and view test](../replication/protocol.md). The earlier aligned score was 1,454 holds in 7,200 attempts. Our primary question is whether the complete new controller, **Contour**, improves on that exact aligned controller on a fresh sample. A second comparison asks how much improvement is possible using only the **same T training trajectories**. All runs use simulated mechanics.

## Why change the predictor and the search?

The [earlier study](../replication/summary.json) recorded just 38 aligned Fiber trials that entered in time and then failed to hold. A controller has to reach the goal by command 16 to earn ten consecutive observations by command 25. The original predictor assumed a specific T even when given a different outline. We will test three changes.

1. Measure two joined rectangles in the aligned goal image and use the goal's orientation as a reference for tracking rotation. The controller knows the family of silhouettes and the nominal workspace. It never receives the dimensions, camera, initial state, mass, inertia, task id or simulator readings.
2. Express the contact prediction in a moving frame pointing from the pusher to the object. Evaluate the gaps, contact normals and lever arms at four locations along the predicted free motion. Learn the movement and a 32-dimensional future representation together. Include a control with the representation-matching weight set to zero.
3. Move the requested contacts earlier, pass clipped command residuals to later commands, widen the search perturbations and score predicted progress against the last possible entry time. The controller replans at every observation. These search changes form one intervention.

## Which data are available?

**Evaluation.** Draw 60 new pairs with PCG64 seed 135019684 and the [unchanged sampler](../../experiments/replication/design.py). Each pair has one new outline, one new camera and 40 independent start and goal tasks. Exclude original shapes and views. Check for overlap with the 60 previous pairs and the engineering draws in [design.py](../../experiments/contour/design.py). Keep all sampled tasks, including distant goals near the limit of reachability. Each fit sees all 2,400 tasks. The new settings, full task table, software and every checkpoint hash must be public before scoring.

**Descriptive rerun.** On the 60 previously published pairs run Legacy, Contour, Frame and Static. Keep this table separate. Previous outcomes were known during development. Report the rerun of Legacy on this hardware alongside the historical 20.19%. Make no inferential claims from this panel.

**Development.** The engineering samples are PCG64 45038793 (16 pairs), 572923 (up to 28 pairs) and 33460029 (24 pairs). Exploratory variants used different scoring functions, motion proposals, training sets, calibration data and search schedules. Some runs used just one fit or 16 of the 28 pairs. The swept pilot borrowed the old T calibration. Its best observed fraction is subject to selection bias. Contour uses the progress cost called `pace` in the pilots and its own calibration.

**Learning.** Fit each predictor at seeds 0, 42 and 3072. Keep the final exponentially averaged checkpoint after 20,000 updates with batch size 1,536. Each run uses 380,000 training transitions. The available six-step windows, action distribution and validation sets differ between collections. The original trajectories contain 1,900 training and 100 validation episodes at 200 steps each. Both new collections contain 19,000 training and 1,000 validation episodes at 20 steps each. Only training episodes contribute to gradient updates and the fitted command response. The validation errors in the logs do not select the checkpoint.

- **Original** uses the published [Pro data and response](../pusht-pro/README.md).
- **Pursuit T** uses the nominal T, a pusher initialized near the object, and randomized pursuit commands.
- **Varied pursuit** uses the same collection procedure with continuously sampled rectangle sizes and offsets. It shares the evaluation shape family and dynamics. The image measurements and the command response are derived from this collection. There are 190 training shapes and ten validation shapes. The camera stays overhead during collection.

All training inputs come from RGB observations and commands. The simulator needs the true shape to produce those observations. The learned predictor only sees visual estimates. Each evaluation observation consists of two 224 × 224 RGB images, with the fixed goal supplied once at reset. All eleven arms use the [same visible-edge alignment](../../experiments/replication/rectify.py). The board, object color, pusher color and pair of joined rectangles are strong task-specific priors.

## Registered controllers

| Arm | Contact predictor | Play collection | Outline and rotation | Search | Initial proposal |
|---|---|---|---|---|---|
| Legacy | Pro | Original | Original | Original | Fiber |
| Geometry | Pro | Original | New | Original | Fiber |
| Pace | Pro | Original | New | Deadline | Fiber |
| Frame | Contact frame | Original | New | Deadline | Fiber |
| Fixed | Contact frame | Pursuit T | New | Deadline | Fiber |
| Contour | Contact frame | Varied pursuit | New | Deadline | Fiber |
| Slow | Contact frame | Varied pursuit | New | Original | Fiber |
| Unmatched | Contact frame without matching loss | Varied pursuit | New | Deadline | Fiber |
| Static | Contact frame | Varied pursuit | New | Deadline | Static |
| Chord | Contact frame | Varied pursuit | New | Deadline | Chord |
| Smooth | Contact frame | Varied pursuit | New | Deadline | Smooth |

Contour, Static, Chord and Smooth use exactly the same predictor checkpoint, image processing, data, scoring, refinement, budget and stopping rules. Static takes the differences between consecutive waypoints and applies the inverse steady response. Fiber uses the fitted temporal response including recent action history and redistributes clipped residuals. Chord straightens the prefix of Fiber's commands while preserving their sum and the last two commands. Smooth proposes low-frequency actions directly. Both command conversion methods use a fitted response. Unmatched retains motion supervision, the encoder, its variance penalty and the same size network. It tests the contribution of the explicit future representation loss.

## Rollout and checks

Keep the original physics, renderer, 10 Hz command rate, 14-step prediction horizon, 192 candidates in each of two rounds, eight retained paths and the braking rule. The initial 192 candidates comprise 144 fresh proposals and 48 warm starts. All systems score 384 trajectories per command for all 25 commands, including while braking. This fixes the candidate count. Arithmetic cost per candidate can differ.

Use the same search RNG stream for every controller and fit within a pair. Verify hashes of initial and goal RGB, before and after alignment, and of the random state before and after planning. Check that the first measurements and estimated shapes agree across runs of each sensor. Replay each recorded command stream in the simulator, require bit-identical states and retain every trajectory. Report interruptions, exclusions and missing cells. Resume only from verified cells. No retuning, changes to the hold rule or outcome-based exclusions are allowed.

The fresh panel has 79,200 trials and the prior panel has 28,800. Report the first entry and the end of the first full hold for every trial. A hold requires **ten consecutive post-command poses** with center-of-mass error at most 20 table units and wrapped angle error at most 20 degrees. Neither the pusher's final location nor visible overlap substitutes for these two conditions.

## Paired inference

Estimate the mean held success across the 60 sampled pairs, averaging the 40 tasks and three specified fits within each pair. Use 50,000 paired percentile bootstrap resamples of whole shape and camera pairs, PCG64 seed 81423706. Use identical draws for these twelve two-sided contrasts, ordered as in [the registry code](../../experiments/contour/design.py).

| Left minus right | Interpretation |
|---|---|
| Contour − Legacy | Primary complete system comparison |
| Frame − Legacy | New system, original play data |
| Geometry − Legacy | Outline estimation and tracking |
| Pace − Geometry | Search changes using the original predictor |
| Frame − Pace | Contact predictor design and fit on original play |
| Contour − Frame | Entire change in play collection and calibration |
| Contour − Fixed | Varying shapes during pursuit, with independent trajectories and calibration |
| Contour − Slow | Search changes with the new predictor |
| Contour − Unmatched | Future embedding matching term |
| Contour − Static | Temporal versus steady command conversion |
| Contour − Chord | Removing curvature from the proposed prefix |
| Contour − Smooth | Contact proposals versus smooth action proposals |

Report percentage-point differences, matched wins, ties and losses, and intervals with nominal coverage 1 − 0.05 / 12 each. Count a positive lower bound as evidence of an advantage in that contrast. An interval containing zero leaves the direction unresolved. A system gain alone cannot establish a benefit from the temporal inverse or the latent loss. The bootstrap describes variation across pairs for these three fitted models. It cannot quantify uncertainty across all possible training runs or new types of dynamics.

Report the success of each seed, per-pair totals, failure to enter, late arrival, early arrival without a hold and time to success capped at 25 as descriptive measures. Treat any other analyses as exploratory.
