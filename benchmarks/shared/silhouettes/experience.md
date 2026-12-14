# Learning what a push does to unfamiliar outlines

The [96 development examples](README.md) separate an error in reading the rotation from an error in predicting a contact. Even with a corrected rotation, much of the second problem remains. In the first experiment we will vary contact experience while keeping the planner, visual roles and parameter count fixed. The aim is a single fit for all five tasks. The model sees the outline in the image. It receives no dimensions, mass, shape label or evaluation score.

## Training distribution

Use the pinned [evaluation environment](../../../requirements/evaluation.txt) in a private simulation pool. [Replace only the training body](../../../experiments/shared/silhouette_data.py) with two rectangular pieces. Sample their dimensions continuously. They share a boundary. A stem can join the middle of the other piece, either end or any intervening position. The two pieces have equal masses and the inertia of the composite body varies independently within a range. This construction favors objects with two connected bars and a visible push point. It does not represent all rigid objects.

Choose a scale in [18, 34] table units, transverse length in [1.7, 4.2] scales, stem length in [0.7, 3.4] scales, and thickness of each part independently in [0.8, 1.2] scales. Choose the attachment at the center one quarter of the time, at a random end one quarter of the time, and uniformly between feasible extremes half the time. Use mass one, inertia in [2.85, 4.05] times scale squared, and retain circumradii between 30 and 94 units. The generator exposes shape statistics in the audit files only.

Use PCG64 on [713655498, batch number]. Generate 128 batches of 512 trajectories, each with 25 bounded two-axis requests. Sample the body location, starting rotation, initial pusher location and a sweep through a sequence of waypoints. Add a smooth displacement and motor noise. All requests are fixed before simulation begins. Keep every valid draw, including weak motion and missed contacts. Do not grade outcomes. This creates 65,536 training trajectories, 1,638,400 command transitions and 1,703,936 camera frames counting the resets.

Each batch retains the parameters for reconstruction, initial states, random seeds, requested actions, number of steps with a reported contact, and a SHA-256 digest over the 26 downsampled RGB images of each trajectory. The image encoder measures all 24 color regions in the same coordinates as Unified. Only these measurements and the requests can enter the contact objective. No score, contact count, dimensions, variation label, pose annotation, body identity or simulator state can enter fitting or deployment. Verify the image hashes before taking the measurements.

## Boundaries

This additional training is motivated by the practice images and known types of physical variation. It is not a claim that the entire class of objects is unseen. The extra simulation has a cost. Exact matches of the fixed evaluation geometries must be excluded and checked. No evaluation trajectories, successful commands or prior misses from a held-out study may be sampled. Any later transfer claim requires a new draw and a fixed comparison. Keep the [earlier registered study](../outlines/protocol.md) and all original policies unchanged. Report improvements and losses separately for each command budget.
