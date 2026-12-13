# Checking the Direct camera schedule

The [original E5 result](results.md) uses the five-command camera schedule requested for every policy. Direct typically executes its full 25-command proposal before requesting another image. Could the shorter interval account for its low score?

This is a post hoc check. Preserve the original results. Repeat all 1,024 generated image pairs with all three [Direct fits and the published runtime](../peer.md). Use the normal 25-command call to the actor. Replan once if necessary. Keep the same 50-command limit, empty action history at the beginning, batch size of 16, start and goal RGB checks, reset seeds, action convention and success criterion as in the [registered comparison](protocol.md). Apply no extra clipping.

Check the first five issued commands against the original study, which starts with the same actor horizon. Include only commands that were necessary before termination. Compare all first hits and give counts by group at 25 and 50. Report the largest absolute request and any trial in which a coordinate exceeded 1 by more than 0.000001. Save the entire new action record and repeat it in fresh simulators.

The additional 3,072 attempts isolate the camera and execution schedule of Direct here. Both runs use generated stationary starts and may be far outside the actor's training distribution. Fiber uses a different input cadence in the main study, a different training set and more candidate search. A separate [public evaluation](../peer.md) covers the reference model on familiar data.
