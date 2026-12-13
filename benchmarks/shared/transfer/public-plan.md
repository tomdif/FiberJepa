# Public cross-checks of Unified

We already know these goals and the comparison results. Use the [registered weights and controller](lock.json) with all three fits. Run and physically replay every attempt, with the original ordered starts, stopping at first success. No controller selection uses these evaluations.

1. Repeat the [public short panels](../familiar.md) at the standard five-command cadence. Include the 100-draw protocol with recorded history and without it for each of three evaluation seeds per task. Include the smaller 50-draw cold panel too. Total 7,800 attempts.
2. Repeat [the longer public tasks](../horizon.md) at the same five-command cadence. Use the H-JEPA simulator fork, recorded endpoints, no recorded action history and corrected FourRoom resets. Retain 30 commands for Cube, 90 for PushT and 210 for FourRoom. Total 450 attempts.
3. The released H-JEPA and LeWM references in the earlier comparison were allowed an observation every ten commands. Test that limit explicitly. The [held-frame adapter](../../../experiments/shared/unified_public.py) first calls the same controller, then supplies its first five commands and **the same current frame** on the second call. Execute the resulting ten commands before allowing another image. No simulator call, prediction from the true next observation or oracle gets to intervene. Keep the same controller, weights, elapsed-command clock, original reset and deadline. Total 450 additional attempts.

The last check controls the frequency of new images. It retains two internal model calls, uses a stale frame on the second call and differs in compute, history and training from the released comparison systems. These descriptive tests are distinct from the [new transfers](protocol.md).
