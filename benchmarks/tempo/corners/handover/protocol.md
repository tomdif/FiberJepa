# Should a corner maneuver get a second attempt?

After an L-shaped object wedges against two walls, opening one end can make room for a fingertip. Repeating that maneuver can also leave too little time for planning. We compare two otherwise identical rules. One can try again and the other returns control to the image planner after the first attempt.

## What informed the test

The [earlier experiment](../README.md) favored immediate Sweep over Ratchet at move 80. We then used all 64 original test pairs for diagnosis, including physics branches and isolated visual feedback. The [pressure and slide pilots](../rescue/README.md) selected the eight harder pairs and eight other pairs from that study. On those 640 familiar starts, the combined change (`mix`) solved 598 with fit 0. Forty-three invoked more than one maneuver. Only one of those 43 succeeded. The single-attempt pilot (`once`) solved 617, gaining 20 and losing one against `mix`. We also saw gains limiting the original Sweep to one intervention. The development extension is still running at design time. No new case below has been scored.

## Design

Reserve 128 new outline and camera pairs with 40 starts each using the same [corner distribution](../protocol.md#sampling). The [selector](../../../../experiments/tempo/handover.py) starts with seed 310987784 and rejects overlaps in outlines, cameras, search seeds or start and goal records with the earlier comparison sets indexed in the selector. This includes the registered Tempo and extension draws, the development cases, and both previous corner schedules. The start and goal records of earlier fixed-shape transfer cases also remain excluded. Training examples are drawn separately. We do not claim unfamiliarity with L shapes.

Use each [puzzle](cases.csv) with all eight controllers and fits 0, 42 and 3072. This yields 5,120 distinct starts and 122,880 trials. Use all outcomes. Every controller observes only the warped RGB goal and current image, fits the outline from pixels, and scores 384 fourteen-move paths every command. A deterministic routine may override the resulting command. Use the same observation, scoring, stopping and extended planning horizon settings as in the earlier corner panel. The parameters and intervention clocks are fixed by the [registration](lock.json). No simulator flags or geometry enter the policy.

| Repeated attempts | One attempt | First eligible move | Contact rule |
| --- | --- | ---: | --- |
| `clear` | `origin` | 1 | Original Sweep with speed 0.125 |
| `lever` | `fast` | 1 | Reverse the lateral component after two pry commands and allow up to eight |
| `mix` | `once` | 1 | As above, with slide speed 0.085 |
| `sixteen` | `strict` | 17 | Original Sweep on the left and the slower, reversing rule on the right |

Repeated policies may start up to four maneuvers. Single-attempt policies extend the cooldown through the end of the trial when the first maneuver finishes. They never impose a fixed cutoff on that maneuver. The two delayed policies also differ in pressure and speed. Use that comparison only for the combined change.

## Measurements

The **primary endpoint** is the percentage-point change in completed holds by move 80 for `once` minus `mix`. A hold requires ten consecutive post-command poses with center distance at most 20 and wrapped orientation error at most 20 degrees. Average matched differences across forty starts and three fits per pair. Resample all 128 pairs with replacement 100,000 times using PCG64 seed 693871475. Use the 2.5th and 97.5th percentiles for the paired 95% interval. Scores are conditional on the chosen training fits.

Report the same measurements at moves 25, 30, 35, 40, 50, 60, 70 and 80 for the ten contrasts listed in the registration. Only the named primary comparison at 80 is confirmatory. All other intervals are descriptive and unadjusted. Report clearance separately as the first time that one axis has at least 30 units of wall clearance. No change to the standard short test follows from extending this conditional stress test.

Verify every command sequence by physical replay from reset. Require exact agreement of the saved pose, fingertip position, velocity and hold. Check input equality, action bounds, and identical commands through the move before a repeated attempt for each matched single-attempt pair. The delayed pair must have an identical first 16 commands. Resume interrupted batches from preserved results and report any inconsistency. Freeze controller and analysis code before evaluation. Read progress counts only until the complete panel finishes.
