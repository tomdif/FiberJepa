# From an unsuccessful reach to pressing the radio switch

The robot has to see the radio, work out which side carries the switch, stop at a point its arm can reach, and press it. In the first four development runs it never turned the radio on. By the last run it solved all five training instances we tried. We had already practiced on four of those five instances. We changed the program and the test conditions as we went.

[All 70 attempts](training.csv) · [Group settings and original score fields](training.json) · [Audit](../../experiments/behavior/records.py) · [Separate public study plan](public-protocol.md)

## Development history

These are training indices in the [compatibility simulation](README.md#live-simulation). The table lists changes that motivated each attempt. The order, group size, training indices, action limit and code all varied. Treat it as a development log. It cannot isolate the effect of a particular change.

| Run | Training indices, in order | Requested steps | Successes | Group timeouts | What we tried |
| --- | --- | ---: | ---: | ---: | --- |
| A | 0, 2, 9, 21 | 460 | 0 / 4 | 0 | Initial visual approach and arm motion |
| B | Same four twice | 660 | 0 / 8 | 0 | Object size filter, hand offset, feasible joint limits |
| C | 0, 2, 9, 21 | 790 | 0 / 4 | 0 | Detect stalls and couple the torso joints during the reach |
| D | 0, 2, 9, 21 | 740 | 0 / 4 | 4 | Check tool offset and elbow clearance |
| E | 0, 2, 9, 21 | 798 | 3 / 4 | 0 | Change the path through the button and timing of the approach |
| F | 0, 2, 9, 21, 3, 4, 5, 6 | 995 | 5 / 8 | 3 | Move around the radio when the switch is on the far side |
| G | 2, 5, 6, 7 | 1,240 | 3 / 4 | 1 | Adjust how far back to stop when facing the switch |
| H | 1, 2, 6, 8, 10, 11 | 1,640 | 3 / 6 | 0 | Estimate the table edge from depth and allow a retry |
| I | 1, 6, 11, 8, 12 | 1,750 | 3 / 5 | 0 | Remember the approach and smooth the estimated heading |
| J | 11, 12, 13, 14, 15 | 2,200 | 4 / 5 | 0 | Change how close is close enough to start a reach |
| K | 12, 11, 16, 17, 18 | 2,200 | 2 / 5 | 0 | Alternate the direction of repeated detours |
| L | 12, 16, 17, 6 | 2,300 | 1 / 4 | 0 | Tighten the reach criterion |
| M | 12, 16, 17, 6 | 2,300 | 2 / 4 | 0 | Use a reach grid and turn the base for the chosen arm |
| N | 12, 17, 16, 6, 19 | 2,000 | 5 / 5 | 0 | Allow more torso motion for difficult approaches |

The final change relaxed a constraint that held one torso joint to a fixed function of another. The [inverse kinematics solver](../../experiments/behavior/motion.py) can now pay a small cost to bend further on a difficult reach. The [approach controller](../../experiments/behavior/stance.py) uses a separate reach estimate for that case. Those details and the navigation logic matter when interpreting the contribution of a learned predictor.

## Counting attempts

- The official evaluator ran in `train` mode with RGB-D and a WebSocket policy supplying six commands at a time. A diagnostic launcher enabled a stack trace on request. No scene geometry or success signal entered the scored controller through that launcher. These development trials used custom action limits. The first score after exceeding a limit can be one step later than the requested number.
- In runs D, F and G a wall-clock stop ended all remaining active instances at steps 711, 624 and 1,090 respectively. We keep the evaluator's failure reason and count all eight as misses. A blank reason means the record did not supply one.
- Two earlier five-step checks of the training scene at index 0 ended without success. These were installation checks before the 14 policy pilots. The 70 rows here cover the 14 pilots including both rollouts in B. There are no public-test scores in this table.
- The JSON records store the settings, score fields and SHA-256 for each original evaluator JSON file. The command below rebuilds the original score serialization and verifies the CSV. This provides an audit of the measurements. Experimental intermediate versions and sensor streams are absent. The [registered final controller](public-lock.json) has its own fixed code, weights and evaluator hashes.

```bash
python -m experiments.behavior.records training
```
