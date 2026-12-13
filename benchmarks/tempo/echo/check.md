# Can the model tell when the next push is hard to predict?

The motion model makes two forecasts. One describes the pose we should see next. The other describes the predicted contact in 32 learned numbers. We can encode the predicted pose in those same 32 numbers and measure disagreement before the robot moves. Both estimates come from one model. Agreement does not guarantee accuracy.

We checked this idea on the last 64 [practice groups](../tournament/README.md) from four offsets per attempt, for 49,152 overlapping windows. We used the actual recorded commands for the next nine steps, starting from the sensor reading at each offset. The check uses the averaged absolute difference between codes, summed through each horizon. Its target for this diagnostic is motion error against the later sensor reading. Combine center error and angle error in radians by Euclidean norm, with 24.5 pixels per radian. [Source](../../../experiments/tempo/echo.py) · [Measurements](forecast.json).

| Commands ahead | Moving windows | Rank correlation with error | Large errors flagged | By predicted travel alone |
| --- | ---: | ---: | ---: | ---: |
| 1 | 24,427 | 0.455 | 1,050 / 2,442 | 60 / 2,442 |
| 3 | 31,088 | 0.381 | 952 / 3,108 | 338 / 3,108 |
| 6 | 39,905 | 0.248 | 598 / 3,990 | 917 / 3,990 |
| 9 | 45,893 | 0.238 | 400 / 4,589 | 1,267 / 4,589 |

We flag the largest tenth of the disagreement values, rounding the count down, and count the overlap with the largest tenth of actual errors. The final column flags the same number by the predicted distance traveled by the center. A moving window includes at least one observed center change above 0.6 pixels or angular feature above 0.025 in magnitude. That restriction uses future measurements for the diagnostic only. See the unfiltered results and predicted angular travel in the JSON.

Disagreement identified 43.0% of the largest one-step errors. At nine moves it caught just 8.7%, while predicted travel caught 27.6%. The practice windows are correlated, and these checks have informed the design. They do not tell us whether a planner that prefers consistent paths will be more successful.

## Reproduce

The second command audits the stored record. The third generates a new record on CPU after the downloads. Small numerical changes can alter ranks and ties.

```bash
python tools/artifacts.py fetch tempo-models tempo-tournament
python -m experiments.tempo.echo
python -m experiments.tempo.echo --generate --out scratch/echo.json
```
