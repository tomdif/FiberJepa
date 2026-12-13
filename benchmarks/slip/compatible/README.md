# Check the new object's motion before using a memory

**If grip changed, waiting for motion cost 120 solves. Checking agreement as well reduced the cost to ten.** This is a development result on reused cases. It does not establish that using memories beats resetting. Even on these cases the rule with the smallest loss had a smaller upside.

[15,360 additional attempts](attempts.csv) · [All comparisons](summary.json) · [Download](../../artifacts/slip-compatible.json) · [How the controller works](../../../experiments/slip/compatible.py) · [Fresh test](../continuity/protocol.md)

## A matched comparison

The [first pilot](../calibration/) measured the benefit and cost of reusing information from an earlier job. Here we change only the amount of that stored history used by the visual predictor. Each row uses the same 2,560 starts and conditions per column. The previous job used a different shape, view and target. The first three rows are reused from the first pilot.

| Rule | Same grip | Changed grip | Change from reset, same | Change from reset, changed |
| --- | ---: | ---: | ---: | ---: |
| Reset | 2,175 | 2,175 | — | — |
| Keep everything | 2,218 | 1,910 | +43 | −265 |
| Fade with new evidence | 2,224 | 2,109 | +49 | −66 |
| Wait for motion | 2,196 | 2,055 | +21 | −120 |
| Wait and check agreement | 2,189 | 2,165 | +14 | −10 |
| Start with a weak hint, then check | 2,211 | 2,139 | +36 | −36 |

In the two waiting conditions the first command matches reset. Both cap prior evidence at four effective observations. Both ramp it up as the controller observes motion in the new job. In the agreement condition the robot also compares the direction of the 16 numbers from the earlier job with the direction of the 16 it has just measured. Cosine similarity 0.38 gives half weight. An optional hint adds up to 0.4 observations before the first contact. No rule receives the true grip.

With different grip, agreement vs waiting alone gained 136 cases and lost 26, a net +4.30 percentage points. All eight pairs of groups improved. With unchanged grip, the rule gained 20 and lost 27. These comparisons depend on a single model fit. We inspected similarity distributions and partial development scores, including the first ten groups, when designing the next test. The [new registration](../continuity/protocol.md) uses three fits and distinct job pairs.

## Reproduction

```bash
python -m experiments.slip.compatible_report
python tools/artifacts.py fetch slip-pilot slip-compatible
python -m experiments.slip.compatible_report --traces results/slip/compatible
python -m pytest tests/test_slip_continuity.py -q
```

To regenerate the additional trials, load the [pilot dependencies](../pilot/README.md) on CUDA and run `python -m experiments.slip.compatible_dev --out scratch/compatible`. The original archives include the command, image-derived observation, physical pose, memory and weighting trace for every target.
