# Can Fiber interpret an instruction by imagining actions?

We gave the frozen predictor eight small movements in opposite pairs. Each movement produced a predicted visual embedding. Feeding that embedding back as an imagined goal showed how the predictor would respond to its own movements. This supplies a local calibration for interpreting a real goal.

On [the same open-room cases](radial.md#results), calibration improved the interpretation of curved programs from imagined consequences. It made human voice and actual image goals worse. Here are scores on turns between cardinal axes with 16 choices, averaged across three models.

| Input | Original inverse action | Calibrated inverse action |
| --- | ---: | ---: |
| New speaker, familiar word | 33.82% | 25.90% |
| Written direction | 55.78% | 38.38% |
| Straight program | 54.15% | 63.50% |
| Left curve | 54.99% | 70.65% |
| Right curve | 55.28% | 72.22% |
| Actual goal image | 67.57% | 58.25% |

For a program, the original inverse action is a prediction from its imagined image. Simply taking the given program's mean direction does much better. Speech passes through the model's predicted text embedding. The calibration step receives one goal vector and no sensor identity.

## Procedure

1. From each of the 128 starts, forecast the embedding of a future image after eight identical actions. Use eight evenly spaced headings at radius 0.75, starting at π/32 radians. No simulator is queried for the probe responses.
2. Ask what the predictor would do for each imagined goal. For each of seven internal measurements, subtract opposite responses, divide by two and solve for a local linear change per action. A regularized inverse maps the change back into action units. The [implementation](../../fiberjepa/consequences.py) uses a relative penalty of 0.001.
3. For the query, subtract either the average probe response or the response to the current image. Apply the local inverse, rotate the resulting vector and use the [same candidate scorer](radial.md). The table uses the inverse-action measurement and the average of the probes.
4. Keep the four direct comparisons and all fourteen combinations of measurement and centering. There is no test-set choice of measurement per sensor. The [synthetic tests](../../tests/test_predictive_consequences.py) include a three-dimensional example. The learned command tests are two-dimensional.

The distinction matters. A system can recognize its own predictions better than real observations. We next tried to learn [a common displacement](potential.md) using paired outcomes from actual training trajectories.

[All 18 methods](scores/geometry/consequences.csv) · [All fits, earlier parent and intervals](scores/geometry/consequences.json) · [Inference](../../experiments/multimodal/consequence_probe.py) · [Audit](../../experiments/multimodal/consequence_report.py)

After the [radial reproduction](radial.md#recompute), run the following.

```bash
python tools/artifacts.py fetch multimodal-consequences
python -m experiments.multimodal.consequence_report
```
