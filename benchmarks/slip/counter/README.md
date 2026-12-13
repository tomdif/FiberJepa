# Using a failed push to choose a second path

**Remembering how the object actually moved helped.** A model that learned which parts of the first prediction error to carry over cut pose error by 26% and picked 371 more successful alternatives per 61,440 choices. Once the model learned motion, adding a visual prediction target produced no detectable gain in choice.

[Registered design](protocol.md) · [Frozen inputs](lock.json) · [All groups and fits](extension.csv) · [Scores and intervals](extension.json) · [Earlier development scores](development.json) · [Source](../../../experiments/counter/)

## What did the model see?

Imagine rewinding a video to the first frame, keeping the object and grip identical, and trying another sequence of commands. Each puzzle has eight recorded paths. The model watches one, then ranks the other seven without seeing their outcomes. The measured goal is used only for choosing the path. We know what would happen because we already replayed every option in the simulator.

The comparison covers **1,536 starting puzzles**, each at five friction settings, with eight choices of which path to watch first. At command 21 there were 430,080 eligible path comparisons. These are correlated views of the same puzzles. Each of the 64 outline and camera groups supplies one independent unit for resampling. These groups were held out of fitting and previously studied in [another memory experiment](../swap/README.md).

A hit means the center is within 20 board units and the angle is within 20° at that instant. Only **32,384 of 61,440** choices had any successful option. The ceiling was 52.71%. The joint model found 84.87% of those opportunities. Even when the observed attempt failed, it found 7,357 of 11,049 possible recoveries. It had access to the same fixed options as its controls. A new scene, an unrecoverable first push or a ten-frame hold could give different results.

| Method | Mean pose error ↓ | Hits per fit ↑ | Hit rate |
| --- | ---: | ---: | ---: |
| First eligible path | — | 22,104 | 35.98% |
| Forecast without memory | 35.11 | 23,263 | 37.86% |
| Visual memory | 18.33 | 27,113 | 44.13% |
| Memory plus the entire observed error | 19.38 | 26,991 | 43.93% |
| Retrain without comparing the paths | 17.51 | 26,896.3 | 43.78% |
| Compare paths, train on motion | 13.55 | 27,486 | 44.74% |
| Compare paths, train on motion and visual code | 13.57 | 27,484 | 44.73% |

The three learned rows at the bottom average three fits. Pose error combines Euclidean center error in aligned image pixels with angular error at a radius of 24.5 pixels. The joint model loads 471,582 parameters including its frozen visual and memory encoders. A shared residual can correct many poses without changing which path ranks first. That helps explain how forecast accuracy could improve much more than choice.

## All six registered comparisons

Positive gains favor the candidate. Intervals are two-sided 99.1667% group bootstrap intervals using the same 60,000 draws across tests. They measure variation across these groups conditional on the fitted weights. Error gains are relative reductions. Choice gains are percentage points over all eligible choices.

| Candidate over control | Gain | Interval | Cleared threshold? |
| --- | ---: | ---: | --- |
| Joint over memory, error | 25.98% | 23.59 to 28.24 | Yes, above 10% |
| Joint over carrying the full error, error | 29.99% | 27.01 to 32.56 | Yes |
| Joint over memory, choice | +0.604 | +0.205 to +1.007 | Yes |
| Joint over motion alone, choice | −0.003 | −0.125 to +0.117 | No |
| Eight contact regions over a single total, error | −1.21% | −1.50 to −0.94 | No, worse |
| Relative visual code over absolute targets, choice | −0.011 | −0.111 to +0.088 | No |

Error fell in all 64 groups against visual memory. Choice improved in 45 and fell in 19. This supports learning how to use a recent movement error. The data do not establish that the extra visual-code loss, finer contact labels or the triplet objective help selection.

## Reproduce

In the repository training environment, the first command verifies the group table and rebuilds the inference without any downloads. The remaining commands check the [30 heads](../../artifacts/counter-models.json), practice and per-path exports from [seed 0 and controls](../../artifacts/counter-0.json), [seed 42](../../artifacts/counter-42.json) and [seed 3072](../../artifacts/counter-3072.json).

```bash
python -m experiments.counter.analysis extension
python tools/artifacts.py fetch tempo-models slip-fits counter-models
python -m experiments.counter.registry --weights
python tools/artifacts.py fetch tempo-tournament slip-practice counter-sectors counter-0 counter-42 counter-3072
python -m experiments.counter.collect --verify-only
python -m experiments.counter.analysis extension --raw
```
