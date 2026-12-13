# When can Unified skip search?

A search can be expensive even when its output has almost zero weight. This optional controller omits it only if the maximum local change in any command coordinate is at most **0.002** for every member of the current batch. It uses the same checkpoint and observations. The default controller continues to search.

[Controller](../../../fiber/bounded.py) · [Paired calls](summary.json) · [First hits and search counts](paired.csv) · [Actions and replay receipts](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-bounded.zip)

## What the bound means

Let `b` be the direct plan, `p` the searched plan and `w` the weight given to search. The normal output mixes them as `b + w(p − b)`. Both plans lie in [−1, 1], so the difference from `b` is at most `2w` per coordinate before rounding. The same late correction and clipping are applied. The comparison assumes identical input images and memory. In a feedback loop small changes in one command can change future images and lead to larger deviations. The bound gives **no guarantee** on a full trajectory.

```python
from fiber import bounded
from fiber.unified import Session

controller = bounded.controller("models/shared/prior_0.pt", device="cpu")
# Supply uint8 RGB images and the number of available actuators.
episode = Session(controller, goal_rgb, actuators=2)
commands = episode.advance(current_rgb)
print(controller.counts)
```

## Same observations, same memory

We timed 50 sequences of five observations on each device, at batch one with fit 0, alternating which system ran first. The two calls received the same memory from the full controller. Each row below shows median time for the first decision, in milliseconds. Each skip count covers all 250 decisions on one device. The two devices had identical skip counts.

| Task | Skipped | M3 Max CPU | CPU with skip | RTX PRO 6000 | RTX with skip |
| --- | ---: | ---: | ---: | ---: | ---: |
| TwoRoom | 60 | 93.54 | 91.73 | 156.56 | 150.03 |
| Reacher | 250 | 91.86 | 7.56 | 154.97 | 11.56 |
| Cube | 250 | 90.41 | 7.23 | 154.68 | 11.46 |
| PushT | 0 | 92.29 | 92.00 | 155.03 | 155.50 |

The largest coordinate difference was below 0.000896. All unskipped outputs matched exactly. These are paired eager calls, including host code. [CUDA graph results](../README.md) use a different execution mode. We did not combine the two optimizations.

## New observations after executing actions

We also ran the optional controller in the actual simulators on 1,050 familiar trials on the A100, using all three fits. Both controllers solved **1,048**. No binary outcome changed. Thirteen first-hit times changed. Only 434 of the 1,050 action sequences were byte identical. Error in a single decision differs from accumulated change in a closed loop.

| Public task | Both solved / 150 | First hits changed | Same actions | Skips / requests |
| --- | ---: | ---: | ---: | ---: |
| Cold TwoRoom | 150 | 1 | 72 | 95 / 285 |
| Cold Reacher | 150 | 2 | 3 | 688 / 688 |
| Cold Cube | 150 | 0 | 8 | 409 / 409 |
| Cold PushT | 150 | 0 | 150 | 0 / 711 |
| H-JEPA Cube | 150 | 1 | 0 | 740 / 740 |
| H-JEPA PushT | 148 | 0 | 150 | 1 / 1,076 |
| H-JEPA FourRoom | 150 | 9 | 51 | 2,821 / 2,821 |

An eligible sample shares search with the rest of its batch if any other sample needs search. This explains the low skip rate in mixed batches. The panels reuse [familiar starts](../../shared/transfer/public.md). This is an engineering regression check.

## Recheck

```bash
python -m experiments.performance.omission_report
python tools/artifacts.py fetch unified-public unified-bounded
python -m experiments.performance.omission_report --raw results/shared
```

For native replay use `python -m experiments.performance.omission cold --verify` with the standard environment and `python -m experiments.performance.omission horizon --verify` with the H-JEPA environment. [The timing driver](../../../experiments/performance/bounded.py) requires the same cached images as the main performance study.
