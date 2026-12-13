# Learning how a request moves the pusher

An image of the pusher after a movement tells us something about the controls. If the pusher moved to the left of its expected position, was that a one-off collision or a consistent change in how requests are carried out? A correction can help with the latter and hurt with the former.

**The winning update (`discount`) gives older observations less weight when a new movement is surprising.** All six estimators use the same [Combined network and search](../combined/controller.md). Only the rule that updates the response from the images and requests changes. We applied the [decision rule](design.md) before evaluating the [joint fit](../unified-v2/README.md) on new draws.

The 36,864 runs cover 256 practice starts, three training repetitions, two camera rates, four response conditions and six estimators. Each success count below is out of 1,536 attempts by command 90. The two camera rates and three fits repeat the same starts. The selection score awards points for success by 25, 50 and 90 commands, with half the weight on unmodified controls.

| Estimator | Normal | Unequal gain | Rotation | Gradual change | Weighted points |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 1,452 | 1,328 | 1,328 | 1,052 | 49,037 |
| Lower penalty | 1,451 | 1,326 | 1,335 | 1,007 | 48,814 |
| **Forget after surprises** | 1,452 | 1,328 | 1,339 | 1,185 | 49,614 |
| Lower penalty and forgetting | 1,451 | 1,323 | 1,334 | 1,145 | 49,362 |
| Lower penalty and rotated prior | 1,451 | 1,301 | 1,361 | 1,031 | 48,936 |
| All three changes | 1,451 | 1,306 | 1,363 | 1,170 | 49,519 |

## Where the selected update changed outcomes

Each row compares the selected estimator with the original on the same 768 attempts. Gains and losses count individual attempts that crossed the success threshold by command 90. Scores here reflect model selection. The [reversal study](../reversal/protocol.md) uses new starts, different changes to the controls and a separate recovery comparison with a shared history.

| Camera interval | Condition | By 25 | By 50 | By 90 | Gains | Losses | Change at 90 (pp) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | Normal | 583 | 659 | 732 | 0 | 0 | +0.00 |
| 5 | Unequal gain | 464 | 599 | 692 | 20 | 25 | -0.65 |
| 5 | Rotation | 437 | 585 | 700 | 27 | 19 | +1.04 |
| 5 | Gradual change | 457 | 522 | 683 | 65 | 24 | +5.34 |
| 10 | Normal | 535 | 536 | 720 | 0 | 0 | +0.00 |
| 10 | Unequal gain | 228 | 250 | 636 | 20 | 15 | +0.65 |
| 10 | Rotation | 197 | 212 | 639 | 19 | 16 | +0.39 |
| 10 | Gradual change | 242 | 271 | 502 | 112 | 20 | +11.98 |

## Reproduction

[Estimator](../../../fiber/adaptation.py) · [Complete ledger](practice.csv) · [Summary and paired changes](practice.json) · [Feasibility check](drift.json) · [Action records](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-adaptation.zip) · [Hashes](../../artifacts/unified-adaptation.json)

From a research checkout the first command recomputes the selection from the compact ledger. The remaining commands also check the stored actions and independent replay records.

```bash
python -m experiments.shared.adapt_report
python tools/artifacts.py fetch unified-adaptation
python -m experiments.shared.adapt_report --raw results/shared/adaptation
```
