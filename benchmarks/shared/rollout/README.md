# Learning from the middle of a push

**When one of the supplied plans could solve the task, the contact score selected a solution 456 out of 516 times (88.37%), up from 396 (76.74%).** Training on extra observations of the same simulated paths cut the mean discrepancy in predicted angular distance from the goal from 11.23° to 6.53°. Simply continuing training on the original archives made little difference.

[Training design](design.md) · [Ranking design](ranking.md) · [All selected paths and ranks](ranking.csv) · [Grouped comparisons](ranking.json) · [Twelve complete checkpoints](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-rollout-models.zip) · [Every prediction](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-ranks.zip) · [Checksums](../../artifacts/unified-ranks.json)

## Fixed plans, different contact predictions

Start from the same 641 requests per decision, stored in the [original path audit](../candidates/README.md). The 256 practice goals and three fits produce 768 separate searches, with 492,288 paths scored by each model. All scores use the two RGB observations, the local forecast, the same penalty for leaving the image and zero action history. The policy has to pick a whole 25-command plan with no further feedback. Only the local term ranks these paths. The full controller also uses other terms and replans.

| Training | First choice solves | Top four contain a solution | Top 16 | Top 641 | Mean angular discrepancy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier predictor | 396 | 439 | 468 | 516 | 11.23° |
| Restart every five | 403 | 441 | 472 | 516 | 11.13° |
| Continue predictions | 404 | 444 | 472 | 516 | 11.16° |
| **Restart with extra images** | **456** | **487** | **498** | 516 | **6.53°** |
| Continue with extra images | 445 | 478 | 496 | 516 | 6.64° |

Each count in the first table is out of 768. A successful path reaches the native position and angle criteria simultaneously by move 25. The angle column averages the absolute difference between the predicted and actual *magnitude* of the remaining angle to goal at move 25. Opposite errors of equal size look identical to this metric. It cannot measure signed orientation accuracy.

Of the 120 baseline selection failures where a solution was present, the restart model with extra images recovered 73. It lost 13 former successes. The other 252 searches lacked a solution under any ranking.

| Motion | Earlier first choice | Restart with extra images | Available solutions¹ |
| --- | ---: | ---: | ---: |
| Translate | 183 | 189 | 192 |
| Large turn | 61 | 78 | 101 |
| Translate and return | 142 | 176 | 189 |
| Large turn and return | 10 | 13 | 34 |

¹ Searches with at least one solution, out of 192 per group. For the hardest returns, 158 of 192 searches require a new path before better ranking can help. These are repeatedly used practice cases. The [controller screen](design.md#decision-before-practice) makes a separate selection and an independent evaluation is necessary to measure transfer.

## What happens when the controller executes the moves?

**The selected contact model doubled early success on large turns with a return.** With an image every five commands, it reached 156 of 192 such goals by move 25, up from 78. With an image every ten commands, it reached 123 instead of 59. Each comparison uses 64 practice goals with three fits. The planner can change its plans as new images arrive.

[Every first hit](practice.csv) · [Practice decision](practice.json) · [Commands and independent replays](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-rollout.zip) · [Archive checksums](../../artifacts/unified-rollout.json)

Each count below is out of 1,152 attempts, covering 128 archived and 256 constructed tasks at three fits. “Five, 25” means a new observation every five commands and success by command 25. The [registered points rule](design.md#decision-before-practice) balances the two sources and weights success by 25, 50 and 90 by 2, 1 and 4.

| Training and search | Five, 25 | Five, 50 | Five, 90 | Ten, 25 | Ten, 50 | Ten, 90 | Points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier predictor | 880 | 1007 | 1109 | 795 | 800 | 1097 | 18723 |
| Restart every five | 878 | 1006 | 1105 | 788 | 793 | 1084 | 18597 |
| Continue predictions | 866 | 1009 | 1109 | 782 | 789 | 1068 | 18470 |
| **Restart with extra images** | 1025 | 1111 | 1138 | 939 | 943 | 1118 | 19936 |
| Continue with extra images | 1037 | 1113 | 1138 | 930 | 935 | 1099 | 19862 |

Compared with the earlier predictor, the selected variant gained 169 early successes and lost 24 at five. At ten it gained 167 and lost 23. By command 90 the gains narrowed to 29 and 21 net successes. On archived tasks alone at ten, success by 90 dipped from 377 to 373 out of 384. Every baseline first hit agreed with the previous ledger.

We changed only training of the local contact predictor. Search, path proposals and the 641-forecast budget stayed fixed. We disabled response correction for all five rows. This selection shares practice data with earlier studies. It identifies a candidate for the next independent test. The [proposal experiment](../continuation/README.md) uses the same extra sequences for a different part of the model.

Run `python -m experiments.shared.rollout_bench report` to verify the controller table. With the action archive unpacked at the repository root, add `--raw results/shared/rollout` to verify all 11,520 attempts.

## What changed in training?

Every fit started with a [Combined checkpoint](../combined/controller.md) and updated only its 102,500-parameter visual interaction network. All other weights matched their starting values exactly. Each continuation used 4,096 updates of 256 examples. Two versions used extra measurements from the [existing simulated training paths](../hindsight/README.md). Replaying all 33,218 paths of length 25 yielded 863,668 camera observations, including the identical start and end images. The [hashes](frames.json) cover the observations and requests. The [weight audit](fits.json) records the altered parameters, initialization, update counts, source hashes and training losses.

Every five moves, the restart version begins prediction from the measured image features. The continuous version uses the previous prediction, but cuts gradient propagation at the same boundary. Both approaches trained successfully. At evaluation each forecast runs for all 25 moves from the first frame.

## Reproduce

The compact analysis reads the input hashes and result ledger in this checkout. The extra archives let you reconstruct the full comparison from the raw ranks, simulated paths and model files.

```bash
python -m experiments.shared.rollout_ranking report
python tools/artifacts.py fetch unified-options unified-ranks
python -m experiments.shared.rollout_ranking report --raw results/shared/rollout-ranks
python tools/artifacts.py fetch unified-hindsight unified-rollout-models
python -m experiments.shared.rollout_bench weights
```

To repeat training in an isolated checkout, restore the [hindsight data caches](../hindsight/README.md#reproduction) and [training environment](../unified.md). Start with the original hindsight weights. Use a clean destination for generated fits. Commands that verify hashes require the recorded versions and training hardware.

```bash
python -m experiments.shared.rollout_frames render
python -m experiments.shared.rollout_frames encode --device cuda
python -m experiments.shared.rollout_frames verify
for seed in 0 42 3072
do
    for method in restart carry restart_extra carry_extra
    do
        python -m experiments.shared.rollout_fit "$method" --seed "$seed"
    done
done
```

[Objective](../../../experiments/shared/rollout_loss.py) · [Training](../../../experiments/shared/rollout_fit.py) · [Reproduction and deployment](../../../experiments/shared/rollout_bench.py) · [Fixed-path evaluation](../../../experiments/shared/rollout_ranking.py)
