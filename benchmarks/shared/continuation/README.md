# Learning to finish a push

**Including the previous motion helped most when the controller saw a fresh image every five commands.** With ordinary search, training on the ends of pushes with their prior motion raised success by move 90 from 1,113 to 1,131 out of 1,152 relative to the same examples with that history erased. With observations every ten moves the counts went from 1,082 to 1,086.

[Design](design.md) · [Training records](fits.json) · [All 18,432 outcomes](practice.csv) · [Selection](practice.json) · [Nine full checkpoints](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-continuation-models.zip) · [Action tapes and replays](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-continuation.zip) · [Checksums](../../artifacts/unified-continuation.json)

## Same paths, different moments

All versions use one shared network with 3,588,993 trainable parameters. At training time we changed which part of a recorded sequence the proposal learner could see. At inference time we optionally matched half of its duration requests to the current planning horizon, with a ten-command minimum. We kept 641 forecasts per decision, the original contact predictor and the same RGB inputs. We disabled response correction throughout this experiment.

Each count is out of 1,152 attempts on 384 practice tasks with three fits. “Five, 25” means a new observation every five commands and success by command 25. Each source has equal weight in the points column. The [decision rule](design.md#decision) gives success at 90 twice the weight of success at 25 and four times the weight of success at 50.

| Training and search | Five, 25 | Five, 50 | Five, 90 | Ten, 25 | Ten, 50 | Ten, 90 | Points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 880 | 1007 | 1109 | 795 | 800 | 1097 | 18723 |
| Original with matched durations | 855 | 1013 | 1102 | 794 | 798 | 1079 | 18546 |
| Start | 866 | 1016 | 1102 | 804 | 807 | 1092 | 18679 |
| Start with matched durations | 872 | 1012 | 1114 | 802 | 806 | 1089 | 18710 |
| Finish without history | 853 | 1016 | 1113 | 784 | 788 | 1082 | 18567 |
| Finish without history, matched durations | 849 | 994 | 1096 | 783 | 787 | 1074 | 18385 |
| Finish | 896 | 1038 | 1131 | 798 | 808 | 1086 | 18857 |
| **Finish with matched durations** | 892 | 1037 | 1129 | 795 | 802 | 1091 | 18860 |

## What the selection misses

The highest total wins by three points. The two leading rows share the same weights. There is little evidence for preferring one duration rule on this sample. We carry the predeclared choice into a separate evaluation to avoid choosing again on fresh cases.

* With images every five commands, the selected version gained 40 successes and lost 20 by move 90 compared with the original. At ten, it gained 49 and lost 55.
* On large turns with a return to the starting point, the selected version improved early success from 78 to 90 of 192 at five. At ten it fell from 59 to 47. By move 90 it reached 184 and 169 respectively, against 174 and 166.
* The 2,304 original first-hit times all reproduced. Repeated fits on the same tasks are paired. These cases also informed earlier choices, so the results estimate practice performance.

## Verification

Run `python -m experiments.shared.continuation_bench report` to recompute the table from the published outcomes. With the action archive unpacked at the repository root, add `--raw results/shared/continuation` to check the underlying runs. The [contact model experiment](../rollout/README.md) asks a separate question using intermediate images from these same training paths.
