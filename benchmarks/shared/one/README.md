# Does predicting the effect of a path help choose it?

**The earlier FiberOne model became better at matching images to paths. Its control scores barely separated under a shared search.** This is a development analysis of one training seed. It helps distinguish a prediction metric from actual task success. The later [joint controller](../unified-v2/README.md) uses a different model and training procedure.

[Training and definitions](../one.md) · [Matched fits and settings](training.json) · [Path assignments](switch.csv) · [Episode-level uncertainty](effects.json) · [Fixed paths](rank.json) · [Current control trials](development.csv) · [Earlier trials](earlier.csv) · [Complete analysis](summary.json) · [Weights, commands and replay records](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-one.zip) · [Checksums](../../artifacts/shared-one.json)

## Same command total and same last five requests

Start two paths from the same scene. Keep the total command on each axis and the final five commands fixed. Change how the first 20 commands approach the target. The model predicts the results before seeing the actual final images. Which final photograph goes with which path?

Each model made 1,024 comparisons over 64 development episodes per environment with four alternatives each. We give a tie half credit. The table reports the `total` embedding channel. The right column assigns the two images jointly. A model can prefer the original demonstration for either target, which is why the two single-target columns are useful.

| Training | Original target | Modified target | Match both images |
| --- | ---: | ---: | ---: |
| Earlier model without path flow (`shared_plain_0`) | 811 | 447 | 727 |
| Starting weights (`shared_full_0`) | 803 | 541 | 771 |
| Paired refinement | 784 | 642 | **838** |
| Absolute refinement | 796 | 606 | 825 |
| Paired visual refinement without future code terms | 752 | 625 | 799 |

All three refinements start from the same trained parent. The [loss](../../../experiments/shared/joint.py) keeps supervision from visual measurements, actions and motion. `absolute` drops the relative terms. `no_code` removes the future embedding and relative code terms during the 16,000 extra updates. It inherits earlier embedding training. Its results cannot establish what would happen if the entire model were trained from scratch without predictive embedding loss.

| Paired refinement compared with | Difference in assignment credit | 95% interval | Adjusted interval |
| --- | ---: | ---: | ---: |
| Absolute refinement | +1.27 points | −0.59 to +3.03 | −1.37 to +3.81 |
| No further code terms | +3.81 points | +1.37 to +6.25 | +0.39 to +7.42 |

The second difference ranged from −5.08 points in TwoRoom to +10.94 in Reacher. On the 645 pairs differing by at least 0.5 mean absolute RGB units, the three refinement scores were 596, 583 and 562. These are exploratory comparisons. We inspected the counts before running [100,000 paired resamples](../../../experiments/shared/one_effect.py), preserving all four alternatives per episode and keeping the four environment counts fixed. The adjusted intervals cover ten comparisons, one per domain and one overall for each of two alternatives. Reused validation starts and a single fitted seed limit the interpretation.

## Does it produce better actions?

On 64 PushT development cases, 62 had at least one successful option among 41 fixed plans by move 25. The first proposal solved 57. The starting model's ranking solved 54. Each of the three refined models with the common local predictor solved **58**, whether ranking by the combined score or just the local effect. The [full record](rank.json) includes the selected indices and every first hit.

We also regenerated the complete feedback experiment with one current version of the search code. Each cell below lists successes by command 50 in the order **paired / absolute / no further code terms**. Each column contains 256 tasks. Validation pools the four original domains. Practice is the generated PushT set. The extension uses later archived PushT episodes. The same tasks recur across rows. Each row uses 225 forecasts per decision.

| Search | Validation | Practice | Extension |
| --- | ---: | ---: | ---: |
| Second round (`second`) | 255 / 255 / 255 | 242 / 239 / 236 | 254 / 254 / 253 |
| Include learned shapes (`draw`) | 255 / 255 / 255 | 241 / 240 / 237 | 253 / 253 / 253 |
| Smooth bends (`smooth`) | 255 / 255 / 254 | 213 / 213 / 214 | 254 / 255 / 254 |
| Flow and bends (`flow`) | 255 / 255 / 255 | 194 / 197 / 197 | 252 / 253 / 254 |
| Contact approaches (`arc`) | 255 / 254 / 255 | 241 / 243 / 245 | 255 / 254 / 254 |

The practice differences between searches are larger than the differences among the three refinements within any one search. Near-ceiling validation performance leaves little room for the training comparison. The [summary](summary.json) includes all 16,896 attempts, including settings tested for just one variant. The historical and current records are separate.

## Reproducibility

We replayed all 12,800 archived trials. Some early `arc` and `focuswide` settings omit fields for later options whose defaults are neutral. We preserved the earlier settings and reran the complete comparison with the current settings. Seven first-hit times out of 12,800 changed by a single command, between 21 and 22. All seven concern one Reacher start (episode 391, offset 124). No 25- or 50-command outcome changed. The data do not identify the cause. The archive also contains the three 4,502,090-parameter refinement fits and their matching controller checkpoints.

```bash
python -m experiments.shared.one_report
python -m experiments.shared.one_effect
```

For the raw audit, restore `shared-one`, `shared-base` and `shared-discovery` with [the artifact tool](../../../tools/artifacts.py). Run `python -m experiments.shared.one_report --raw results/shared`. With the simulators and data caches from [the training guide](../one.md#reproduce-the-training), use `python -m experiments.shared.one_refresh --verify` to replay the new actions. [Historical replay](../../../experiments/shared/one_replay.py) · [Switch computation](../../../experiments/shared/assignment.py)
