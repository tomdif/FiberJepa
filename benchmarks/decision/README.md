# Can Fiber pick a better push from D-JEPA’s own proposals?

**Yes on this selection task. We still cannot attribute the gain to the new learning target.** On 256 independent PushT episodes, Fiber’s neighborhood selector picked 246 successful sequences (96.09%). The published D-JEPA relational checkpoint picked 223 (87.11%). Training our same network to predict success directly produced 245. A model given only the proposed command sequences also reached 245.

[Locked design](protocol.md) · [Registration and fit hashes](registration.json) · [Prediction hashes](predictions.json) · [All comparisons](confirmation.json) · [Anonymous paired outcomes](confirmation-counts.json) · [Implementation](../../experiments/decision/)

[Transfer to Reacher](reaching/README.md) tests the exact same PushT weights on another task. The first terminal selector chose 113 successful reaches out of 128, close to 112 with a fixed rank blend.

In [the driving comparison](road/README.md), 200 held-out scenes gave 96.00 for the main Field selector and 96.63 for the simple D-JEPA fusion. Removing the preference for central paths and the switching threshold improved the first fit to 96.89.

## What was fixed

Every method sees the same 63 possible 25-command pushes per episode. The authors recorded what happened when each was executed. Both primary Fiber versions receive the same 386 values per option as the D-JEPA relational model. Those include two sets of predicted goal differences and the cost rank in each model. The original method also uses its fusion scores and IDs to resolve ties. Our selector derives the fusion from the two ranks and gets no identifier. All three use the same underlying predictions. No policy receives a grade while choosing a push.

The [authors’ generation procedure](https://github.com/NEBULIS-Lab/D-JEPA/blob/39be59d06eb184a24fabf8bfa97c630e68ece842/docs/CANDIDATE_GENERATION.md) starts from a demonstrated action, includes related alternatives and filters a larger pool using a world model. The demonstrated action is excluded. There are 6,662 successful options among 16,128, with at least one success and one failure in every set. Even the commands-only selector therefore benefits from the construction and preselection of the pool. These conditions make correct ranking much easier than inventing a push from scratch.

## What Fiber added

Consider a path that stops exactly where we want it to. If a small change of direction leads to failure, a second path with many good neighbors might be a better choice. We represent each proposal with 111 statistics of ranks and similarities, including how highly the nearest predicted futures rank in the two models. A small network with 14,581 trainable parameters maps these statistics to a score.

The **direct** version learns whether each option succeeds, with an extra penalty for assigning probability to unsuccessful choices. The **region** version also predicts how many other options in a similar part of the forecast space succeed. Its 36 targets omit the proposal being scored. Both selectors use the same architecture and 450 training steps. This is supervised learning over two frozen JEPA forecasts. No new visual world model was trained and the original Fiber path generator did not supply these actions.

## Two registered tests

| Neighborhood selector vs | Wins | Losses | Ties | Net percentage points | Adjusted interval | Exact paired p |
|---|---:|---:|---:|---:|---:|---:|
| D-JEPA relational | 25 | 2 | 229 | **+8.98** | **+4.69 to +13.67** | 0.00000565 |
| Direct selector | 1 | 0 | 255 | +0.39 | 0.00 to +1.56 | 1.00 |

The 97.5% intervals jointly resample episodes 100,000 times. Our rule required both lower bounds above zero and at least three points over the released comparator. **Only the external comparison passed.** The region version lost ground to the direct one in both other fits. Against commands alone it gained eight and lost seven in the primary fit. The improvement over the external release is repeatable here. Our data do not establish a specific advantage of predicting neighborhood outcomes.

Our replay matches the relational row of [D-JEPA, Table 5](https://arxiv.org/html/2609.24749v1). The same paper’s calibrated composition scores 225/256 (87.89%) with an additional predictor modification. We did not rerun that variant or make a paired claim about it. The 99.22% multi-geometry result in that table uses a separate 128-start mechanism study. Neither population is PAARBench.

## Every selector

The first three columns count independent confirmation successes out of 256 on the **same** episodes. The last column uses a separate set of 64 calibration starts. The reference threshold was calibrated upstream. The untrained rules and released checkpoint are repeated for ease of comparison. Only the first fit and two contrasts above were primary.

| Decision rule | 11817 | 42 | 3072 | Calibration 11817 |
|---|---:|---:|---:|---:|
| `lewm` | 214 | 214 | 214 | 52 |
| `tdjepa` | 197 | 197 | 197 | 49 |
| `base` | 224 | 224 | 224 | 51 |
| `d_jepa` | 223 | 223 | 223 | 54 |
| `median` | 228 | 228 | 228 | 58 |
| `neighbors` | 223 | 223 | 223 | 54 |
| `terminal_direct` | 245 | 243 | 246 | 61 |
| `terminal_region` | 246 | 242 | 242 | 59 |
| `trajectory_direct` | 243 | 243 | 242 | 61 |
| `trajectory_region` | 243 | 244 | 243 | 63 |
| `commands_direct` | 247 | 252 | 247 | 60 |
| `commands_region` | 244 | 248 | 244 | 62 |
| `full_direct` | 245 | 249 | 245 | 62 |
| `full_region` | 242 | 248 | 245 | 62 |
| `bare_direct` | 245 | 244 | 245 | 60 |

`trajectory` adds predicted intermediate frames to terminal inputs, `commands` adds action sequences and `full` adds both. `bare_direct` uses action sequences alone. Compare [training folds](development.json), [all calibration fits](calibration.json) and [calibration counts](calibration-counts.json).

The fixed shuffle changed **one of 6,912** learned choices across confirmation fits, for `full_direct` at seed 11817. Neither primary selector changed a choice. No maximum tied. We retained the original order, including the affected choice, under the [published receipt](https://github.com/tomdif/FiberJepa/commit/81a167b). We have no basis for assuming exact permutation invariance on other machines.

## Verify without downloading a model

The [study](https://github.com/tomdif/FiberJepa/commit/c8aa7b6) and the [choice hashes](https://github.com/tomdif/FiberJepa/commit/81a167b) were public before local scoring. Outcome strings in the two counts files preserve each episode's paired success pattern across 15 methods within a fit. They contain no original inputs, actions, IDs or model weights. To recompute the totals, intervals and decision rule from the repository root, run

```bash
python -m experiments.decision.analysis
python -m pytest tests/test_decision.py -q
```

## Repeat the fits and scoring

Check the separate [data](https://huggingface.co/datasets/Shuaijun/D-JEPA-Dataset) and [model](https://huggingface.co/Shuaijun/D-JEPA) cards before downloading. The cards flag outstanding publication and redistribution terms. We link the original files and exclude the upstream data, checkpoints and fitted weights from our release. The repository license covers our code only in this comparison.

These commands use the original v1 supervision archive and pinned code. Start in the Fiber-JEPA repository with the Python environment active. Use a fresh output folder. We used Python 3.12.13, PyTorch 2.8.0, NumPy 2.2.6 and a single CPU thread on an Apple M3 Max.

```bash
set -e
dest=research/decision
mkdir -p "$dest/pusht-relational"
git clone --filter=blob:none https://github.com/NEBULIS-Lab/D-JEPA.git "$dest/D-JEPA"
git -C "$dest/D-JEPA" checkout --detach 39be59d06eb184a24fabf8bfa97c630e68ece842
dataset=https://huggingface.co/datasets/Shuaijun/D-JEPA-Dataset/resolve/05f2a0922f6d48345c6b870ff45d39cecd9aa400
profile=https://huggingface.co/Shuaijun/D-JEPA/resolve/be170e07d9de744e20b54cb6512c9d54cec44939/pusht-relational
curl -fL "$dataset/D-JEPA-supervision-v1.zip" -o "$dest/D-JEPA-supervision-v1.zip"
for f in config.json model.pt
do
  curl -fL "$profile/$f" -o "$dest/pusht-relational/$f"
done
python -m experiments.decision.study fit
python -m experiments.decision.study selection
python -m experiments.decision.study calibration
python -m experiments.decision.analysis --root "$dest"
```

Exact replay checks the digest of every network before selecting. Different CPUs or linear algebra builds can produce different weights. Use [the independent replication command](../../experiments/decision/replicate.py) below for such a run. It keeps new outputs separate and reports any divergence from the registered choices. No digest or result from a new fit replaces the primary evidence.

```bash
python -m experiments.decision.replicate --folder results/decision-replication
```
