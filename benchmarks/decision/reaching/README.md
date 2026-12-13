# Can a selector learned on pushes choose a reach?

**The transferred Fiber selector chose 113 successful reaches out of 128. A two-number rule chose 112.** The PushT version of the D-JEPA relation head chose 86. The Reacher-trained head chose 115. The encouraging result is that a frozen choice rule traveled between tasks. This comparison leaves open whether the extra learning helps beyond blending two ranks.

[Protocol](protocol.md) · [Recorded choices](choices.json) · [Paired counts](patterns.json) · [Full results](scores.json) · [Analysis code](../../../experiments/reaching/report.py)

## What moved from task to task?

The [PushT-trained networks](../README.md) rank 63 alternatives using each model’s distance to the goal and how similar its predicted outcome is to others in that set. One version also learned to predict how often nearby choices succeed. For Reacher we kept all these parameters fixed, including their scales. The inputs come from two **Reacher** predictive models. Only the selector transferred. The selector neither generates commands nor receives an outcome before choosing.

The [v1 release](https://huggingface.co/datasets/Shuaijun/D-JEPA-Dataset/tree/05f2a0922f6d48345c6b870ff45d39cecd9aa400) supplies cached features and choices from development sets. We reconstructed the LeWM and temporal scores using their published implementations and verified the 386 inputs to the relation model against our terminal selector inputs, bit for bit. The Reacher reference uses the released task-specific head on those features. The 128 calibration banks differ from the formal benchmark. No images were re-encoded or actions executed here.

## Results

Every calibration bank contained a successful option. Just 917 of the 8,064 options succeeded. The 384 fitting banks are shown separately, as the task-specific method had access to Reacher development data. Cells containing three counts use seeds 11817, 42 and 3072 in order. Each number is the score of one fitted selector.

| Selector | Calibration / 128 | Fitting / 384 |
| --- | ---: | ---: |
| LeWM alone | 111 | 317 |
| Temporal distance alone | 81 | 234 |
| Simple rank blend, 40% LeWM | 112 | 327 |
| Reacher-trained D-JEPA | 115 | 353 |
| Simple rank blend, 42% LeWM | 112 | 327 |
| PushT-trained D-JEPA | 86 | 278 |
| Fiber terminal, direct | 110 / 111 / 108 | 338 / 328 / 321 |
| Fiber terminal, neighborhood | 113 / 111 / 109 | 344 / 343 / 338 |
| Fiber trajectory, direct | 77 / 69 / 74 | 243 / 231 / 241 |
| Fiber trajectory, neighborhood | 79 / 86 / 81 | 261 / 283 / 259 |

On calibration the first terminal neighborhood fit had the following paired differences. Intervals are descriptive 95% percentiles over 50,000 resamples of whole banks. A win means only Fiber chose a successful reach. Both could pick different successful reaches and tie.

| Compared with | Wins | Losses | Difference, points | Interval |
| --- | ---: | ---: | ---: | ---: |
| PushT-trained D-JEPA | 32 | 5 | +21.09 | +12.50 to +29.69 |
| Simple 42% blend | 6 | 5 | +0.78 | −3.91 to +5.47 |
| Reacher-trained D-JEPA | 4 | 6 | −1.56 | −6.25 to +3.13 |
| Fiber terminal, direct | 5 | 2 | +2.34 | −1.56 to +6.25 |

We published the [registration](https://github.com/tomdif/FiberJepa/commit/bb7dd02) and then [choice hashes](https://github.com/tomdif/FiberJepa/commit/fcdfe1c) before opening either outcome file. Shuffling the 63 alternatives changed none of the 6,144 Fiber decisions across the two populations, four selectors and three fits. An independent rebuild of the PushT networks reproduced the choices and results exactly.

## Why did adding the path hurt?

The trajectory neighborhood model won three cases and lost 37 against the terminal model in the first calibration fit. Its 239 inputs include 90 numbers describing how a predicted path resembles other paths. Their mean absolute standardized value rose from 0.78 on independent PushT to 1.26 on Reacher calibration. These values use the PushT normalization.

After seeing the scores we replaced selected input coordinates by their mean across each bank. This removes differences between alternatives in those coordinates without fitting new parameters.

| Information removed within each bank | PushT / 256 | Reacher calibration / 128 | Reacher fitting / 384 |
| --- | ---: | ---: | ---: |
| None | 243 / 244 / 243 | 79 / 86 / 81 | 261 / 283 / 259 |
| Only path similarities | 244 / 244 / 241 | 88 / 94 / 81 | 290 / 304 / 277 |
| All path information | 245 / 245 / 244 | 84 / 93 / 73 | 264 / 291 / 236 |

Some path relationships misled the transferred model. Their removal closes only part of the gap. A model trained to rely on those features may behave unpredictably when they are replaced. This [post hoc check](diagnostic.json) does not isolate a cause or establish an improved selector. The [input statistics](features.csv) and [intervention code](../../../experiments/reaching/diagnostic.py) cover both mean replacement and replacement by the training center.

During that check, the initial tie handler assumed IDs ended at 63. The PushT IDs can reach 255. The original-score assertion caught the discrepancy before export. We corrected the diagnostic, added a regression test for high IDs, and reproduced the registered totals before each intervention. The original Reacher and PushT selectors were unchanged.

## Reproduction

The committed paired counts suffice for the table and intervals.

```bash
python -m experiments.reaching.report
python -m pytest tests/test_reaching*.py -q
```

For feature-level replay, first run the [PushT setup and fitting steps](../README.md#repeat-the-fits-and-scoring). Use the same environment and exact weights. Keep the [upstream terms](https://huggingface.co/Shuaijun/D-JEPA) with their original materials. The following commands add the Reacher release and published score functions to a local checkout. The loader checks the files against the registration before import.

```bash
set -e
python -m pip install einops==0.8.1
dest=research/decision
net=reacher-world-model-full
mkdir -p "$dest/$net" "$dest/reacher-code"
profile=https://huggingface.co/Shuaijun/D-JEPA/resolve/be170e07d9de744e20b54cb6512c9d54cec44939
for f in config.json model.pt
do
  curl -fL "$profile/$net/$f" -o "$dest/$net/$f"
done
base=https://raw.githubusercontent.com
prog=$base/HKBU-KnowComp/Progress-JEPA/b4c17ca4649c9bf47272fa66c38da7a684f2a020
for f in jepa.py module.py
do
  curl -fL "$prog/$f" -o "$dest/reacher-code/$f"
done
curl -fL "$prog/config/eval/reacher.yaml" -o "$dest/reacher-code/reacher.yaml"
lewm=$base/lucas-maes/le-wm/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac
curl -fL "$lewm/jepa.py" -o "$dest/reacher-code/lewm.py"
python -m experiments.reaching.choose replay
python -m experiments.reaching.report --read-labels
python -m experiments.reaching.diagnostic
```

Use a fresh `results/reaching` directory or pass a new `--folder` to the first two Reacher commands. The post hoc diagnostic also needs the independent PushT data. The repository distributes the analysis code and anonymous aggregates. Upstream archives, trained parameters and original candidate IDs remain separate.
