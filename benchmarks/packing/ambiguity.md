# What if a button is hidden?

All three remaining misses in the [512-game comparison](precontact.md#results-on-512-more-games) came from light group 23 on rig B. Its 35 responsive pixels all belonged to just one of the two views. The group is a result of training. Its number does not specify its physical position. We inspected those failures after scoring.

In two cases a red patch was replaced by a pale blue patch when the hand moved over it. For example, across the first case the group first voted +34, +35, +35, 0. The next four observations voted −35, −35, −35, −33 even though neither contact should have changed this light. At row 825843 its average RGB color was approximately (203, 242, 255). A 52-level gap between blue and red is enough to vote under the original rule. In the third case we had no earlier color evidence. [All errors](precontact_fresh.csv)

## Two checks

* **Color dominance.** Keep the original pixel sets and weights. Require the winning red or blue channel to beat **both** other channels by at least 50 intensity levels. The original pairwise rule compares only red and blue. Zero evidence defaults to red in both variants to ensure a forced answer on every trial.
* **Partial information.** Every hidden light can toggle a row of the learned inverse. For each press, ask whether any hidden light on either rig could change that coordinate. If none can and the estimated plan contains the press, it is part of every shortest solution **assuming the measured signs and inferred effects are correct**. For a complete plan use the first required press or stop for an empty plan. Otherwise use the first invariant required press. Defer if there is none. A wrong nonzero vote can invalidate this reasoning.

On known cases stricter colors improved Scan only from 7,344 to 7,345 correct plans. On single images the result fell from 4,512 to 1,888. More abstentions can hurt when only one view is available. [Development comparison](ambiguity_diagnostic.json) · [Errors](ambiguity_diagnostic.csv)

## Locked test

Evaluate 1,024 further episodes, 1040 through 2063, in 512 adjacent A/B pairs. No changes to the optical fits, event schedule, image size, horizon, matching or paired analysis. Run both classifiers on **every identical source image**. Primary outcome is the difference in exact shortest plans for Scan, stricter color minus the original, using the mean of pair differences with 20,000 paired bootstrap samples. Also report Carry and Single, forced guesses, complete cases, first-action coverage, wrong first actions and deferrals for both classifiers. These are separate questions. A selective score can conceal missing decisions.

[Locked inputs](ambiguity.json) · [Readout](../../fiberjepa/switch_readout.py) · [Runner](../../experiments/packing/ambiguity.py)
## Results on 1,024 further games

The original colors with Scan yielded **14,717/14,723** exact shortest sets. Stricter colors with Scan yielded **14,721/14,723**. The registered effect was +0.027 percentage points [0.000, 0.067]. Three of 512 game pairs improved and the rest tied. The interval touches zero. Stricter filtering made the simpler Single and Carry estimates worse by 35.34 points [34.51, 36.17] and 0.17 points [0.03, 0.31]. We do not adopt this change universally.

The two remaining Scan errors under stricter colors were contacts 2 and 3 of the same game pair, number 6. Rig B had no evidence from group 23 at reset. After the second contact the net count was −3. Next it was −2. Both signs were wrong. The model can recognize missing evidence, but a small nonzero vote still counts. Of 29,755 observed presses, all had the correct inferred wrist identity. Two endpoint observations repeated prior fit or development configurations.

### Can the agent act with incomplete evidence?

Each row has 14,723 questions. The first two columns require an answer every time. The partial rule can defer. The action counts use the numerical evaluation order to choose between available presses. An empty answer is valid only when the boards match. When multiple actions are possible we report the choice of the first available index, with no selection against the answer key.

| Evidence | All presses correct | First action correct with a forced guess | First action correct using common presses | Deferred |
| --- | ---: | ---: | ---: | ---: |
| Original, Single | 8,952 | 12,423 | 14,258 | 40 |
| Stricter, Single | 3,749 | 9,448 | 14,396 | 249 |
| Original, Carry | 14,630 | 14,699 | 14,714 | 0 |
| Stricter, Carry | 14,605 | 14,668 | 14,718 | 3 |
| Original, Scan | 14,717 | 14,721 | 14,721 | 0 |
| Stricter, Scan | 14,721 | 14,721 | 14,721 | 0 |

For Single with stricter colors the rule chose an action or stop on 14,474 questions, covering 98.31% of cases. On exactly those cases a forced guess gave 9,356 correct first choices, versus 14,396 from the shared presses. The common-action rule made 78 errors among the 14,474 decisions. The common-action policy improves the first-move rate even counting every deferral as a failure, +33.62 points [32.38, 34.88] by game pair. On 249 questions at least one seemingly required press was actually wrong, including cases where the specific first move was correct. The condition on trustworthy visible votes matters.

**Sensitivity to button order.** We repeated this analysis after scoring, with the private action order of sensor A. Only the evaluator maps to the answer key. The same 14,474 decisions gave 9,041 correct first actions with a forced guess and 14,342 with common actions. Both Scan variants happened to choose a valid first action on all questions in this order. They still missed complete plans. The [paired check](partial.json) is exploratory and uses the same games.

### Recompute

Fetch `packing-lights`, `packing-sensors`, `packing-precontact` and [`packing-ambiguity`](../artifacts/packing-ambiguity.json). These commands verify all six observation choices and the two orderings. The image regeneration command is `python -m experiments.packing.ambiguity render` using the same [play and EGL setup](../../docs/packing.md#cross-camera-switches). Each time, both color rules consume identical frames.

```bash
python -m experiments.packing.ambiguity report
python -m experiments.packing.partial
```

[Every comparison](ambiguity_blind.json) · [Every wrong set](ambiguity_blind.csv) · [Post-hoc paired comparisons](../../experiments/packing/partial.py) · [Independent exhaustive unit test](../../tests/test_event_history.py) · [Executing a plan](press.md)
