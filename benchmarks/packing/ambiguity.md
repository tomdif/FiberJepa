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
