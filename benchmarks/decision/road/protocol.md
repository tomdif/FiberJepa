# Does predicting alternatives help choose a simulated driving trajectory?

A trajectory can have a good predicted score but little support from nearby paths. Can the model learn when that matters? We test a score correction that also predicts what happened to **other proposals** with similar geometry. We compare it with the same architecture predicting only the focal proposal, with direct scalar fitting and with a rule that needs no new training.

## Scope

Use the [D-JEPA v1.5 release](https://huggingface.co/datasets/Shuaijun/D-JEPA-Dataset/tree/05f2a0922f6d48345c6b870ff45d39cecd9aa400) and its [driving interface](https://github.com/NEBULIS-Lab/D-JEPA/blob/39be59d06eb184a24fabf8bfa97c630e68ece842/docs/DRIVING.md). The archive contains 32 proposals per scene from Drive-JEPA. A proposal is an ego-relative x, y and heading sequence at eight half-second steps. The native score is a prediction. The proposal queries are internal features of a scorer. The recorded simulator outcomes are separate.

This is the small, task-local adaptation subset of NAVSIM v1 navtest. It does not produce a full NAVSIM benchmark score or a closed-loop driving evaluation. It tests the selector only. No new image encoder or path generator is fitted. We do not have an independent sample of unseen recordings drawn by us. The upstream authors have already reported analyses on this collection.

Use all 200 fitting scenes from five source logs and 50 calibration scenes from a sixth. The held-out 200 test scenes belong to five further logs with 84, 35, 12, 61 and 8 scenes. Check unique tokens and disjoint source logs after removing the segment suffix. Each score is the recorded continuous PDMS multiplied by 100. It is **not a success percentage**. Include every scene. A candidate is always a literal path from the bank. No interpolation creates a new candidate.

## Separation

We inspected the schema, manifests, file inventory, reference implementations, publications and development data. We used only the fitting and calibration outcomes in local development. The common manifest gives test counts and source identities. The test summary contains a native outcome and is excluded from our reader.

1. Publish the protocol, [development record](development.json), source, choices to be tested, input hashes and every fitted model digest before running inference on test predictions.
2. Select without any test outcomes. Hash the selected original IDs for each method separately, input order and population. Publish these hashes before reading test labels. Check permutations of the eight Fiber and geometry rules using PCG64 seed 1529857. Report changes, keeping the original order for scoring.
3. After publication, verify all hashes. Check each original prediction against the corresponding label hash and verify ID order. Use all seven recorded quantities, beginning with the total score. Keep per-log sufficient statistics and paired counts. Publish any discrepancy. Do not change methods after looking at the test scores.

## Reference methods

Use the [pinned training implementation](https://github.com/NEBULIS-Lab/D-JEPA/blob/39be59d06eb184a24fabf8bfa97c630e68ece842/src/djepa/driving/learn.py) with its CPU recipe. Use its model selection on the 50 calibration records after fitting on 200. It trains the factor fusion, independent MLP and Transformer relation corrections with seed 20260910. The latter two consume the original 288 inputs including the proposal query, six predicted channels, score, rank and trajectory. The anchor is always the maximum native score in this archive. We do not implement a different momentum selector.

Also rerun the [two relative recipes](https://github.com/NEBULIS-Lab/D-JEPA/blob/39be59d06eb184a24fabf8bfa97c630e68ece842/src/djepa/driving/risk.py) using the authors’ fold, fit, calibrate and refit functions with seed 20260911. This includes the variant with auxiliary simulator subscores. Use all six development logs, snapshots 8, 16 and 32, and refit for the selected epoch. The wrapper stops before the upstream diagnostic replay. Use [their label-free scorer](https://github.com/NEBULIS-Lab/D-JEPA/blob/39be59d06eb184a24fabf8bfa97c630e68ece842/src/djepa/driving/score.py) for all five trained reference methods.

## Fiber methods

The only inputs to the selected [Fiber path representation](../../../experiments/road/paths.py) are the trajectory and native score of each candidate. The 58 features describe score rank and spread, path length and changes, and how close the path is to its alternatives. A support rule computes a weighted average distance from each trajectory to the others, including itself. It weights candidates by softmax of 35 times the native score. Distance is the mean over times of the Euclidean norm of the two projections on the average tangent and normal of the compared pair. This discounts opposite headings.

All three trained Fiber methods use 17,164 parameters per snapshot, identical initializations, inputs, fitting rows, sampling orders, scalar residual loss and pair ranking loss. A [small network](../../../experiments/road/model.py) forecasts a bounded change to the native score. It has a second head predicting 12 coordinates during training.

- **Direct** turns off the auxiliary gradient.
- **Point** predicts a compressed code of twelve score thresholds for that path.
- **Field** predicts a code for nine sets of alternatives, excluding the candidate itself. For each path compare the other proposals with nine hypothetical offsets that ramp up over the four seconds. Final displacements are combinations of −4, 0 and 4 m along the path and −1, 0 and 1 m across it. Soft neighbors use longitudinal scale 2 m, lateral scale 0.5 m and weight proportional to (1 + mean scaled squared distance) to the power −2.5. Pool the twelve threshold indicators of the other recorded outcomes with these weights. The resulting 108 features describe different possible alternatives in the supplied bank. The offsets were never executed or assigned invented grades.

For Point and Field a fixed target encoder projects onto the leading twelve principal components estimated on the fitting partition only. Its outputs are scaled and clipped. There is no target encoder at test time. This is a supervised embedding objective on outcomes, with no explicit future-scene features available. The three methods are refitted on all 250 development examples after exploration by held-out log. Use training seed 420883 first. Repeat the comparison separately for seeds 42 and 3072. For each fit average score corrections at epochs 6, 12 and 24. Report a single epoch-12 Field method too. This comparison matches the proposals, without imposing equal parameter counts or compute on the upstream methods.

Score = native score − 0.030 × support distance + 0.125 × learned correction. Switch from the native choice only for improvement above 0.005 plus numerical tolerance. The **center** control uses the identical rule with zero correction. The three **alone** controls remove the support penalty and the 0.005 margin, retaining the 0.125 multiplier. Ties in the native ranking use the first maximum.

We inspected development errors, varied scoring weights, thresholds and distances, tried pacing and confidence heuristics, and examined alternate input sets. [Development](development.json) includes held-out-log scores and a standalone grid of correction scales, epochs and switch margins. We selected the simpler path input and retained both the strong geometry control and controls without the penalty. These design choices make development results optimistic. The decision rule is frozen for the five new logs.

## Analysis

Use the first Field fit as the focal method. Prioritize differences against native, relational, relative with risk, center, Direct and Point. Also report every pair in the [analysis plan](../../../experiments/road/study.py), including the 12-epoch comparison and raw learned corrections. Keep the three fits distinct. Within each pair report switches, higher and lower scores, ties within 0.000001 on the raw scale, and separate positive and negative contributions.

The primary descriptive number is the mean paired difference over 200 scenes. Show the mean change in each source log, the equally weighted mean across logs, and the five means after omitting each log in turn. Enumerate all 3,125 ordered draws of five whole logs with replacement, weighting scenes equally within the pooled draw. Report the 2.5th and 97.5th percentiles of these means. Only five logs support this calculation. Intervals are descriptive and unadjusted. No significance test, leaderboard claim or capability claim about real vehicles follows from this study.
