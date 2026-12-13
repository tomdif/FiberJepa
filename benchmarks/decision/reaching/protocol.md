# Does a PushT selector transfer to reaching?

Freeze the [prior PushT experiment](../protocol.md). Use its original networks, training-time normalization, costs and prediction heads. Change the input to D-JEPA’s two Reacher forecasts. We ask if an ordering learned for one contact task helps choose reaches in another simulator. No new fitting, recalibration or hyperparameter selection.

## Scope and schedule

The [v1 supervision data](https://huggingface.co/datasets/Shuaijun/D-JEPA-Dataset/tree/05f2a0922f6d48345c6b870ff45d39cecd9aa400) give **128 calibration** and **384 fitting** cases. Each includes 63 alternatives, two sets of context, forecast and goal features and recorded outcomes. We inspected the schema, input array sizes, uniqueness and ranges of keys, the upstream code, papers and weight names. We exercised the inference path on synthetic inputs. No Reacher outcomes in this archive were used for the design.

These are upstream development sets. In particular, the 128 calibration cases are a different population from the 128 formal outcomes in the [D-JEPA paper](https://arxiv.org/abs/2609.24749). We report calibration first and fitting separately. All comparisons are descriptive. The task-specific reference has access to Reacher training and calibration. The transferred selectors have seen only PushT. A gain here could justify an independent test.

1. Publish the source, this protocol and the registration hash before predicting on the archive.
2. Recheck the original fitting receipt and every PushT network. Reject duplicated source keys or overlap across the two Reacher populations. Read only inputs, choose literal candidate IDs, and publish digests for all method and fit combinations before opening either outcome file.
3. Recheck all choices, open the recorded success matrix, then produce anonymous counts of paired outcomes. Include all cases and every fit. Retain failures on cases with no successful alternative. Upstream terms apply to the separately distributed materials.

## Identical scores and inputs

The released arrays are half precision. Convert to float32, prepend three context embeddings to each of five future embeddings, and run the original [LeWM criterion](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/jepa.py#L112) and [Temporal-Distance criterion](https://github.com/HKBU-KnowComp/Progress-JEPA/blob/b4c17ca4649c9bf47272fa66c38da7a684f2a020/jepa.py#L357). LeWM uses squared terminal distance. Use the [Reacher default](https://github.com/HKBU-KnowComp/Progress-JEPA/blob/b4c17ca4649c9bf47272fa66c38da7a684f2a020/config/eval/reacher.yaml) for the learned directed distance. The terminal weight is 0.3, the sequence mean weight 0.7. Load all six distance-head tensors and all 34 adapter tensors strictly from the [full Reacher release](https://huggingface.co/Shuaijun/D-JEPA/tree/be170e07d9de744e20b54cb6512c9d54cec44939/reacher-world-model-full). The cached task requires no backbone inference.

Use [D-JEPA’s feature-level implementation](https://github.com/NEBULIS-Lab/D-JEPA/blob/39be59d06eb184a24fabf8bfa97c630e68ece842/src/djepa/models/reacher_world_model.py#L130). Rank within each bank with ID tiebreaks. Capture the actual 386 numbers entering its relation module. Check for bitwise equality with the terminal input to Fiber. These are two layer-normalized differences from the goal plus two ranks scaled to [0,1]. This is a reconstruction with the published task defaults. The [release limitations](https://github.com/NEBULIS-Lab/D-JEPA/blob/39be59d06eb184a24fabf8bfa97c630e68ece842/docs/REPRODUCING.md#L68) prevent identifying this procedure with the native formal rollout.

| Choice | Operation |
| --- | --- |
| `lewm`, `temporal` | Minimum original score from one model |
| `base40` | Rank average with 40% LeWM, 60% temporal |
| `reacher_relation` | Reacher-trained relation head and its threshold with the prescribed rounding. Select by the gated ranking. The separate temporal transport diagnostic cannot choose the action. |
| `base42`, `push_relation` | Original PushT blend of 42% and 58%, with and without the original PushT relation head and gate |
| `terminal_direct`, `terminal_region` | PushT-only Fiber fits applied to the shared 386 inputs |
| `trajectory_direct`, `trajectory_region` | Same, adding both forecast sequences and goals via the original [feature transform](../../../experiments/decision/signals.py) |

A direct network learned a success score. A region network additionally predicted success rates among neighboring forecasts. Commands are absent from this cache, so neither the commands-only method nor the combined method applies. For learned Fiber selectors, resolve any exact tie by the smallest ID. Report ID changes under a fixed candidate permutation (PCG64 seed 46203927). The original order determines the result.

## Analysis

Use seed 11817 first, followed by the original 42 and 3072 fits. Focus on `terminal_region` against the simple PushT blend, both relation gates and `terminal_direct`. Report counts for every selector, gains, losses and two-sided 95% percentile intervals for [ten specified pairs](../../../experiments/reaching/choose.py). Draw 50,000 bootstrap resamples within each split using entire banks and PCG64 seed 9647331. Intervals treat the supplied distinct source keys as units. They assume those units are independent and condition on the cached features, preselected alternatives and fixed training fits. They do not account for selecting a comparator after inspection. Do not pool seeds, call calibration a formal test, claim an official score, or use the outcomes for further adjustments in this study.
