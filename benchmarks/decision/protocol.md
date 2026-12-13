# Can Fiber improve decisions on D-JEPA’s own PushT options?

The [D-JEPA release](https://github.com/NEBULIS-Lab/D-JEPA/tree/39be59d06eb184a24fabf8bfa97c630e68ece842) supplies multiple action sequences for each start, each with frozen world-model forecasts and a recorded physical outcome. We ask two questions. Can Fiber select a better plan than the released relational model with the same inputs? Does teaching it how neighboring futures turn out improve on direct outcome prediction?

This is a **cached, single-decision comparison**. The selected sequence contains 25 commands. We generate no new action, change no simulator parameter and receive no feedback within the action sequence. This task has a different design from the [25-command transfer test](../tempo/protocol.md) and [five-command replanning](../paarbench/branch/practice.json).

[Study code](../../experiments/decision/study.py) · [Inputs](../../experiments/decision/signals.py) · [Training](../../experiments/decision/fit.py) · [Analysis](../../experiments/decision/analysis.py) · [Development results](development.json)

## Source and prior knowledge

Use the public [supervision archive](https://huggingface.co/datasets/Shuaijun/D-JEPA-Dataset/tree/05f2a0922f6d48345c6b870ff45d39cecd9aa400) and [relational profile](https://huggingface.co/Shuaijun/D-JEPA/tree/be170e07d9de744e20b54cb6512c9d54cec44939/pusht-relational). We read the paper, including the authors' published results, and study documentation. We inspected the array layout and source identifiers of the 256-case confirmation population for compatibility and separation. No local decisions on these starts or inspection of their individual labels preceded registration.

Use the original 448 fitting starts with 63 selectable plans each. The 64 calibration starts are the authors’ relational calibration split. We use them for reporting only. They helped set the released reference threshold. All 256 confirmation starts have separate start and episode identities from the 512 fitting and calibration starts. Only the recorded success of the chosen candidate counts. No reference, oracle or newly synthesized candidate may compete. The [source protocol](https://github.com/NEBULIS-Lab/D-JEPA/blob/39be59d06eb184a24fabf8bfa97c630e68ece842/docs/PROTOCOLS.md) describes these populations.

We tried eight-fold prediction within the 448 fitting cases during development. Every case had at least one good and one bad option. Simple rank fusion selected a hit on 391 cases. The direct and neighborhood selectors on terminal features alone selected 424 and 425. A command-only model selected 432, and both versions with the richest information selected 438. We tested multiple definitions of a typical path. This motivated the extra control using average distance to 32 nearby paths. These observations and the [generator](https://github.com/NEBULIS-Lab/D-JEPA/blob/39be59d06eb184a24fabf8bfa97c630e68ece842/docs/CANDIDATE_GENERATION.md) give reasons to expect a shortcut. Many options are related to a demonstrated sequence. The reference is excluded, but the set itself still carries information.

## What each selector can use

| Name | Available inputs or decision rule |
|---|---|
| `lewm` and `tdjepa` | Lowest recorded cost of one of the two world models |
| `base` | Lowest recorded combined rank score |
| `d_jepa` | Author’s relational checkpoint, gate, identifier tiebreak and batch size 16 through the released inference function |
| `terminal` | The same 386 feature values that feed the reference, including two 192-dimensional normalized goal differences and two cost ranks |
| `trajectory` | Terminal inputs and both models’ five-step latent trajectories and goal embeddings |
| `commands` | Terminal inputs plus the 25 two-dimensional commands |
| `full` | Trajectory inputs and commands |
| `bare` | Commands alone, including how they compare to the rest of the set |
| `median` and `neighbors` | Nearest to the component-wise median sequence or lowest mean Euclidean distance to the nearest 32 sequences including itself |

The five learned variants pool features such as similarity to a group of well-rated candidates and the ranks of nearby predicted outcomes. The two primary models get only the terminal inputs. They derive the fusion score from the two ranks with the published mixing weight 0.42. They do not receive candidate IDs, list positions, the reference action, simulator states, physical outcomes, initial pixels or any earlier predicted frames. IDs are used to recover the chosen action and to respect the original method’s tiebreak. Check the effect of a fixed candidate permutation on each learned selector and report any changes. A tied maximum in our learned logits invalidates a choice and requires disclosure before continuing.

## What we train

Both versions map the same features to 36 hidden values per option and predict its chance of success. The direct objective combines binary cross entropy with a penalty on the probability assigned to unsuccessful choices. The `region` objective also asks for the local success rate of other plans in each of 36 neighborhoods. These are three similarity matrices, three temperatures and four ways to weight promising alternatives. Each target excludes the option itself. Only fitting outcomes are used. This is a **supervised selector on frozen JEPA predictions**. Its neighbors are alternative complete sequences. They cannot tell us directly how well the robot would recover during execution.

Fix 450 updates with batches of 24 whole starts. The two objectives share initialization, sampler, network size, optimizer, learning-rate schedule and inference. The `bare` version uses only the direct objective. Fit seeds 11817, 42 and 3072. Use **11817** for the primary decision, as in the development checks. The other two are sensitivities. Do not pool their outcomes as new starts or select the best run. Hash all 27 sets of tensors before evaluating either reserved split.

## Decisions before opening confirmation outcomes

1. Publish this protocol, code, [development counts](development.json), external digests and all fit hashes before scoring. Keep external files and derived model weights local. They have separate release terms.
2. Save immutable prediction receipts with hashes of all chosen IDs before opening confirmation labels. Score every original option set, including failures. The 64 calibration outcomes cannot change choices, fits or analysis.
3. Compute **terminal region minus D-JEPA** and **terminal region minus terminal direct** on the 256 independent episodes, in percentage points. Resample complete episode rows jointly with replacement, using 100,000 PCG64 draws, seed 85977403. Use two-sided 97.5% percentile intervals (Bonferroni across two contrasts). Support a gain on a contrast only when its lower endpoint exceeds zero.
4. For a clear result on both questions require both lower endpoints above zero and a gain of at least **three percentage points** over the external reference. This threshold is our practical criterion for this study. A change of eight net successes on 256 cases clears that margin. A narrow comparison cannot demonstrate equivalence.
5. Report every score, paired gains and losses, 95% intervals, two-sided exact paired binomial tests, the other fits, calibration scores and the twelve secondary contrasts defined in [the study](../../experiments/decision/study.py). These other comparisons are descriptive. Include all command-only controls even if they beat our predictors.

Published counts will pool identical patterns of successes across methods, with no links to original examples. This preserves all paired statistics. The intervals are conditional on this source population, fitted models, proposal construction and recorded execution outcomes. They do not measure general robot competence, closed-loop performance or differences in training and inference cost.
