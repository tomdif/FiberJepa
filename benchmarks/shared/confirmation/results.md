# Which changes help the shared model?

**Shared solved 6,075 of 6,144 later PushT attempts (98.88%), up from 4,057 (66.03%) for its predecessor.** Predicting how the contact changes the scene and proposing targeted routes both helped on new constructed goals. Enforcing an exact command sum and adding two explicit prediction losses had inconclusive effects in the corresponding comparisons. Five of eight questions met the registered criterion.

[Protocol](protocol.md) · [Registration before scoring](https://github.com/tomdif/FiberJepa/tree/37c1543/benchmarks/shared/confirmation) · [Data and controls](README.md) · [Episode ledger](outcomes.csv) · [All results and uncertainty](summary.json) · [164,352 action sequences and replay receipts](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-confirmation.zip) · [Checksums](../../artifacts/shared-confirmation.json) · [Unified on these same episodes](../transfer/short.md)

## What was measured?

Each of 5,376 start and goal pairs ran under ten policies and three training fits. A reference policy ran on the 1,024 generated pushes only. The released Shared fit uses a single checkpoint across all four tasks. Each policy gets a fresh image every five commands, starts without an action history, and has 50 commands to reach the goal. A trial succeeds on the first physical step that meets the native test. The original record and a fresh replay agreed for every trial. There are multiple attempts per case.

| Group | Trials per policy | Earlier paths | Shared | Shared by 25 |
| --- | ---: | ---: | ---: | ---: |
| Four reserved panels | 768 | 747 | 763 | 758 |
| Later PushT | 6,144 | 4,057 | 6,075 | 6,043 |
| Generated PushT | 3,072 | 667 | 3,002 | 2,982 |
| Reacher | 3,072 | 2,784 | 3,034 | 2,628 |
| Cube | 3,072 | 3,050 | 3,071 | 3,071 |

The small panels reserved before training showed an estimated 2.08 percentage point gain. Their adjusted interval includes zero. The later PushT sample is larger and contains repeated starting arrangements. Among its 320 episodes in 23 families outside both training and development, Shared solved 945 of 960 attempts and the earlier model solved 671. This subset is descriptive. [How reset exposure was measured](../families.md).

The 1,024 Cube draws include [35 source episodes previously used in a pickup study](cube-history.json). The primary analysis retained all cases as specified. On the 989 without that overlap, Shared solved **2,966 of 2,967**, including all 1,488 attempts starting low and ending high. [Sensitivity analysis](cube-sensitivity.json).

## Eight paired questions

Each row compares Shared against the named alternative at command 50. Positive differences favor Shared. Gains and losses count individual discordant trials. The interval resamples cases or reset families with fits paired, conditional on the three fixed fits. It covers 99.375% per comparison under the [100,000-draw bootstrap](protocol.md#eight-primary-contrasts), adjusted for eight tests. All differences are percentage points.

| Group | Alternative | Gains | Losses | Difference | Adjusted interval |
| --- | --- | ---: | ---: | ---: | ---: |
| Four reserved panels | Earlier paths | 21 | 5 | +2.08 | −0.51 to +5.29 |
| Later PushT | Earlier paths | 2,038 | 20 | **+32.85** | +28.74 to +36.98 |
| Generated pushes | INTACT E5 Direct | 2,801 | 2 | **+91.11** | +89.45 to +92.71 |
| Generated pushes | Remove local motion from scoring | 2,472 | 1 | **+80.44** | +78.09 to +82.71 |
| Generated pushes | Smooth alternatives | 399 | 42 | **+11.62** | +9.77 to +13.44 |
| Generated pushes | Clip without exact projection | 42 | 44 | −0.07 | −0.88 to +0.78 |
| Later PushT | Remove both explicit prediction losses | 24 | 26 | −0.03 | −0.36 to +0.29 |
| Extreme Reacher goals | Disable late corrections | 319 | 0 | **+20.77** | +16.47 to +25.26 |

**What drove the improvement?** For 768 return attempts, Shared solved 746. Smooth alternatives solved 381. With the local motion score removed the tally was zero. A fingertip that ends near its starting point may still have to rotate or translate the block. Ranking which path makes that happen matters. By contrast, clipping can leave many near-equal sums intact, and action prediction still trains a model after the extra losses are removed. These comparisons set limits on the claims we can make about the fiber constraint and the training objective. A small observed difference does not establish equivalence.

**How strong is the reference result?** On generated pushes, [INTACT E5 Direct](../peer.md) solved 203 of 3,072. It used its PushT head, a different training set and a different amount of computation. All requests were in bounds, with peak absolute value 0.8541. Return and avoidance are deliberately constructed motions. This is a local simulation comparison. [Public draws](../familiar.md) test a different distribution.

### Does Direct need a longer execution interval?

We [repeated all 3,072 E5 attempts](direct.md) using the released 25-command schedule. The full block before replanning solved 161 (5.24%). The five-command interval solved 203 (6.61%). All **15,360** initial issued commands matched exactly. The normal interval regained 60 solves and lost 102. The maximum absolute request remained 0.8541. This check does not explain the low scores through feedback frequency alone.

| Goal | Trials | Five moves per image | 25 moves per image |
| --- | ---: | ---: | ---: |
| Translate | 768 | 36 | 38 |
| Rotate | 768 | 52 | 40 |
| Return | 768 | 0 | 0 |
| Avoid | 768 | 115 | 83 |
| Total by 50 | 3,072 | 203 | 161 |
| Total by 25 | 3,072 | 10 | 6 |

[Every first hit and initial difference](direct.csv) · [By training fit](direct.json) · [Additional commands and replay receipts](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-direct.zip) · [SHA-256](../../artifacts/shared-direct.json)

The original eight comparisons are unchanged. The initial images differ sharply from continuation frames in a recorded demonstration. With its normal interval on [public PushT continuations](../peer.md), this actor solved 774 of 900. We have no basis to interpret the gap on the constructed scenes as a general performance ratio between architectures.

## Differences before the late correction

Both Shared and `no_late` produced identical first blocks on all 16,128 pairs. A [post hoc check](prefix.json) found 5,572 pairs with some command difference before the correction could start at move 36. All occurred in Reacher or Cube, after an observation update. Eleven exceeded 0.01 on any command coordinate. The maximum was 0.034. Twenty-two pairs differed on first-hit time through 35. Two changed success status by 35, one in each direction. No early difference occurred in PushT or TwoRoom. [Every comparison](prefix.csv).

In the extreme Reacher subset, both solved 1,132 of 1,536 by 35. One win and one loss canceled. By 50, Shared solved 1,498 and the control solved 1,179. The late comparison above includes the observed early differences. A simulator replay verifies a command sequence. It does not guarantee identical intermediate images across independent collection runs.

### When the first eight observations are shared

We [fixed this repeat in advance](paired.md). For each of 6,528 paired starts, both policies received the same images through decision 35 and computed their commands independently. Every executed command and early hit matched through 35. The first command difference was at 36. The simulator independently rendered 21,600 follow-up image pairs. Of these, 19,371 differed, by at most **one** level per color channel.

| Panel | Pairs | Both by 35 | Shared by 50 | Without late corrections by 50 |
| --- | ---: | ---: | ---: | ---: |
| Reserve Reacher | 192 | 187 | 192 | 191 |
| Reserve Cube | 192 | 192 | 192 | 192 |
| Random elbow | 1,536 | 1,513 | 1,536 | 1,521 |
| Extreme elbow | 1,536 | 1,132 | 1,498 | 1,179 |
| Random Cube | 1,536 | 1,535 | 1,535 | 1,535 |
| Lifting Cube | 1,536 | 1,536 | 1,536 | 1,536 |
| Total | 6,528 | 6,095 | 6,489 | 6,154 |

The late correction recovered 335 solves with no losses, including 319 on extreme elbow goals. The final counts match the original, even though individual hit times sometimes changed. This isolates the value of the correction on these cases. The renderer check cannot diagnose every difference in the earlier collection.

[Paired records](paired.csv) · [Summary](paired.json) · [All 13,056 attempts with replay receipts](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-paired.zip) · [SHA-256](../../artifacts/shared-paired.json)

## Reproduction

Run the first three commands in a checkout to check the compact ledgers. The remaining commands check all recorded controls and the supplementary Direct comparison. For live simulator replay see the [setup and commands](README.md#reproducibility).

```bash
python -m experiments.shared.confirm_report
python -m experiments.shared.exposure --results
python -m experiments.shared.prefix_audit
python -m experiments.shared.paired_frames_report
python tools/artifacts.py fetch shared-confirmation shared-direct shared-paired
python -m experiments.shared.paired_frames_report --raw results/shared/paired
python -m experiments.shared.confirm_report --raw results/shared/confirmation
python -m experiments.shared.prefix_audit --raw results/shared/confirmation
python -m experiments.shared.short_direct_report --raw results/shared
```

Use `CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m experiments.shared.short_direct verify` in the simulator environment to replay Direct. Replace `verify` with `run --dest scratch/direct-repeat` for a new collection.
