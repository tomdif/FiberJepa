# What helped the visual controller push smaller objects?

**The short T and L went from 97 to 2,110 successes in 3,072 attempts by command 25.** Most of the gain came from training on varied bodies. Replacing two visual features so the model could distinguish which way a corner faced added another 260 successes. The model still struggled most when it needed to turn the short T and bring the pusher back.

[Plan](protocol.md) · [Frozen runs](lock.json) · [All 125,952 outcomes](outcomes.csv) · [56 paired comparisons and full breakdown](summary.json) · [Replay files](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-silhouettes.zip) · [Checksums](../../artifacts/unified-silhouettes.json) · [Training](README.md#extra-experience-and-controls)

This is the **visual control study**. The [multimodal checkpoint](../../multimodal/README.md) has a different architecture and training set. Each visual fit uses one 3,588,993-parameter checkpoint for five skills and the same 641 forecasts per decision. We changed only the angle convention and the training and inputs of the local interaction predictor. No shape label enters the policy.

## Which change mattered?

Each row uses the same 512 short T goals and 512 L goals with three fixed training seeds. The camera updates every five commands. Differences are measured against the previous row and expressed in percentage points. Intervals adjust for all 56 registered comparisons.

| Model | Solved by 25 | Rate | Change | Adjusted interval |
| --- | ---: | ---: | ---: | ---: |
| Unified v2 | 97 | 3.16% | | |
| Correct visual orientation | 242 | 7.88% | +4.72 | +3.03 to +6.51 |
| Continue on familiar examples | 234 | 7.62% | −0.26 | −2.05 to +1.53 |
| Substitute varied practice pushes | 1,850 | 60.22% | +52.60 | +49.15 to +55.99 |
| Also use directional object features | 2,110 | 68.68% | +8.46 | +5.53 to +11.50 |

In the final comparison the directional features won 507 attempts and lost 247, for net gains of 68, 98 and 94 across fits. On mirrored L goals they added 6.90 points [2.86, 11.00]. Compared directly with v2, the full set of changes gained 65.53 points [62.11, 68.95] on the two smaller bodies. It rescued 2,027 attempts and lost 14.

The [65,536 practice trajectories](experience.md) include related shapes. Their actions, resets and body dimensions also vary. The comparison measures this whole change in experience. The new tasks have fresh starts and goals within a familiar family of shapes. It remains possible to fail on an unfamiliar outline, an uncalibrated camera, occlusion or a different contact surface.

## Camera, deadline and other skills

Each cell gives solves for v2 → the final model. Both deadlines use the same trajectories. A second view and a reflection reuse tasks and should not increase the count of independent physical cases.

| Task | Attempts per model and interval | 5 moves per view, by 25 | 5 moves per view, by 90 | 10 moves per view, by 25 | 10 moves per view, by 90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard T | 3,072 | 2,930 → 2,935 | 3,054 → 3,060 | 2,735 → 2,795 | 3,018 → 3,033 |
| Short T | 1,536 | 37 → 901 | 74 → 1,394 | 36 → 733 | 65 → 1,240 |
| L | 1,536 | 60 → 1,209 | 100 → 1,498 | 55 → 1,040 | 80 → 1,409 |
| Short T and L | 3,072 | 97 → 2,110 | 174 → 2,892 | 91 → 1,773 | 145 → 2,649 |
| Mirrored L | 1,536 | 78 → 1,171 | 117 → 1,481 | 51 → 971 | 86 → 1,370 |
| Changed camera, standard T | 3,072 | 2,931 → 2,924 | 3,054 → 3,054 | 2,689 → 2,756 | 3,011 → 3,029 |
| Changed camera, short T and L | 3,072 | 83 → 2,016 | 169 → 2,880 | 79 → 1,671 | 136 → 2,601 |

On the native T with five moves per view the estimated change at 25 was +0.16 [−1.27, +1.63]. The result is inconclusive. The final controller lost 2.47 points on the reflected L relative to its native view at that deadline. A reflection changes both the image and how requested commands map to the table. We cannot attribute that difference to the visual features alone.

On **turn and return** goals with five moves per view the final controller solved 100 of 384 short T attempts at 25, compared with 220 on L and 191 on mirrored L. By command 90 these counts rose to 328, 362 and 356. With ten moves per view it solved only 68 short T attempts by 25. A larger budget helps but does not eliminate the difficulty.

For each of the four other skills, **every paired success indicator agreed** between v2 and the final model at its registered deadline. There were 1,536 attempts per cell. Both models solved all TwoRoom, FourRoom and Cube attempts by 90, 210 and 50 respectively. On Reacher by 50 both solved 1,519 with five moves per view and 1,339 with ten. The adjusted upper bound on the chance of any lost success among the three fits of a case was 1.50% for each skill and interval. All eight comparisons met the two-point preservation criterion. This does not imply identical paths.

## Reproduce

Each of the 204 result files includes a replay check from fresh resets. There are 4,096 distinct physical cases across the five skills. The paired analysis draws 100,000 stratified bootstrap samples, keeping all fits of each case together. It conditions on the three fits. See the [plan](protocol.md#inference-and-verification) for strata and intervals.

The first two commands use only the repository. The final two verify the ledger and recompute the same comparisons against the complete replay archive.

```bash
python -m experiments.shared.silhouette_lock verify
python -m experiments.shared.silhouette_report
python tools/artifacts.py fetch unified-silhouettes
python -m experiments.shared.silhouette_report --raw results/shared/silhouettes
```
