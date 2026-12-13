# What was missing from the first plan?

[Ranking the same paths with updated contact predictors](../rollout/README.md) isolates which mistakes better forecasting can correct.

**In 252 of 768 searches, the entire set of 641 paths lacked a solution within 25 moves.** Large rotations accounted for 249 of those searches. In another 129 searches, Fiber proposed a successful path but selected a different one. The two failures call for different fixes.

[Design](design.md) · [Collect paths](../../../experiments/shared/candidates.py) · [Rebuild grades](../../../experiments/shared/candidate_report.py) · [Ledger](outcomes.csv) · [Counts](summary.json) · [Every proposal and native result](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-options.zip)

## If we committed to the first plan

The first three numerical columns below partition 192 searches per row. We held each proposed 25-move sequence fixed and tried it in the simulator, starting from the same reset. Each row uses 64 practice tasks with three fits. The last column is the actual controller on the same tasks. It can change course every five moves.

| Required motion | Chosen path solved | Only discarded paths solved | None solved | Feedback solved by 25 |
| --- | ---: | ---: | ---: | ---: |
| Translate | 187 | 5 | 0 | 190 |
| Large turn | 58 | 43 | 91 | 125 |
| Translate and return | 137 | 52 | 3 | 169 |
| Large turn and return | 5 | 29 | 158 | 43 |
| **All** | **387** | **129** | **252** | **527** |

There were 89,492 successes among 492,288 possible trajectories. The individual paths are closely related. Treating them as independent test cases would greatly exaggerate the evidence.

### The ranking problem

Looking at the first two cost-ranked proposals would reveal at least one success in 410 searches. The corresponding counts are 426 for the top four, 440 for eight, 456 for 16, and 516 for the full set. An evaluator with perfect information could pick with hindsight. A policy acting from images must predict which one will work.

### The generation problem

The first 65 options, including the direct route and geometric guesses, offered at least one success in 227 searches. The next 64 learned proposals added coverage of 115 cases. The first group alone covered 93 that the learned group alone missed. No geometric proposal solved a large turn with return. The learned options solved six such cases before refinement.

Across all groups, successive refinement raised coverage from 342 to 433, 485, 511 and finally 516. That last round added only five new cases. It can also improve the ranking of already solvable tasks. A future design could use some of those final forecasts to check uncertainty or explore a different family of paths.

### What changed with a new image?

When allowed to replan every five commands, Fiber gained 152 attempts and lost 12 against executing its first choice. In **52 cases**, feedback succeeded even though every initial option failed. In 41 cases, an initial candidate worked but the controller with feedback failed. The first decision alone cannot explain the final score.

## Verification

The planning trace uses an unchanged Unified checkpoint. Each real winner matched the complete output of the forward call and the executed prefix of the existing practice log. The simulator replay ran separately. Each file includes all controller requests after reliability blending, the original scores, pre-blend local predictions and the grade for each slot. Final errors use board units and degrees. Slots and best ranks in the CSV start at one. A first hit, first successful slot or rank of zero means there was no success.

```bash
python -m experiments.shared.candidate_report
python tools/artifacts.py fetch unified-options unified-uncertainty
python -m experiments.shared.candidate_report --raw results/shared/candidates
```

The complete simulator and training environment can regenerate all three fits' path sets and compare the grades using the stored practice images. Follow the [practice rebuild](../turn_return/design.md) for the generated images. For example, after downloading `shared-proposals`, run `python -m experiments.shared.candidates verify --seed 0` with the original CPU configuration. Use seeds 42 and 3072 for the other fits. CPU numerical differences can change a rank or a contact. The stored actions are the reference.

This study uses only [development goals](../turn_return/practice.jsonl), all with known 75-move solutions. It has no impact on the sealed studies or their results.
