# Can a grip estimate survive a change of path?

**Most of the predictive value transferred to a different starting puzzle at the same grip.** At nine steps, visual memory from the actual push gave a mean pose error of 2.02. With another start at the same grip, it was 2.12. With no memory it was 4.19. At a different grip the other start's memory gave 5.90, worse than forgetting.

[Swap design](protocol.md) · [Group means](groups.csv) · [All effects](summary.json) · [Every forecast error](../../artifacts/slip-swap.json) · [Earlier probe](../forecast.md) · [Implementation](../../../experiments/slip/swap.py)

The robot has seen twelve transitions. Freeze the current image-derived state, velocity estimate and the next nine commands. Give the predictor a 16-number memory from a completed prefix. Substitute another path, a different starting puzzle or a trajectory at a different grip. Every other input stays fixed. We applied the same substitutions to visual memory and four alternative supervision schemes. The starting puzzles share their outline and camera within a group.

## Nine-step pose error

Lower is better. The error combines center distance and 24.5 times the absolute angle error in radians in a Euclidean norm. A wrong grip averages the other four coefficients. Another path uses the same reset but a different command sequence. Another start also changes the reset.

| Training | Own history | Own path, wrong grip | Another path, same grip | Another start, same grip | Another start, wrong grip | Zero |
|---|---:|---:|---:|---:|---:|---:|
| Visual | 2.018 | 5.893 | 2.057 | 2.119 | 5.897 | 4.186 |
| Normal impulse | 2.023 | 5.902 | 2.064 | 2.121 | 5.911 | 4.172 |
| Normal and tangential impulses | 2.004 | 5.928 | 2.040 | 2.086 | 5.932 | 4.155 |
| Same impulses without extra embedding loss | 1.998 | 5.937 | 2.032 | 2.068 | 5.936 | 4.138 |
| Coefficient label | 2.038 | 5.924 | 2.070 | 2.076 | 5.926 | 4.151 |

For the same sequence, changing the history’s grip increased error by 3.87 [3.48, 4.27] for visual and 3.92 [3.53, 4.32] for shear training. With a different starting puzzle the increases were 3.78 [3.39, 4.18] and 3.85 [3.46, 4.24]. In **all 64 groups**, matching grip reduced mean error in all four comparisons. Intervals are adjusted to 98.75% over four contrasts. Even one step ahead the corresponding visual errors were 0.61 with the original history, 0.67 with another start at the correct grip and 1.73 with another start at the wrong grip.

The [earlier error table](../forecast.md) averages forecasts after 4, 8 and 12 actions. This one always measures after 12. A fourth decimal of agreement should not be expected between processor builds. Our first visual group on CPU differed from the CUDA run by a mean absolute 0.0000054 in the error metric.

## Interpretation

A wrong memory can make a forecast substantially worse. Discarding a previous estimate when the robot sees contrary motion is therefore important to test. These substitutions reveal transferable information in recorded observations, without telling us how much additional grip supervision is worth in control.

These 14,745,600 forecasts are **61,440 trajectories × 16 interventions × 15 fits**, with two measurements along each forecast. They span 1,536 starting puzzles in the same 64 previously studied forecast groups. The 16 interventions include five donor grips across each of three assignments, plus zero. Group bootstraps keep linked starts, paths, donors and fits together. The results do not establish transfer across cameras, unknown geometries, support friction, arbitrary materials or physical robots.

## Reproduction

```bash
python -m experiments.slip.swap_report
python tools/artifacts.py fetch slip-swap
python -m experiments.slip.swap_report --folder results/slip/swap
```

To regenerate errors, use the [practice inputs](../design.md) with `slip-fits` and `slip-repeats`. Run `python -m experiments.slip.swap --out runs/swap` on a CUDA machine. Each archive array has axes group, grip, start, path, history condition and horizon. The 16 conditions follow [the donor map](../../../experiments/slip/swap.py). The analysis table uses zero-based indices into the five listed [grips](../design.md).
