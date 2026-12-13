# Does an early switch preserve time for difficult moves?

The exploratory [six-rule comparison](../extensions/README.md) found that the Rare controller reached 15,231 of 15,360 attempts by 30, compared with 15,125 for Spin. That data helped us select the rule and endpoint. The question for this new test is whether the increase carries to new starts under the same protocol. **The sole primary endpoint is Rare minus Spin at 30 commands.**

## Before evaluation

Publish this protocol, the generator, draw, analysis and file digests before any attempt. Use the first eligible draw from 706100868 onward. Draw 160 random outline and camera pairs using the [replication generator](../../../experiments/replication/design.py). Reject overlap in exact outline, camera, planning seed or five-coordinate starting or goal pose with the prior transfer lists from `corner_panel.prior`, both corner panels, the six-rule study and the visual-grip pilot. The [selection code](../../../experiments/tempo/clock_panel.py) checks exact values. Exclusion does not ensure visually dissimilar shapes or eliminate every possible overlap with model training. No controller, threshold or fit selection is allowed after registration.

Every rule uses each new pair with 40 starts and each of three existing model fits (0, 42 and 3072). There are 6,400 distinct starts, 19,200 attempts per rule and 57,600 total. All three rules are unchanged from the previous panel. No model training is involved.

## What the robot can use

A controller receives only current and target RGB images and can remember its issued actions. It calibrates the board from visible edges. All rules have two rounds of 192 fourteen-step candidates at every move. They execute only the first command and replan. All attempts run for 40 bounded commands, with independent physical replay of each saved trajectory. Count success at the end of the first run of ten consecutive post-command poses within 20 board units and 20 degrees of the target. Grade by 25, 30 and 40 commands on the same rollout. Count every start and every fit.

- **Strict** keeps Tempo's original objective through command 25. Its continuation lets the horizon grow again.
- **Spin** protects a pending hold, changes braking based on rotation and allows a second deadline if the object appears far from the goal after move 16. It must agree with Strict through the first 16 commands.
- **Rare** uses the same Spin policy, with permission to aim five moves later, even before move 16, if the estimated chance of a timely entry drops below 0.002.

## Decision rule

Subtract paired binary outcomes. Average over all 40 starts and three fixed fits inside each pair. Resample the 160 joint shape and camera draws with replacement 100,000 times using PCG64 seed 1049351040. Report the percentile 95% interval for the mean difference. The primary result supports a gain if its lower limit exceeds zero. The exact two-sided sign test among non-tied pairs is descriptive. Compare all three rules by 25, 30 and 40 and give numerical success rates, intervals, win and loss counts and timing of failures. Every other interval is descriptive, unadjusted and conditional on the generator and fixed fits. An observed tie is insufficient to establish equivalence. A sample proportion above 99% alone cannot guarantee that rate for future starts.

The runner may resume a technical interruption with the unchanged design after checking saved outputs. Disclose any inconsistency and resolve it before analysis. No interim outcome checks.

```bash
python -m experiments.tempo.clock_panel verify
python -m experiments.tempo.clock_panel run
python -m experiments.tempo.clock_panel replay
```
