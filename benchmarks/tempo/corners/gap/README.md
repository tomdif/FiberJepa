# Does the finger open enough room on its own?

We isolated the hand-written recovery rule. It saw the current RGB image and the goal. When it handed control to the planner we sent a zero command. It could try again. A full gap means at least 30 board units along either wall, the diameter of the finger. We measured that gap from the physical outline **after** each move. This is a diagnostic on already studied corner starts. It does not grade the ten-move hold.

[Rule changes](../../../../experiments/tempo/gap_probe.py) · [All 40,960 attempts](cases.csv) · [Totals by pair](summary.json) · [Contents](../../../artifacts/tempo-gap.json) · [Download paths](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-gap.zip)

**When to give control back matters.** The published Sweep rule (`clear`) opened a full gap at least once on 561 of 2,560 starts. It reached the smaller 26.29-unit mark on 2,433. Its first inactive move preceded full clearance or came on a path with no full clearance on 2,001 starts. A live planner can keep pushing at that point. Here it is deliberately silent.

The smaller mark corresponds to the rule's 11.5-pixel release threshold at nominal scale, rounded here for display. It uses actual geometry and need not match the image estimate. Other triggers such as angle and time can end a maneuver. The `catch` variant waits for a slightly wider opening before going behind the tip and reverses the lateral component of the pry. It opened a full gap by 60 on 1,213 starts, gaining 733 and losing 81 against `clear`. It helped on 58 of 64 pairs and hurt on three. This motivates a separate test of the complete controller.

## Starts with a full gap

Each column up to move 60 counts starts that crossed the threshold at least once. The last column checks the final position only. Wins and losses pair the starts with `clear` at move 60.

| Rule | By 16 | By 25 | By 40 | By 60 | Won / lost | Smaller mark by 60 | Full gap at 60 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clear | 176 | 347 | 498 | 561 | 0 / 0 | 2433 | 559 |
| nine | 58 | 196 | 375 | 486 | 149 / 224 | 2486 | 485 |
| ten | 15 | 58 | 134 | 180 | 56 / 437 | 2446 | 178 |
| eleven | 10 | 106 | 464 | 742 | 368 / 187 | 2380 | 741 |
| twelve | 1 | 15 | 98 | 151 | 84 / 494 | 1710 | 151 |
| faster | 29 | 82 | 150 | 191 | 77 / 447 | 2452 | 189 |
| slower | 20 | 75 | 151 | 192 | 74 / 443 | 2454 | 190 |
| pulse | 25 | 76 | 141 | 194 | 83 / 450 | 2451 | 192 |
| pull | 262 | 684 | 981 | 1057 | 630 / 134 | 2335 | 1057 |
| out | 248 | 672 | 961 | 1027 | 713 / 247 | 1980 | 1024 |
| catch | 160 | 639 | 1079 | 1213 | 733 / 81 | 2469 | 1213 |
| press | 64 | 521 | 1045 | 1179 | 981 / 363 | 2467 | 1179 |
| far | 38 | 360 | 765 | 854 | 696 / 403 | 2444 | 854 |
| lean | 15 | 66 | 127 | 178 | 84 / 467 | 2409 | 177 |
| even | 36 | 150 | 371 | 693 | 537 / 405 | 1789 | 691 |
| late | 23 | 89 | 314 | 680 | 560 / 441 | 1674 | 678 |

The first four alternatives vary the opening that triggers the change from sliding to prying. The next three adjust sliding speed or pulse it. `pull` and `out` change the lateral component during the pry. `catch`, `press` and `far` change both switching threshold and pressure. The last three vary the slide contact position or face preference. The fixture reuses all 64 pairs and 40 starts per pair from the [completed test](../README.md). The rule has no learned seed to repeat. Its other inputs come from one frozen visual pipeline. Simultaneous processing can also produce small numerical differences from the full planner.

## Check the records

The first command checks the compact table. Add the next two to verify hashes and recompute all clearances. The last command on CUDA replays the bounded commands from reset and checks every physical state. The [simulation setup](../../../../docs/push-t-pro.md#2-prepare-a-linux-environment) applies. Without `--verify-only`, select a fresh `--directory` to run the image policy again.

```bash
python -m experiments.tempo.gap_report
python tools/artifacts.py fetch tempo-gap tempo-models contour-models
python -m experiments.tempo.gap_report --root results
python -m experiments.tempo.gap_probe --verify-only
```

Event indices start at one. A −1 marks no event. `slide` and `pry` are the first commands issued in phases two and four. `active` counts all nonzero policy phases. `handoff` records the first inactive command immediately after an active one. `at_end` is the last physical gap indicator. See the [audit](../../../../experiments/tempo/gap_report.py).
