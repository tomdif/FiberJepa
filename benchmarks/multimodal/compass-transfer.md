# Can the three coordinates transfer?

The [sign flip](parity.md) was motivated by seeing earlier failures. Here we freeze it and use previously unused recordings, new starts and a second test with sixteen possible headings. The trained model and transformations remain exactly the same. The four isolated word effects have direct supervision in training. No unseen vocabulary is claimed.

## Before looking at these cases

Use 92 untested recordings per word, following the 256 taken by the [quarter-turn study](turn.md) from the Speech Commands development partition in speaker-balanced order. Verify no repeated file between the two selection sets. Speakers may repeat. These are new to this analysis, although ordinary development scores included the partition. Keep the first seed as primary, the two other seeds as repeats, and the parent as a comparison. Record uncertainty over 92 groups with 20,000 paired samples.

**Door replication.** Use 92 new starts excluding all earlier layouts and both door positions per start. Keep all eight shuffled motor programs. The primary contrast is a quarter-turn rotation in the inferred diagonal frame with the extra sign change versus the identical frame and rotation without that change. The contrasts use the three-seed mean and paired starts. Report the fixed motor plane before and after adding the flip, the behavior with reversed orientation, the continuous rotation of the numerical output, the nearest-center command replacement and the untouched network given the actual target instruction. No selection by seed or angle. A half turn should be invariant to the new operation.

**Between directions.** Use the same recordings but a fresh room with space for a circle around each of 92 starts. Test sixteen straight programs with eight commands each and a nominal length of 40 pixels. Shuffle candidates. Run each program in the native simulator. Use an 8-pixel success radius. These are open-space tests and need no door reasoning. For each recording test all sixteen turns, including identity. Label the twelve angles between 90° multiples separately. Each start has 48 such queries. Report endpoint success, the angular error of the predicted intent before choosing a program, and the effect of replacing the candidate predictions with exact recorded endpoints as a diagnostic. Directly rotating the original motion prediction is a strong baseline.

For angle θ rotate the first two coordinates in the fixed inferred frame in the usual way. Replace the remaining centered coordinate r by r cos(2θ). This interpolates the four tested signs. It is a hypothesis based on the discrete transformation. It need not preserve length away from multiples of 90°, and successive fractional turns need not compose. Compare with holding r fixed and with snapping the requested turn to a multiple of 90°. Also compare against a closed-set lookup of the closest spoken effect in the four written centers followed by ordinary numerical rotation of the inferred cardinal direction. This lookup uses the known word-to-direction correspondence.

Repeat the circle test using the actual written word and using a motor-conditioned eight-step state forecast as sources. Assess the same hidden edit applied directly to motor forecasts with their response branch and plan preserved. Report separately whether a direction generalizes to motors and whether it generalizes to new linguistic forms. The motor test supplies an original action in its own coordinates. The new target program is hidden from every policy until comparing candidate scores. This is a benchmark for geometric control, not a recommendation for hardware use.

The first simulation-only dry run sampled some starts too close to the outer border for a full 40-pixel movement. It failed the one-target-per-program check before encoding any command. We placed the center 51 pixels from the central wall, aligned it with the doorway, and required all 8 steps of every open-space trajectory to equal free motion within 0.0001 pixels. No decisions were measured before this correction. The door benchmark is unchanged.

## Results

[All outcomes and intervals](scores/geometry/compass_transfer.json) · [Downloadable traces](../artifacts/multimodal-compass-transfer.json) · [Rebuild the scores](../../experiments/multimodal/transfer_report.py) · [Sealed inputs](frozen/compass_transfer.json)

**The third sign transferred on quarter turns. The continuous motion hypothesis failed.** The additional 368 recordings came from 75 speakers. They had no recording in common with the earlier quarter-turn test. This was the unused end of a speaker-balanced list. The same speaker could occur in both studies. Scoring used a single frozen network at a time. Means average three independent fits on the same cases.

### Through a door

| Quarter-turn rule | Seed 0 / 736 | Seed 42 / 736 | Seed 3072 / 736 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Inferred diagonals | 379 | 543 | 503 | 64.54% |
| Inferred diagonals and sign | 692 | 729 | 718 | **96.88%** |
| Inferred cycle reversed | 3 | 0 | 5 | 0.36% |
| Rotate the numerical output | 718 | 711 | 688 | 95.88% |
| Nearest center then replace | 708 | 734 | 728 | **98.28%** |
| Ask with a recording of the target | 734 | 728 | 736 | 99.55% |

The primary paired change was **+32.34 percentage points** (95% interval +30.34 to +34.38). The difference versus rotating the output was +1.00 point (−0.41 to +2.49). The difference versus replacing by a neighboring center was −1.40 points (−2.49 to −0.54). The method won the comparison with the two-coordinate version, tied within uncertainty with a simpler physical calculation, and lost to a discrete control.

The original motor plane improved from 61.10% to 89.81% with the third sign. The gradient plane with that sign scored 97.06%. Supplying the written target and swapping all three coordinates scored 99.41%. Half turns were identical with and without the sign change. The earlier eleven-source network also gave 677/736 after the sign change, compared with 407/736 without it. The effect predates the additional caption training.

### Between the four directions

Each entry below uses the 4,416 oblique requests for each source and seed. In every row **all sixteen paths** compete. Success requires getting within eight pixels. Neighboring endpoints are about 15.6 pixels apart. The rows share simulated paths. Each source starts with a cardinal direction. Only the **requested angle** is intermediate.

| Input to edit | Three-coordinate interpolation | Final motion rotated | Closed vocabulary and known directions | Mean angular error of hidden edit |
| --- | ---: | ---: | ---: | ---: |
| Human speech | 26.51% | 48.35% | 92.32% | 22.62° |
| Written word | 28.96% | 52.25% | 92.72% | 19.17° |
| Original motor forecast | 1.18% | 92.39% | 55.03% | 87.55° |

For speech, leaving the third coordinate fixed scored 21.12% and rounding the angle scored 16.75%. Interpolation gained 5.39 points over leaving it fixed (4.25 to 6.51) but lost 65.81 points to the closed vocabulary (−67.27 to −64.28). Supplying the actual candidate endpoints lifted interpolation only to 27.63%, while lookup reached 99.55%. The large difference survives perfect forecasts. Reusing a subspace derived from written requests directly on motor-conditioned predictions was particularly ineffective.

The successful sign flip is discrete. Multiplying one coordinate by cos(2θ) loses that coordinate at 45°. Two such edits cannot reproduce the sign change of a 90° turn. This is one mathematical limit of the tested operation. It does not prove that any specific alternative would work. Four direction names, an explicit angle, familiar scenes and a fixed simulator are far from open-ended language or real robot control.

Intervals resample 92 start and utterance groups jointly across methods and seeds, 20,000 times. They do not estimate training variance or variability across independently sampled speakers. [Reproduction instructions](geometry.md#reproduction) include individual turns, controller choices, images and actual paths.
