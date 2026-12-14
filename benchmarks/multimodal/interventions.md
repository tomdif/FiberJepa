# Does keeping the order of actions help?

**Yes on the two development tasks that explicitly reverse a path or move a door.** The same experiment found no clear difference on speech recognition, task recognition or the two real robot motion records. The friction and doorway experiments are purpose-built tests of the mechanism. They were used for development.

[All measurements](interventions.json) · [Analysis](../../experiments/multimodal/interventions.py) · [Five models and raw scores](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-interventions.zip) · [SHA-256 manifest](../artifacts/multimodal-interventions.json) · [Earlier development experiments](development.md)

## Hold the model and training budget fixed

Both runs have 4,436,016 parameters. They share the seed, initial architecture, A100 hardware type, optimizer, data hashes, source order and all 22,528 update slots of 128 examples. Both see the same [65,536 additional simulated interventions](voice.md#intervention-training). The control suppresses the nonconstant cosine coefficients and signed areas of each command prefix during training and inference. It retains the command mean, the prior observations and the same number of parameter tensors. Suppressing inputs reduces the information and the effective capacity available to the control. A difference cannot isolate the cosine basis from other ways to encode order.

| Development measure | Ordered `cross_small` | Mean `cross_net` | Ordered minus mean, 95% interval |
| --- | ---: | ---: | ---: |
| Spoken path selection ↑ | 252/256 | 187/256 | +25.39 points [23.44, 27.34] |
| Both door placements crossed ↑ | 62/64 | 0/64 | +96.88 points [92.19, 100] |
| Sliding cart order ↑ | 76.76% | 50.00% | +26.76 points [24.95, 28.54] |
| Cart position RMSE ↓ | 10.79 mm | 15.54 mm | |
| DROID position error ↓ | 6.324 cm | 6.278 cm | +0.046 cm [−0.017, 0.112] |
| SoundAct position error ↓ | 3.637 cm | 3.346 cm | +0.291 cm [−0.031, 0.625] |
| LIBERO task ↑ | 95.31% | 94.38% | +0.94 points [−0.47, 2.66] |
| Speech Commands ↑ | 94.08% | 94.13% | −0.05 points [−0.45, 0.33] |

The [voice study](voice.md) scores eight candidate programs per decision. In each group one spoken direction must cross at each of two door positions. The opposite direction leads to open space. The model got all four decisions right in 61 groups. With the correct written cue it scored 256/256. With no camera it scored 189/256 and never crossed at both placements. Substituting the other door image gave zero correct crossings in 128 attempts. Exchanging spoken directions left one success overall. Removing the order information at inference gave 187/256. A separate nearest-transcript approach scored 247/256.

For the 2,048 sliding pairs, the mean-only control gave equal predicted positions in **every pair**, earning half credit by design. This is a check on the task construction. A model given the ordered raw sequence could also distinguish these cases. Removing the force signal reduced order accuracy by only 0.15 points [−0.54, 0.83] while position error rose to 11.32 mm. These data do not establish that force sensing explains the order effect.

The descriptive intervals resample the same room groups, physical pairs, whole episodes or speakers 20,000 times. Regrouping the spoken decisions by 105 speakers instead of 64 rooms gives [20.49, 30.16] points. These separate sensitivity checks do not model the joint dependence of speakers and rooms. All comparisons use one seed, without correction for multiple comparisons. The primary SoundAct numbers use four observations per episode. Averaging over every valid window within each episode gives 3.396 and 3.371 cm respectively.

## Increasing size and changing the gradient limit

With the [earlier nine-source recipe](development.md), increasing capacity from 4.37 to 17.02 million parameters raised speech accuracy from 94.11% to 94.66% and LIBERO from 95.62% to 96.56%. Episode-weighted SoundAct error went from 3.32 to 3.05 cm. DROID worsened from 6.36 to 6.80 cm. The larger model got both crossings in only one group. Hardware and the learning rate changed with size. Increasing capacity alone did not solve the missing dependence on the image.

Two shorter Micro runs used reciprocal prediction, the additional interventions, 1,035,048 parameters, seed 17 and 4,400 updates each. We recorded the magnitude of 276 actual optimizer updates divided by the weight norm just before each update.

| Global norm limit | Gradients clipped | Relative update p99 | Speech ↑ | LIBERO ↑ | DROID cm ↓ | SoundAct cm ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,391 | 0.000625 | 80.47% | 92.66% | 6.75 | 5.89 |
| 8 | 1,650 | 0.000632 | 80.89% | 94.38% | 6.90 | 6.42 |

Both runs stayed finite. The looser limit improved recognition in this comparison, while the tighter limit helped both real motion forecasts. Neither run measures behavior without clipping or long-term stability. We retain the original limit of 1 for the larger experiment.

## Before training on human motion

On [phone data](data.md) from nine development participants, the earlier `reference_small` and `cross_small` models retrieved 6.25% and 3.75% of the 18 written activities. The same training-person normalization and candidate text list were supplied to both. A feature classifier trained on the phone training people scored 33.00%. This failure motivates testing whether a common numeric and language interface can learn the additional modality while preserving the other capabilities.

## Verification

```bash
python tools/artifacts.py fetch multimodal-development multimodal-interventions
python -m experiments.multimodal.interventions
```

Use the [stereo implementation](https://github.com/tomdif/FiberJepa/tree/4b21447) for `spatial_base` and the [intervention implementation](https://github.com/tomdif/FiberJepa/tree/4216a13) for the matched fits. To reconstruct the Micro optimizer trials, apply [the recorded change](optimizer.patch) with `git apply --unidiff-zero` to [74eb768](https://github.com/tomdif/FiberJepa/tree/74eb768). The trainer now includes these options. Source hashes in each training log identify the exact versions.
