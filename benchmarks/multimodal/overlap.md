# Where commands and motors meet

The [first interchange](interchange.md) left almost all room decisions unchanged when we replaced only the two motor axes. Goal queries and motor programs may move the hidden state in partly different directions. A motor intervention could change collision features or actuator-specific details that a spoken goal does not need.

## A projection defined by two independent sets of inputs

Keep one frozen JEPA. Use its normalized 192-dimensional decoder output for the eight-step state query. Start with the same two [motor derivative axes](plane.md) M. Independently collect decoder vectors for each of the four **written** direction words in the 128 development pictures. Average per word, then center across the four means. The span of these differences has at most three dimensions. Denote an orthonormal basis of that span by B.

Compute U by orthonormalizing B Bᵀ M. This asks which part of the motor axes also describes changes of written instruction. Every measurement and intervention uses exactly the same U for the two modalities. No word is paired with an actuator. The computation is unchanged by permuting all four word names. We supply the set of direction words. The model was taught their relationship to displacement in earlier training.

This follow-up reuses the 128 starts, 512 test recordings and separate PushT images from the first interchange, so it is exploratory. Report the effect of replacing only U with the matching coordinates of the opposite written command. Compare with replacing the whole three-dimensional text subspace, replacing its orthogonal complement, and restricting the numerical head gradient to the text subspace. Include 64 random two-dimensional planes **within** the three-dimensional span to test how much the motor information adds. Use the same planes to test the missing spoken direction against all four written commands. Report both wrong opposite relations and the original controller.

The information in four words can always be compressed to three coordinates at their means. A high score on the three-dimensional replacement therefore would be unsurprising. Evidence for a particularly useful two-dimensional geometry would require both correct analogies and changes of behavior beyond an arbitrary two-dimensional slice of that same span. These tests concern four known words on recorded and simulated observations. They cannot establish a general theory of language.

## Results

[TwoRoom](scores/geometry/overlap_tworoom.json) · [PushT](scores/geometry/overlap_pusht.json) · [Forecasts and interventions](../artifacts/multimodal-overlap.json) · [Next test without the donor](turn.md#results)

The restriction made a large difference. Replacing the two coordinates in the shared plane reached the opposite target in **497, 508 and 511 of 512** TwoRoom decisions. Replacing the other 190 succeeded in just 2, 3 and 1. At the numerical output, the projected shift toward the donor was about 90% of the full change. The complete three-coordinate swap left only two errors in 1,536 decisions.

| Replace with the opposite written command | TwoRoom endpoint | PushT forecast direction |
| --- | ---: | ---: |
| Original motor derivative plane | 0.46% | 6.32% |
| Motor plane restricted to written span | **98.70%** | **69.53%** |
| Complement of that restriction | 0.39% | 4.30% |
| Average random plane in written span | 58.21% | 40.73% |
| Full written span | 99.87% | 77.67% |
| Complete written target | 100.00% | 91.02% |

The restricted plane beat the mean of 64 random planes by 40.49 points (95% paired interval +39.14 to +41.82) in TwoRoom. Some individual random planes also worked well. The projected completion task had 1,754/3,072 hits for the restricted motor plane and 2,806/3,072 using the restricted full gradient. Both wrong assignments gave zero in both planes. In the full three-dimensional written span, completion had just **two** hits. A third coordinate can interfere with the two-dimensional parallelogram even though copying that coordinate helps the policy.

The target word is supplied in this experiment. These are changes of behavior under a deliberate intervention on known directions, with supervised direction data in earlier training. A further question is whether we can **construct** the next command without supplying its hidden representation. See the [turns](turn.md#results), [sign flip](parity.md#results) and [transfer](compass-transfer.md#results) experiments.
