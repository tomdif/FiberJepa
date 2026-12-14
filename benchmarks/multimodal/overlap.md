# Where commands and motors meet

The [first interchange](interchange.md) left almost all room decisions unchanged when we replaced only the two motor axes. Goal queries and motor programs may move the hidden state in partly different directions. A motor intervention could change collision features or actuator-specific details that a spoken goal does not need.

## A projection defined by two independent sets of inputs

Keep one frozen JEPA. Use its normalized 192-dimensional decoder output for the eight-step state query. Start with the same two [motor derivative axes](plane.md) M. Independently collect decoder vectors for each of the four **written** direction words in the 128 development pictures. Average per word, then center across the four means. The span of these differences has at most three dimensions. Denote an orthonormal basis of that span by B.

Compute U by orthonormalizing B Bᵀ M. This asks which part of the motor axes also describes changes of written instruction. Every measurement and intervention uses exactly the same U for the two modalities. No word is paired with an actuator. The computation is unchanged by permuting all four word names. We supply the set of direction words. The model was taught their relationship to displacement in earlier training.

This follow-up reuses the 128 starts, 512 test recordings and separate PushT images from the first interchange, so it is exploratory. Report the effect of replacing only U with the matching coordinates of the opposite written command. Compare with replacing the whole three-dimensional text subspace, replacing its orthogonal complement, and restricting the numerical head gradient to the text subspace. Include 64 random two-dimensional planes **within** the three-dimensional span to test how much the motor information adds. Use the same planes to test the missing spoken direction against all four written commands. Report both wrong opposite relations and the original controller.

The information in four words can always be compressed to three coordinates at their means. A high score on the three-dimensional replacement therefore would be unsurprising. Evidence for a particularly useful two-dimensional geometry would require both correct analogies and changes of behavior beyond an arbitrary two-dimensional slice of that same span. These tests concern four known words on recorded and simulated observations. They cannot establish a general theory of language.
