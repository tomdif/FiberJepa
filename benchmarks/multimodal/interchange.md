# Does swapping a hidden plane change where Fiber goes?

[Two fixed axes](plane.md) extracted from ordinary motor forecasts were useful for command analogies. A lookup could still succeed using information irrelevant to the policy. This next test intervenes immediately before the trained numerical decoder. The same axes are applied in every scene.

## Procedure fixed before editing activations

Use the four [frozen models and planes](frozen/plane.json). For each [new room](plane.md), capture the normalized 192-dimensional state query at an eight-command horizon with a real recording for the original direction and a written instruction for the opposite direction. Keep the camera, position and model fixed. Then evaluate the normal trained heads with the following inputs.

- Original, same direction in writing, opposite spoken command, opposite written command, and no language.
- **Interchange.** For each orthonormal two-column matrix U, replace the original vector h with h + (t − h)UUᵀ, using the opposite written donor t. This leaves the other 190 orthogonal directions unchanged. Use the motor derivative, motor PCA, observed endpoint, fixed random, and both readout-guided planes, all exactly as frozen.
- Retain just the donor change in the complementary subspace. Also compare with a random-plane edit rescaled to match the motor derivative edit length. Rescaling is an artificial intervention.

The intervention is on the goal query alone. Recompute the complete numerical head with the original trace and no motor program. Every candidate still comes from the untouched model. No additional tuning or training is allowed. Check exact end-to-end agreement with the original speaker and untouched donor controls.

**Primary.** Among all 512 paired room decisions, report how often the simulated agent now reaches the opposite written goal, after motor derivative interchange versus motor PCA interchange. Include failures of the original goal, counts for both endpoints and the original door dependence. Use a paired bootstrap of 128 room starts. Show mean changes across the same three twelve-source fits, with the parent and individual fits separately. Check that swapping the two coordinates and swapping the other 190 have distinguishable effects. Also measure the direction and size of the change in the predicted physical displacement.

**Transfer.** Without changing any axes, apply the same intervention to the first valid observation in each of the 64 existing PushT test episodes. Assign two of the same recording groups to each episode in order and test all four directions. PushT was a training source. The plane fit used TwoRoom only. Score agreement of the predicted two-coordinate direction with the donor (largest signed coordinate of displacement in image units), including baseline donor accuracy. This check has no execution or task success metric. Report both domains even if the effect reverses.

The test supplies a donor and the known opposite relation. It is a diagnostic intervention. A successful change establishes a steering effect under the tested intervention. It cannot establish a unique or exhaustive representation. [Makelov, Lange and Nanda](https://arxiv.org/abs/2311.17030) show why a successful subspace intervention alone can mislead about how an unedited network computes an answer.

## Results

[TwoRoom execution](scores/geometry/overlap_tworoom.json) · [PushT forecasts](scores/geometry/overlap_pusht.json) · [Trial archive](../artifacts/multimodal-overlap.json) · [Analysis](../../experiments/multimodal/overlap_report.py)

**Changing only the motor plane did almost nothing.** In TwoRoom the derivative edit reached the opposite target on 1, 3 and 3 of 512 decisions. The PCA edit succeeded on 1, 3 and 4. The primary difference was −0.07 percentage points (95% paired interval −0.20 to 0.00). The unedited speech policy reached that target on six decisions across the three fits. Its normal target was reached on 1,523.

Replacing the other 190 coordinates produced 1,536 opposite successes out of 1,536. Copying the entire opposite word did the same. The random edit matched in length hit the opposite goal five times. The derivative change accounted for about 9% of the total projected shift toward the opposite word at the output. Its complement accounted for about 91%. These fractions are slopes of the displacement changes onto the full donor change. Nonlinearity means that they need not sum to one.

Across the 64 PushT episodes, interchanging the two coordinates gave 97/1,536 forecasts in the donor direction. With the full written donor it was 1,398/1,536. These are signs of forecast displacements in native image units. No PushT object was controlled here.

The [restricted-plane follow-up](overlap.md#results) reuses these cases. The failure here is important because a good spatial analogy on a projection did not mean a policy would follow changes to that projection.
