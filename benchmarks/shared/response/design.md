# Can the controller tell when its commands change?

The model may expect the fingertip to travel farther than it actually moves. The next image tells us how accurate that expectation was. Use the discrepancy to learn a correction during the episode.

## From an image discrepancy to an action correction

After each observation, use the existing three-tap visual response model to predict the displacement from the last block. Write the prediction as $x$ and the measured image displacement as $y$. Accumulate the weighted sums of $x^T x$ and $x^T(y-x)$ with exponential forgetting. Solve for the matrix $E$ that makes $x(I+E)$ close to $y$ by regularized least squares.

Ignore very small motions and observations inconsistent with the previous marker. Limit the influence of long trips. Shrink small corrections to zero, cap the matrix norm at 0.55 and scale by reliability. Use the damped right inverse of the model's action-to-image map to apply $(I+E)^{-1}$ in the observed directions. Bound every command. Optionally supply the estimated effective commands as history. Reset the estimates after each trial. The correction requires another pass through the visual measurements but adds no learned parameters or candidate paths.

The model receives no task ID, case index, hidden transformation, simulator coordinates, executed simulator controls or grade. Unified already has a scalar calibration for visible routes. This second correction uses the controlled region from its interaction model and can address cross-axis error.

## Practice comparison

Use five moves between images, three Unified fits and all 256 generated practice goals. Compare the [eight options](../../../fiber/response.py) with batches of 16 and a 90-command limit on CPU. The [evaluation wrapper](../../../experiments/shared/actuation.py) applies one of three changes to commands, then clamps each input to the nominal bounds.

* Unchanged response.
* Multiply one axis by 1.2 and the other by 0.8. Swap the axes on alternate cases.
* Rotate requests by 12° in either direction. Alternate the sign across cases.

The [feasibility check](practice-check.json) inverted each transformation on the witness paths and rounded the commands to float32. All 768 solutions stayed within the input limits and still worked.

Use all 18,432 attempts. Score one point for success by 50 and two for success by 90. Double the weight of unmodified trials so the ordinary case counts as much as both altered cases combined. Break ties by lower similarly weighted total cost with misses charged 90, then by name. The original policy is eligible. Verify every command, reconstruct effective inputs and replay all trials. Test any selection unchanged on new cases, including a separate change of response during the episode.
