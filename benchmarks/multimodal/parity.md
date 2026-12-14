# A quarter turn can change more than direction

The earlier [two-coordinate test](turn.md) was much better at reversals than quarter turns. One possible explanation concerns the horizontal versus vertical distinction. Reversing a horizontal move leaves it horizontal. A quarter turn exchanges horizontal and vertical. If a hidden coordinate holds the distinction, its sign should flip for either quarter turn and stay fixed for a half turn.

This is a follow-up on the same 256 rooms and speakers. The prediction comes after the first turn scores and before testing changes to the remaining coordinate. Use every checkpoint and report failures. Keep the mean of the four written development centers as origin.

## Fixed transformations

- **Basic flip.** Use the previously frozen motor and text overlap plane inside the three-dimensional span of four typed command centers. Rotate exactly as before, then also flip the sign of the remaining direction inside that span on quarter turns only. Main comparison is executed success versus rotating the plane alone. Keep all 189 other directions unchanged. The half turn should return the same results for both methods. Repeat for the readout-guided overlap plane.
- **Recover a cycle.** Four unordered points can be traversed as a cycle in six distinct directed ways, ignoring the initial vertex. Project the four written means into the motor overlap plane. Choose the cycle with the largest signed polygon area in the orientation of the motor responses. This uses no labels or speech recordings. For the four full-width centers in that order take the two diagonals, c₀ − c₂ and c₁ − c₃. Use their closest orthonormal frame by polar factorization. Compare a rotation in this frame with the same rotation plus the orthogonal sign flip inside the word span. Report how the inferred cycle compares with the physical one after fitting.
- **Additional checks.** Use the readout-guided plane to infer the order. Compare all six possible cycles including the reverse. Include a transformation which simply linearly interpolates the mapping of the four centers to the next or previous centers, and a control snapping to the nearest current command center before selecting another center. Interpolation and snapping can exploit a finite vocabulary. Include a supervised orientation control with the actual order of the four words supplied.
- **Diagnosis.** Compare the remaining direction with the difference of the horizontal and vertical midpoints. Quantify how well the sign separates the two axes for actual speech queries. Score swaps separately for opposite and perpendicular targets. Only the input command and requested angle may be used by the rotation. Report the fraction of the predicted movement that follows the new direction. Recompute policy results from the unmodified motor forecasts and the simulated outcomes.

For a correct cyclic order, the three-coordinate orthogonal map has fourth power identity. This property holds by construction regardless of success. An arbitrary centered set of four affinely independent points already fits in three dimensions. The key test is whether the transformations derived from writing control a different sensor in the frozen network. It is a small-vocabulary experiment with explicit directional supervision in earlier JEPA training.

## Results

[Exact decisions and diagnostics](scores/geometry/parity.json) · [Frames and intervention archive](../artifacts/multimodal-parity.json) · [Implementation](../../fiberjepa/compass.py) · [Evaluation](../../experiments/multimodal/parity_eval.py) · [Independent rooms and recordings](compass-transfer.md#results)

Changing one extra sign raised the original motor-plane turn from **62.03% to 89.24%**. The 27.21 percentage point increase had a paired start-bootstrap 95% interval of +25.59 to +28.81. Every half-turn forecast was identical before and after adding the sign rule. For the inferred cycle, changing the sign raised success from 64.49% to 96.03%. These follow-up choices were motivated by the same examples. The best simple four-word control still won.

| Quarter turns over the same 2,048 decisions per seed | Seed 0 | Seed 42 | Seed 3072 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Motor plane with third sign | 1,780 | 1,735 | 1,968 | 89.24% |
| Inferred diagonals, plane alone | 1,091 | 1,428 | 1,443 | 64.49% |
| Inferred diagonals with third sign | 1,940 | 1,962 | 1,998 | 96.03% |
| Reversed cycle with third sign | 10 | 16 | 14 | 0.65% |
| Nearest center then take the next center | 1,988 | 2,010 | 2,026 | 98.05% |

All four networks gave the physical cycle right → down → left → up from unordered text effects using either motor responses or head gradients. Supplying the names explicitly produced the same score. The gradient plane with its extra sign reached 95.72%. Affine interpolation reached 95.31%. Supplying the actual target in writing and swapping all three coordinates reached 99.82%. That last operation is given the answer.

The cosine magnitude between the third axis and the horizontal vs vertical midpoint difference was 0.982, 0.996 and 0.997. Use the development text centers to orient its sign. The sign correctly separated the two axes in 2,025, 2,036 and 2,025 of 2,048 **spoken** queries, each recording evaluated with both door positions. For the inferred frame the signed transform made the agent succeed at both doors on 502, 501 and 500 of 512 matched crossing pairs. Both choices of turn and the two layouts are counted in the analysis of a start. The 189 unedited coordinates remain available to the network.

### What the operation does

Center the hidden vector at the mean of the four written effects. For the positive quarter turn, replace the three projected coordinates (x, y, r) by (−y, x, −r), then undo the centering. This operation is orthogonal with determinant −1 in the three-dimensional subspace. Calling the full edit an ordinary planar rotation would hide the reflection. It is implemented by [`Compass.turn`](../../fiberjepa/compass.py). The third sign is arbitrary, as long as the same convention is used when reading and writing. No weights change at inference.

A four-point set can have three independent differences. The surprising part would be a successful intervention across sensors or unfamiliar inputs. Three dimensions alone are guaranteed by the construction. See the [reproduction guide](geometry.md#reproduction) and [fresh evaluation](compass-transfer.md#results).
