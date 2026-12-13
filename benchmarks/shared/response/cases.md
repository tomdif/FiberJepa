# A second independent sample

Keep the first 256 accepted trials in each of the same four [motion groups](../turn_return/design.md) using NumPy seed 28156313. Test all 1,024 with all four control maps. These starts and goals must be disjoint from the previous 1,280 generated tasks by RGB hash. Publish the full solutions and verify each in the same simulator.

For the first three conditions use the same unmodified, uneven and rotated responses as in [practice](design.md). Add a fourth, unannounced switch. Before command 41 scale one axis by 1.15 and the other by 0.85 and rotate by 12° in either direction. At command 41 reverse both the axis assignment and the sign of rotation. Balance all four sign combinations in each group. Saturate the final input at the same bounds as the original controls. This is a deliberate simulation stress test, without a claim that a physical arm would undergo exactly these changes.

For each condition, invert the input transformations along the witness. Round the proposed commands to float32 and replay, checking the bounds and first-hit time. Keep every case, even if rounding prevents exact reproduction. The policy never sees any of those solutions. Freeze the model and analysis before evaluating a trained policy on this draw.
