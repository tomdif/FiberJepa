# Would a more accurate forecast choose a better push?

This is a secondary diagnostic on previously scored practice cases. Use the fixed primitive requests of the [earlier 641-path audit](../candidates/README.md). It contains 256 starts, three proposal fits and one set of trajectories per fit and start. The simulator already reported the first hit and the terminal errors for all 492,288 paths. All five contact models see exactly the same choices for a given fit. No method may add an action or see another camera frame. These inputs never enter training.

## Prediction

Use the start and goal images with the model's ordinary two-image visual measurement. The goal participates in finding a common visual region. Pad the actual issued commands to five dimensions with zeros. Start with zero command history. Predict all 25 moves with the contact network. Score the predicted final differences of both image positions and the angle, with the [same boundary penalty](../../../fiber/placement.py) and angle weight as in the controller. Give every method the same ranker. Break ties by the original index.

This isolates the visual contact term. Full control also uses a global visual score and command penalties, different proposals, pose checks, further observations and recovery. The original planner in the [first audit](../candidates/README.md) therefore supplies the paths and a ceiling on this diagnostic. Its actual count of selected successes is a different measurement.

## Readout

For every row, report whether the lowest-scoring path actually solves the task, and the best rank with a solution. Report coverage at ranks 1, 4, 16 and 641. Separately compare the absolute angular error the model predicts at move 25 with the absolute angular error in the simulator at that same instant. Average the absolute discrepancy in degrees across all paths and then across starts and fits, including failures. A hit before 25 can be lost later. Small angular error on a poor placement is insufficient for success. Cases, paths and restarts are related. No independent inference or model selection uses this check.
