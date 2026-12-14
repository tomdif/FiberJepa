# Recover the shortest plan from the switches' effects

One press can make several lights go out and still take the board farther from its goal. A useful distance should count the work left to do. Can we extract this distance from the [events learned from offline play](lights.md) without searching over possible plans?

[W0's technical note](https://w0-world-model.pages.dev/technical-note.html) reports that its value model ranked a shortest next action first on 284 random boards and had Spearman correlation 0.994 with the minimum distance on a separate 2,000. Its board streams are unavailable to us. We will test all possible relative boards under a stronger structural assumption and compare to the simple bit-change table learned from the same data. This is an offline reasoning test. It does not move the robot.

## Hypothesis

When each action is a reversible reflection and the actions commute, there is an orthonormal basis in which every action either preserves or reverses each coordinate. The *signature* of a coordinate is the list of actions that reverse it. A full set of independent signatures allows a change of coordinates. One press then toggles exactly one entry in the new representation. Hamming distance in this representation equals the number of actions remaining.

Give the planner only the already fitted reflection matrices and two **mixed real vectors**, one for the current board and one for the goal. It may use the assumption of commuting involutions, numerical eigendecomposition and elimination modulo two. It has no access to the mixing matrix, grid dimensions, effect table or per-light order. It must fail explicitly on ambiguous or incompatible operators or on a pair that cannot be joined. Selecting a whole press set must not require enumerating candidate subsets. This hypothesis is motivated by the successful prior exploration, including inspection of ranks and the empirical table.

## Plan for an exhaustive check

* Check the empirical bit-change table against the four-by-six simulator rule in a separate evaluator. Verify full rank over the binary field. Use the official rule to construct all relative conditions, ordered by the 24-bit integer representing a subset of presses. A one-to-one map from subsets to board differences makes this an exhaustive list over one fixed wiring.
* Give the learned planner **only** the dense endpoint vectors. Check its entire proposed set on every condition. Compare its distance, predictions of which presses can start a shortest path, and the board reached by applying those presses. Include the solved board, where the only correct decision is to stop.
* Report rank correlation on the entire set for the proposed distance and for the number of visibly mismatched lights. Require tied values to receive midranks. Preserve counts at every depth and a digest of the predicted sets in enumeration order. The main criterion is zero discrepancies in entire press sets.
* Separately compare predicted effects in the original dense space on the individual generators and sampled compositions. Check the earlier two-sided search on sampled problems. Use a second, unrelated orthonormal change of coordinates to see if the discovered action signatures are stable. Report any failure honestly. The independent rotation is synthetic. Neither representation is a separately trained sensory encoder.

A solution would be exact for this finite switch system. Position, time and physical cost of reaching a button are excluded. We are testing a structured hypothesis about the learned effects. The training signals already separate individual lights before a fixed rotation. This experiment cannot establish that ordinary visual JEPAs learn the same structure on their own.
