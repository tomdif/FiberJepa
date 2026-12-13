# H-JEPA evaluation tasks

We used the [released task files](https://huggingface.co/datasets/jepa-world-models/h-jepa) in the authors' [Stable WorldModel fork](https://github.com/kevinghst/H-JEPA/tree/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7/stable_worldmodel). The [Fiber adapter](../../scripts/native_h.py) starts without previous actions and replans after every ten commands. Each task file contains 50 tasks, shared across fits 0, 42 and 3072.

| Environment | Goal offset | Action budget | Fiber successes | Split audit |
| --- | ---: | ---: | ---: | --- |
| Cube | 20 | 30 | 150 / 150 | [Cube](split_h_cube.json) |
| PushT | 75 | 90 | 150 / 150 | [PushT](split_h_pusht.json) |
| Visual AntMaze | Named goal | 350 | 150 / 150 | [Ant](split_h_ant.json) |
| FourRoom | 75 | 210 | 150 / 150 | [FourRoom](split_h_fourroom.json) |

Read the [first hits and action digests](native.csv) and [model and protocol details](native.json). The twelve runs use distinct policies for the four environments. Visual AntMaze uses the permitted 27-component body information for start and goal, with global XY removed. The remaining policies use image feedback and their own past commands. Visual control, explicit geometry, learned dynamics and planning contribute in different proportions across tasks.

The first FourRoom training pool overlapped the published validation data. Those fits are excluded. The reported rerun used source episodes 150 through 949. The [audit](../../scripts/audit_splits.py) compares short state sequences at three points per evaluation task with the local training source and found zero matches to trained episodes after exclusions. This check can miss approximate or transformed duplicates.

These are results for Fiber on the benchmark. The [upstream paper](https://arxiv.org/abs/2610.06805) studies a hierarchical world model under a different training and computation regime. Keep its published numbers separate from local [checkpoint replications](../../scripts/reference_h.py).


[PushT replay audit](replay.md) documents an overlap between two LeWM workers. All four rechecked tasks matched on outcomes and non-timing solver records.
