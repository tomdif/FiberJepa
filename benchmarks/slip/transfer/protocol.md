# Which contact signal improves control on unseen grips?

We examine a robot that pushes one object to a target on a board. Friction can differ between episodes. At deployment only images and the controller's own command history are available. We want to tell apart the effect of experiencing varied grip in practice, remembering visual evidence of slip, learning to predict contact impulses, and predicting the next embedding.

## Evidence available when designing the study

The [same actions at five grips](../README.md) produced markedly different final poses in practice. A [readout from visual memory](../forecast.md) recovered grip better with tangential supervision than with normal impulse alone. On the 16 development groups, fit 0 of the mixed-grip predictor without history completed 2,061 of 2,560 shifted attempts by move 25. Visual memory completed 2,175, supervision on normal and tangential impulses completed 2,178 and original Tempo completed 1,979. We inspected these starts. The small observed difference between the two memory policies motivates an independent comparison. Other exploratory timing and selection experiments use separate starts. We do not select a controller in this study based on those outcomes.

The 18 residual fits use exactly the [training design](../design.md), with independent fitting seeds 0, 42 and 3072. All use the frozen Tempo model trained with seed 0. The two additional seeds were trained after the first development results. Training examples and sampling schedules match within a seed. The output is a small correction to predicted motion and contact features. The frozen base has already learned with a future embedding loss. The ablation tests only the additional loss.

## Registration and schedule

Before running, publish this protocol, the [generator and runner](../../../experiments/slip/surface.py), [analysis](../../../experiments/slip/surface_report.py), [pose table](cases.csv), [shape and camera settings](settings.json), [coefficient table](grip.json), the 18 checkpoints and digests of all inputs. Do not run an episode of this panel before the registration is public.

- Take the first eligible draw at or after 861736593 under [the timing study sampler](../../../experiments/tempo/clock_panel.py), additionally excluding that timing study. Require disjoint exact shapes, camera parameters, RNG seeds and five-coordinate start and goal poses from the included schedules. Similar outlines remain possible. This check covers the defined evaluation schedules, not all pretraining data.
- Use 128 new outline and camera groups, 40 starting puzzles each. For every group, test nominal grip 0.3 and one uniform draw in each interval from 0.04 to 0.24 and from 0.40 to 0.95. Use PCG64 seed 584970043. Convert each random draw to float32 and reject previously drawn values and exact coefficients from practice or development. No grip-dependent marker is rendered. All 40 starts in a group share the coefficient for that condition. The coefficient remains constant during the episode and applies to fingertip and wall contacts.
- For each of 5,120 starts the three grip settings reuse the start, target, view, and planning RNG. All arms receive the same original goal and opening images. A given controller must issue the same first command for all three grips. Later frames may differ. Require exact equality on action replay against the physical poses, velocities, fingertip trajectories and scores. Include all cases.
- Replan every move using 192 proposals and 192 refinements, each 14 commands long. Commit the first command. The sensor, outline extraction, proposal networks, scorer, brake, actuator bounds and stopping rule are fixed. Predicted motion feeds back into proposal refinement. The candidates can consequently differ, and runtimes can differ.
- Every trial runs for exactly 25 commands. The first run of ten successive post-command observations with center error at most 20 board units and angle error at most 20 degrees earns a hit. The latest possible entry is command 16. The grader uses the physical poses. The controller receives no grade, reference command, measured force, simulator state, coefficient or future image.

Run Tempo once per start and grip. Run each of six residual training conditions on each start and grip for all three training seeds. In total this yields 15,360 common reference trajectories and 276,480 residual trajectories. Each shifted comparison between two learned policies includes 30,720 paired attempts. A difference against Tempo reuses its single reference across fits. Baseline rates and the total count include that trajectory once.

## Four primary contrasts

Pool the lower and higher settings with equal weight. All contrasts use the first policy minus the second. Positive values favor the first policy.

| First | Second | What changes |
| --- | --- | --- |
| `visual` | `static` | Use accumulated visual evidence from previous contacts |
| `shear` | `visual` | Supervise both observed and predicted contact impulses |
| `shear` | `pressure` | Add tangential targets to the same normal impulse supervision |
| `shear` | `motion` | Predict the additional future contact embedding |

The `label` condition uses the friction coefficient as a target in training only. Its purpose is a comparison with direct supervision. It is subject to the same image-only deployment test.

## Estimation

Compute binary success differences within each paired start, grip and fit. Average all 240 differences within an outline and camera group. Resample these 128 whole groups jointly, preserving all paired measurements and giving each group equal weight. Use 100,000 PCG64 bootstrap draws with seed 905310549. For each primary contrast report a two-sided 98.75% percentile interval (Bonferroni family of four). Support a gain only if the lower endpoint exceeds zero. An interval crossing zero cannot establish equivalence. Interpret the comparisons as conditional on these three fits, the simulator, grip ranges and generator.

Also report 95% intervals, success counts by fit, paired gains and losses and direction by group. Show the nominal, lower and higher results separately and report the six secondary contrasts from the registration. All of these are descriptive. Keep early entries that did not maintain the hold distinct from never entering or entering too late. Do not reassign a task to the best coefficient, seed or controller.

Only check progress counts and exit status until the panel is complete. A technical interruption may be resumed under the same lock with physical replay of existing records. Report any inconsistency before interpretation.

```bash
python -m experiments.slip.surface verify
python -m experiments.slip.surface run
python -m experiments.slip.surface replay
```
