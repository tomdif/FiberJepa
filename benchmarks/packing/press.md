# Can the arm carry out a plan across two camera rigs?

The [offline study](sensors.md) supplied the wrist pose and time of every switch event. Here a simulated arm must cause its own events. It sees a picture of the goal from rig B and acts using rig A. The camera pairs were trained on disjoint streams of play. Only their contact locations and color convention tie them together. Neither camera knows the other one's pixel layout.

## What the policy receives

- A goal consisting of two RGB images, captured through the official reset hook. These may be occluded by the arm. We do not move it out of the way.
- A pair of current RGB images at decision times, except for the Initial control after its first observation. Images are 128 × 128 per view. The [two optical fits](sensors.md#training-and-development) stay frozen, including the original red versus blue rule.
- The 19 arm observations on each command, including gripper readings. The controller can remember its own actions. It gets no button readings, target bits, task number, success flag, contact labels, event times, camera matrices or external state estimate. The episode ends at first success or the cap. Continuing after the policy expects to have finished is itself information.

[Read the policy](../../experiments/packing/press.py) · [Execution and replay](../../experiments/packing/press_study.py) · [Protocol hashes](press.json)

## How it works

The [effect table](../../fiberjepa/switch_vision.py) converts both visual estimates to coordinates indexed by contact location. Each disagreement requires one press under the learned binary model. Take the closest required contact in horizontal wrist distance. Approach its learned median wrist pose and yaw, lower the closed gripper, then withdraw using arm readings. This sequence, speed limits and candidate selection are hand-written. The shared 5,244,250-parameter [motor model](../multimodal/motor.md) uses the same arm schema as in the [cube experiment](kinetic.md). It predicts short-range motion to refine a proposed command three times. The switch model and optical front end are separate from the network.

On observing a new picture, compare it to stored votes only on the lights predicted to change for the intended press. If they favor a change or tie, propagate those votes through the learned effect. Otherwise keep the previous votes unchanged. Add the new votes. This is one hypothesis per event. It cannot infer arbitrary unrecorded actions. If the current board seems to match the goal and the environment is still running, try successive one-light alternatives to the original goal in order of lowest absolute vote. Count these branches explicitly.

## Matched comparison

Use the [same 400 simulator starts](lights.md#protocol-fixed-before-the-full-board-evaluation) as the state study, five fixed tasks with 80 arm initializations each. All four policies use the same initial and target pictures and the same 1,000-command limit.

| Policy | Board estimate | Motion |
| --- | --- | --- |
| Carry | Update the previous evidence and add a new picture | Shared motor model |
| Single | Only the latest picture after withdrawal | Shared motor model |
| Initial | Observe once, assume every attempted press occurs | Shared motor model |
| Linear | Same as Carry | Proportional first proposal without learned refinement |

Primary comparison is Carry minus Single on success. Include commands charged at full cost for timeouts, extra events over the shortest solution, disagreements with the scoring state, repeated observations and goal alternatives. Use 20,000 paired draws within tasks, including a comparison to the simple gain. Record robot commands, instrument votes, image hashes and every event. Replay every episode from its seed without the policy and reconstruct every policy output using only its saved arm readings and optical votes.

The first pilot solved 20/20 development resets with 264 presses. A second test on another development arm initialization checked all four controllers including replay and policy reconstruction. The shared controller used 165 actions and the gain used 155. This is a follow-up on the same five boards that have already been evaluated with state inputs. A high score is not evidence of general performance on unstructured camera data.
## Results

**Carrying action effects through camera observations solved all 400 starts.** The gain over using the latest pictures alone was **33.50 points [30.25, 36.75]** on the same episodes. Four hundred starts correspond to just five distinct board tasks. The result is for a structured optical system with a programmed execution loop. The simple gain matched its success and needed fewer commands.

| Visual method | Solved | By task, of 80 each | Solved with minimum presses | Mean actions | Failed press attempts |
| --- | ---: | --- | ---: | ---: | ---: |
| Carry | 400 | 80, 80, 80, 80, 80 | 396 | 224.02 | 0 |
| Single | 266 | 18, 80, 80, 22, 66 | 242 | 492.77 | 46 |
| Initial | 383 | 74, 80, 76, 78, 75 | 381 | 256.19 | 7 |
| Linear | 400 | 80, 80, 80, 80, 80 | 396 | 212.10 | 0 |

Relative to Single, Carry saved 268.74 commands per episode [244.31, 292.40]. Relative to Initial, the gain was 4.25 percentage points [2.50, 6.25] and 32.17 commands [18.17, 47.68]. Linear saved 11.92 commands [11.39, 12.46] relative to Carry. Commands measure elapsed simulated control steps. They do not measure inference time or the number of lights that changed.

### What the robot corrected

Rig A misread 16 initial boards and B misread three goals. The sets overlap in one episode. All four methods began with 18 wrong plans and four wrong first presses. Carry completed all 18 cases and Initial completed two. In three runs the arm reached an estimated goal but the episode continued. The next attempt used an alternative for a low-confidence light in the goal image. Each of these runs used 28 presses on task 3 instead of 12. The fourth longer route took eight presses on task 1 instead of six. The other 396 used the theoretical minimum.

The 400 solutions required at least 5,280 presses in total. Both Carry and Linear used 5,330. In Single there were 4,930 incorrect visual board estimates at 14,127 decisions. A poor reading could cause a press that undid earlier work. No policy received a labeled switch event or its timing. The evaluator retained switch states and command numbers for scoring.

### Where did the additional commands go?

The learned motor used 38,420 approach commands, 26,640 descent commands and 24,549 withdrawal commands. The simple gain used 37,029, 23,174 and 24,638. Descents account for 3,466 of the 4,768 net additional commands. With the same nominal command cap, the measured descent averaged 13.40 mm per step for Carry and 15.04 for Linear, averaging across starts.

The gripper contact channel at the recorded moment of a change averaged 0.822 for Carry and 0.685 for Linear. Its ceiling was reached on 59.04% and 43.19% of changes respectively, weighting episodes equally. The simulator clips this signal to [0, 1]. It is a sample at the end of a control step, with no reading of the true peak inside that step. The slower approach provided no clear contact advantage. This phase analysis is exploratory.

[All 1,600 runs](press_results.csv) · [Comparisons](press_results.json) · [Motion details](press_motion.json) · [Scoring code](../../experiments/packing/press_report.py) · [Traces and votes](../artifacts/packing-press.json) · [Reproduction](../../docs/packing.md#visual-press-execution)

[Follow-up on 800 further boards](contact_switch.md#results) with the wrist motion limited by observed press heights and an independent 2 ms measurement of simulated button loads.
