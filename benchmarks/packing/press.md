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
