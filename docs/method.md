# How Fiber-JEPA chooses a path

An arm can move to the right of a cup by passing behind it or by pushing straight through it. The hand may finish at the same location either way. The cup will not. A controller can use what it knows about free hand motion to narrow the action search, then spend prediction capacity on the interaction.

The [CPU demonstration](../fiberjepa/demo.py) isolates that geometry. The [Push-T Pro model](../fiber/pro/model.py) adds learned contact dynamics. Other branches change the representation, supervision and plan duration to match their tasks.

## 1. Identify the response to actions

Let $c_t$ be a controllable visual feature, $u_t$ the command and $K_j$ a matrix mapping one command to a feature increment at lag $j$. The free-motion approximation in row-vector notation is

$$
\Delta c_t \approx \sum_{j=0}^{L-1} u_{t-j} K_j.
$$

In Push-T Pro, $c_t$ is the pusher center in the image, measured in camera pixels. The response has three taps and each tap is a two-by-two matrix. The [cache builder](../scripts/pro_cache.py) selects visible training observations away from the block and the table edge. The [estimator](../fiber/anchor.py) uses iteratively reweighted least squares. A large residual reduces that sample's influence in the next fit.

Stacking the increments over $H$ steps and summing gives an affine prediction for the endpoint

$$
\widehat c_{t+H}=c_t+b(h_t)+aB,
$$

where $h_t$ contains the relevant past commands and $a$ is the flattened proposed sequence. The term $b(h_t)$ is motion already induced by the preceding commands. A stopped command stream can still have a nonzero offset.

## 2. Separate the endpoint from the path

For a requested endpoint $g$, define the residual displacement $d=g-c_t-b(h_t)$. All command sequences that satisfy $aB=d$ form the fiber. When the equation is feasible, the closest point on this affine set to a proposed path $a_0$ is

$$
a^\star=a_0+(d-a_0 B)B^\dagger.
$$

Here $B^\dagger$ is the Moore–Penrose pseudoinverse. A perturbation $v$ can change the path while preserving its predicted endpoint through

$$
v_{\parallel}=v-(vB)B^\dagger.
$$

For 25 two-dimensional actions and two independent endpoint constraints, there are 48 free directions. This is ordinary linear algebra. The research question is whether the separation helps learned prediction and control under a fixed planning budget.

```python
import numpy as np
import torch
from fiberjepa import Fiber

kernel = np.stack([np.eye(2), 0.3 * np.eye(2)])
response = Fiber(kernel, horizon=6)
history = torch.tensor([[[0.4, -0.2]]])
target = torch.tensor([[2.0, 1.5]])
guess = torch.zeros(1, 6, 2)
plan = response.project(guess, target - response.offset(history))
predicted = response.path(history, plan)
torch.testing.assert_close(predicted[:, -1], target)
```

### When the equation stops being exact

A rank-deficient response can reach only a subspace of targets. With actuator limits, the requested endpoint can also be infeasible. `Fiber.project` alternates a correction and a clamp when a bound is supplied. It does not certify convergence or feasibility. Check the residual for the returned plan. Contact, occlusion, inertia beyond the fitted history and errors in the visual measurements can all move the real endpoint.

## 3. Predict what a push changes

The Push-T Pro branch computes a six-value optical code with [color masks and image moments](../fiber/pro/optics.py). Second- and third-order moments resolve the directed orientation of the T. This front end assumes a known palette, scale and viewpoint. The learned model receives the code, the two previous actions and estimates of recent pusher and block movement.

The network maps 66 local geometric and temporal features to a 32-dimensional vector. The transition network also receives 16 action-conditioned features. It predicts two pusher corrections, a two-axis block displacement, a rotation increment and a residual in embedding space. The block's predicted displacement and rotation are attenuated when both the start and the proposed end are far from its silhouette.

| Stage | Source of information | Updated by gradient descent? |
| --- | --- | --- |
| Color masks and silhouette moments | Image geometry | No |
| Three-tap free response | Training commands and visual displacements | Fit by regression |
| Feature encoder | Current and future RGB-derived measurements | Yes |
| Action-conditioned update | Current measurements, history and candidate command | Yes |
| Planner score | Predicted block motion, goal tolerances, control effort and geometry | No |

The [training loop](../scripts/train_pro.py) unrolls its own predictions without feeding future observations to the transition model. Actual future observations supply targets. For the standard configuration, the loss is

$$
\mathcal{L} = \mathcal{L}_{motion} + 0.55\,\mathcal{L}_{embed}
+0.10\,\mathcal{L}_{variance}.
$$

- **Motion.** A smoothed distance penalizes pusher and block positions and the error in the orientation unit vector. Rollout step $i$ receives a factor of $1/\sqrt{i}$.
- **Embedding prediction.** Smooth L1 with a transition point of 0.1 compares the predicted embedding with the shared encoder's output on future observations. Both branches receive gradients. There is no stop-gradient teacher.
- **Variance floor.** A hinge penalizes target embedding coordinates with standard deviation below 0.42 across the batch and time axes.

An exponential moving average of weights is saved for evaluation. It does not supply teacher targets during training. The matched training control sets the embedding coefficient to zero while keeping the encoder, motion head, variance term and planner. A tie in that experiment limits the claim we can make about the direct agreement loss.

## 4. Plan and replan

The Push-T Pro task scores the block, so it has no required final pusher position. The [search implementation](../fiber/pro/search.py) uses a related construction. It draws **entire image-space paths** through approach points and possible contact locations. It inverts the learned free-motion operator, including command history, to turn those paths into initial action candidates.

1. Draw 144 approach-and-stroke plans. Add 48 proposals based on the previous plan.
2. Roll out the model for 14 actions per candidate. Evaluate predicted position, angle, potential settling, boundary violations, effort and the quality of the approach.
3. Retain eight candidates. Generate smooth refinements using six cosine modes and score a second population of 192.
4. Execute the first command of the best plan. Read the next image. Reuse the remaining plan as a starting point. If progress stalls, temporarily aim at an alternate target.

Box constraints and the refinement step can change endpoints. The exact affine identity from section 2 applies to the unconstrained free-motion construction. The benchmark result includes the full system above.

![Predicted outcomes for three controlled paths](assets/paths.svg)

The [figure generator](../tools/plot_paths.py) projects three hand-chosen candidates onto a common endpoint and feeds them to the released seed-0 network. This isolates the geometric idea from the policy's full search. The solid shapes show predictions. The curves show free motion. The distances are measured in the 224-pixel camera frame.

## 5. What changes across tasks

| Task | Representation and control strategy |
| --- | --- |
| [Contour](../fiber/contour/controller.py) | Correct the perspective from the board edges, infer two rectangles from the goal and measure contacts in a frame from the pusher to the object. Charge for entering after the last possible start of a hold. |
| [Standard PushT](../fiber/posterior.py) | Use motion proposals, independent contact prediction and coverage of ambiguous pusher goals. Standard scoring includes the pusher. |
| [Reacher](../fiber/reach.py) | Estimate joint positions from images, predict where the arm will coast and correct the landing. |
| [TwoRoom](../fiber/room.py) | Predict visual motion and rank routes. The longer [grid variant](../fiber/grid.py) models local wall interactions. |
| [Single Cube](../fiber/neural.py) | Learn both the controllable coordinates and remaining representation from RGB. Five primitive commands form one model step. |
| [Multiple cubes](../fiber/multi/bench.py) | Track objects, plan the order of rearrangement and use a learned or analytic arm response. The main protocol exposes arm proprioception and target coordinates. Training includes state supervision. |
| [DROID](../fiber/droid.py) | Predict a Cartesian path from a pair of observations. Compare with a recorded demonstration offline. There is no closed-loop robot trial. |

For a worked example, start with [the CPU demo](../examples/paths.py). For the data and exact hyperparameters, see [training and evaluation](push-t-pro.md). For adjacent research questions, see [related work](related-work.md).
