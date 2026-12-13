# FiberOne

[Results for all three training conditions](one/README.md) · [Weights and replays](../../benchmarks/artifacts/shared-one.json)

**Can the model learn which path will move the object without being told which object to look for?** In the [first pooled experiment](README.md), the pusher reached its own target in all seven extra pushing failures. The block did something else. FiberOne learns from pairs of paths that have the same total command but can move objects differently.

[One network](../../fiber/shared/one.py) · [Feedback rule](../../fiber/shared/control.py) · [Joint loss](../../experiments/shared/joint.py) · [Data boundaries](design.md) · [Tests](../../tests/test_one_model.py)

## What is shared across tasks?

One 4,502,090-parameter checkpoint contains the image encoder, history encoder, forward predictor, inverse controller, path generator and visual measurement predictor. There is one version of each component for all four environments. The number of parameters includes parts inactive under some ablations. It excludes fixed buffers such as the 24 RGB centers.

* **See the scene.** A CNN reads the current and goal images. Soft visual landmarks summarize positions and spread. A second view uses a color palette fitted to 192 random training frames from each environment. For each color it measures mass, center, covariance and two components of angular asymmetry. That is 192 visual features with no object labels. A residual connection allows the encoder to use these measurements.
* **Propose a route.** The inverse controller estimates the total command needed and proposes moves in groups of five. It sees the remaining time. The plan shortens after each group. With no earlier controls available, the first history is zero.
* **Change the approach.** A conditional flow model learns how demonstrated paths vary around their mean. Noise and all velocity updates have their mean removed on the active part of the sequence. The net movement comes from the inverse controller. The path generator can change the approach, speed or turn while respecting that total.
* **Predict the consequences.** The forward model predicts the next visual representation after each five-command block. We can compare the final prediction with the encoded goal or also compare predicted image measurements. The action head never receives a simulator state, object mask, scene ID, success flag or planned sequence from a demonstration.
* **Check what actually happened.** After the robot acts, the new image reveals the discrepancy between predicted and observed motion. That difference and the executed commands enter the next decision. There is no persistent state across episodes. A policy needing no prior demonstration commands can still learn from its own recent moves.

The [adapter](../../fiber/shared/interface.py) resizes uint8 RGB to 112 × 112 and pads an action history on the right with zeros. All candidate generation, scoring and selection use five coordinates. Only the final adapter discards unused coordinates. The model can still recognize a task visually or infer properties from action history. We do not claim the learned features are invariant to task.

## What defines a fiber here?

For a plan $u$ with $T$ actions, fix $b = \sum_t u_t$. Given a candidate $v$, solve independently on each actuator

$$
\min_{w} \|w-v\|_2^2
\quad\text{subject to}\quad
-1 \le w_t \le 1,\quad \sum_t w_t = b.
$$

The solution clips a common additive shift. We find the shift by 22 bisection steps. The proposal is feasible by construction. The direct proposal stays in the candidate set unchanged. The [tests](../../tests/test_one_model.py) check the sums at all five lengths, including controls stuck at the limits.

This preserves the endpoint of the model's linear command approximation. Inertia, contact and joint limits can change the real outcome. The model learns a nonlinear correction to its directly controlled coordinates and a separate prediction of the remaining 128 coordinates. Its learned [path sampler](../../fiber/shared/one.py) uses four Euler steps by default and fixed opposite noise samples, so a different batch order cannot change which noise a case receives.

## How does the model learn from two routes?

The first stage follows the [restricted training design](design.md). It uses 32,000 updates of 128 demonstration windows. The second stage adds **simulator interventions** to those demonstrations. It initializes from the first model and updates all learned weights for 16,000 more steps. Each step mixes 96 demonstration windows and 16 matched pairs, with equal representation across the four tasks. The totals below refer to the distinct training pool, before repeated draws.

| Task | Source episodes | Frames | Eligible 25-move windows | Paired starts |
| --- | ---: | ---: | ---: | ---: |
| TwoRoom | 7,642 | 699,785 | 470,525 | 8,192 |
| Reacher | 254 | 51,054 | 43,434 | 8,192 |
| Cube | 1,114 | 223,914 | 190,494 | 8,192 |
| PushT | 2,983 | 362,873 | 273,383 | 8,192 |
| Total | 11,993 | 1,337,626 | 977,836 | 32,768 |

For each selected training start the [collector](../../experiments/shared/pairs.py) runs two routes from a matched reset. One uses the demonstrated commands clipped to actuator limits. The other flattens them, reverses them or bends them smoothly, then restores the original sum. The model imitates commands from the demonstration stream only. For both simulated routes it predicts future representations and image measurements. Each route provides an observation after every five moves. This takes 1,638,400 extra simulated commands. The [checker](../../experiments/shared/pair_data.py) reconstructs the source windows and perturbations, verifies each saved command and records hashes of the images and controls. The simulator frames are regenerated locally and are excluded from the downloadable weights.

**Reset checks.** Simulator state is used only to set up and compare the paired starts. For collection, automatic Reacher resets at an intermediate success are disabled. Cube's native reset can leave different actuator values after the archived positions and velocities have been restored. Before collection on both sides we clear these values and the acceleration warm start and refresh the simulation. The other three collections began before this Cube-only change. The checked reset vectors must agree exactly. Rendered first images can differ by at most two RGB levels at any channel and less than 0.03 on average. We keep one starting image per pair. The ordinary control evaluations use the native grading and reset procedure.

**Learning the difference.** Let $z_A,z_B$ denote observed codes, and $p_A,p_B$ predictions from the same starting code under the two command sequences. Along with the loss on each prediction, one term penalizes the squared error between $p_A-p_B$ and $z_A-z_B$, scaled by a floor plus the observed squared difference. Another penalizes a prediction when it does not favor its own observation over the other by a margin proportional to the separation. We apply these terms at every predicted block. The targets for these relative losses are detached. We also supervise the difference in measured color moments. Training uses no success labels, pose labels or contact annotations.

Three refinement conditions help identify what matters.

| Condition | Same absolute visual targets | Relative losses | Future embedding loss during refinement |
| --- | --- | --- | --- |
| `paired` | Yes | Visual measurements and codes | Yes |
| `absolute` | Yes | None | Yes |
| `no_code` | Yes | Visual measurements | No |

All three inherit a model already trained to predict future codes. The last condition still predicts visual measurements, directly controlled coordinates and actions. It tests the marginal effect of the embedding loss **during refinement only**. The matched runs log probes of the sampled data stream. A probe sums a small slice of every batch. It is a consistency check, weaker than a cryptographic hash of the entire stream.

## A separate diagnostic

[Switch](../../experiments/shared/switch.py) uses the same 64 validation episodes per environment as the control study. Each route keeps the last five commands as well as the action sum. Four variants flatten, reverse, exchange halves or smoothly bend the first 20 moves. The [prediction test](../../experiments/shared/assignment.py) sees the initial image and candidate controls. Only after both forecasts does it encode the final images. We ask which of two assignments gives a smaller total prediction error. A tie earns half credit. A separate check gives just one goal at a time and asks which command sequence led to it. These tasks test the prediction of path effects. They cannot tell us how often an autonomous controller will find a successful path.

## Reproduce the training

Set up the [standard simulators and datasets](../../docs/standard.md#environment-and-data). Use a fresh checkout and generate the 112-pixel caches. Data collection and training here used an A100 with 80 GB. The default training configuration holds both RGB caches in device memory. Use the four collection processes only when the host can run four simulator workers. Serial collection is valid too.

```bash
source scripts/env.sh
python tools/artifacts.py fetch clear-models
for task in tworoom reacher cube pusht
do
    python -m scripts.small_rgb "$task"
done
python -m experiments.shared.palette
python -m experiments.shared.fit --variant full --seed 0
python -m experiments.shared.pairs
python -m experiments.shared.pair_data
python -m experiments.shared.refine --variant paired --parent-seed 0 --seed 0
python -m experiments.shared.compare --model models/shared/one_paired_0_0.pt
```

The palette and intervention receipt belong to the published run. A different renderer can change image bytes. To keep a local collection separate, generate a fresh receipt with `python -m experiments.shared.pair_data --write --receipt scratch/local-pairs.json` and pass `--receipt scratch/local-pairs.json` to the refinement command. Report any such change with the resulting weights.

For Switch, run `python -m experiments.shared.switch` and then `python -m experiments.shared.assignment models/shared/one_paired_0_0.pt`. These commands use development scenes only. They never open a reserved score file.
