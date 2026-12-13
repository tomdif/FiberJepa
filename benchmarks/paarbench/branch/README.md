# Branch learns which push leaves a way forward

Imagine two ways to move a block. The first gets very close to the goal but traps the fingertip between the block and a wall. The second leaves a small gap to the goal and room to finish the push. Branch predicts the **quality of the moves still available** after taking each option.

[Live test protocol](protocol.md) · [Registration](registration.json) · [Networks](../../../fiber/branch/) · [Training and evaluation](../../../experiments/branch/) · [Original motion forecasts](../orbit/README.md)

## How the prediction works

1. **Propose paths.** The original Fiber construction turns a desired pusher path into actuator commands using a fitted response. A single frozen motion model predicts ten steps. Two rounds of 192 paths leave eight diverse options. Only the first five commands commit the robot.
2. **Explore the consequences in training.** In a simulator, try each opening, observe its result, propose eight continuations and replay both parts from the same reset. Check that the first five actions reproduce the initial branch exactly. No continuation or score from this process enters a live policy.
3. **Encode a set of outcomes.** For every opening, evaluate the immediate pose, average follow-up proximity and best available follow-up proximity around 21 related targets at five tolerances. These 315 values encode local possibilities. The training split alone supplies a 40-dimensional linear embedding retaining 99.59% of the field's variance.
4. **Predict before acting.** A 291,701-parameter network predicts this embedding and a motion correction from the observed scene, goal, proposed commands and frozen forecasts. It reconstructs three values at the requested goal and nominal tolerance. The score weights immediate proximity by 0.67, the mean by 0.19 and the best by 0.14, with a small motion term. The controller sees new RGB only after executing five controls.

This is a structured predictive target with privileged training rollouts. The target encoder is a fitted principal-component projection. The base motion model used supervised state changes. The experiment does not establish that pixel self-supervision alone learns control, or that the estimated set contains every physically possible continuation.

[H-JEPA](https://arxiv.org/abs/2610.06805) motivates looking farther ahead. [D-JEPA](https://arxiv.org/abs/2609.24749) shows why option selection matters. Our [cached D-JEPA comparison](../../decision/README.md) considered a fixed set of entire sequences. Branch asks what a **new planning decision after observing the consequences** can achieve. That specific design is what the controls below test.

## Training and validation

[28,800 decision trees](practice.json) · [All validation choices](validation.csv) · [Paired analysis](validation.json) · [15 trained networks](../../artifacts/branch-models.json) · [Six additional controls](../../artifacts/branch-points.json)

The optional training split supplies 7,200 videos of T, L, Z and +. Keep four windows per video, one spanning 25 steps and three spanning 5 to 25. Allocate 6,480 complete videos to fitting and 720 to validation. Training uses noisy pose measurements, the closest visually identical target orientation and privileged simulated outcomes. Validation uses the same convention. The true full-turn grade is used in the live simulator below. Identical command prefixes count once. The collected trees include 1,843,200 ten-command rollouts before duplicate removal.

For a common follow-up policy, validation asks if the chosen opening hits by five or the bank's highest ranked continuation hits by ten. Each selector is fitted three times. The original bank is repeated for a paired comparison. We use the same 2,880 windows for each fit. The last column allows a hindsight choice among the eight second moves, so it is an availability check only.

| First decision | By 5 | By 10, fixed continuation | By 10, best continuation |
|---|---:|---:|---:|
| Bank | 59.03% | 78.85% | 80.38% |
| Motion only | 60.56% | 78.97% | 80.10% |
| Direct outcomes | 60.42% | 80.44% | 81.99% |
| Direct with pairwise loss | 60.25% | 80.53% | 81.84% |
| Direct with pairwise and embedding losses | 60.23% | 80.37% | 82.03% |
| Embedding and motion | 60.50% | 81.06% | 82.49% |

The embedding gained 398 and lost 207 against the bank, **+2.21 points** [1.32, 3.10]. Against direct pairwise training it gained 257 and lost 211, **+0.53** [−0.06, 1.12]. These descriptive 95% intervals resample 720 whole videos 20,000 times. The training-time comparison cannot determine closed-loop success. The initial validation export used CPU inference on the Linux pod. On macOS one pairwise selector at fit 42 changed one choice with the same outcome. All success counts matched. The CSV encodes 1 for a hit by five, 2 for a new hit by ten using the default second choice, 3 for a hit only under another continuation and 0 for none.

## Live pilot

[All 3,300 attempts](pilot.csv) · [Opening proposal hashes](pilot-receipts.json) · [Comparisons and curves](pilot.json) · [Replay archive](../../artifacts/branch-pilot.json)

These are **development** scores on 200 regular and 100 shifted draws (50 bars and 50 squares) with fit 0. No small tee appears here. A prefix `open_` means only the opening push uses the learned selector. The original bank chooses all subsequent moves. Without the prefix, the selector is used throughout. The [protocol](protocol.md) defines every control, including `point`, which predicts only the three numbers used at the nominal goal. Every network has the same architecture and sampling schedule.

| Selector | Regular 10 | 25 | 100 | Bar and square 10 | 25 | 100 |
|---|---:|---:|---:|---:|---:|---:|
| `bank` | 155 | 177 | 198 | 34 | 62 | 91 |
| `embed` | 165 | 178 | 195 | 37 | 60 | 85 |
| `motion` | 146 | 172 | 193 | 36 | 58 | 92 |
| `single` | 159 | 179 | 195 | 38 | 60 | 91 |
| `direct` | 158 | 179 | 195 | 38 | 69 | 93 |
| `branch` | 157 | 179 | 196 | 37 | 60 | 88 |
| `instant` | 141 | 159 | 174 | 36 | 53 | 80 |
| `point` | 157 | 175 | 195 | 36 | 56 | 88 |
| `open_embed` | 162 | 184 | 195 | 39 | 58 | 93 |
| `open_direct` | 156 | 177 | 194 | 39 | 62 | 83 |
| `open_point` | 155 | 178 | 193 | 36 | 63 | 95 |

Repeated embedding choices reached 202/300 by ten but finished at 280/300. Using them for the opening alone reached 201 and 288 respectively. The bank scored 189 and 289. The final gap is a warning against assuming that a short-horizon estimator will recover from a long history of mistakes. The [fresh study](protocol.md) uses different source episodes and also evaluates the original public draws separately.

## Reproduce

The following verification uses the compact evidence already in the repository.

```bash
python -m experiments.branch.audit
python -m experiments.branch.validation
python -m experiments.branch.study check
python -m experiments.branch.results pilot
```

For independent controller runs follow [Orbit's simulator setup](../orbit/README.md). We used the pinned PAARBench version with its Python 3.9 environment alongside a separate PyTorch 2.8 environment for the controller. The two exchange pixels and commands. A policy cannot read outcomes from the connection. Fetch the motion checkpoint and the 21 selector weights with the archive tool.

```bash
python tools/artifacts.py fetch orbit-controls branch-models branch-points branch-pilot
python -m experiments.branch.study check --weights
python -m experiments.branch.validation --root results/branch/validation
python -m experiments.branch.results pilot --root results/branch
python -m experiments.branch.study collect --study fresh --out runs/branch
python -m experiments.branch.study collect --study public --out runs/branch
```

Use `replay` in place of `collect` to rerun stored commands. GPUs, drivers and arithmetic can change near-tied decisions. The simulator replays each trajectory in the same environment before reporting it. For new training, obtain the optional [upstream training data](https://github.com/ThomasWalker1/PAARBench/blob/0695d8e0649575ecc025a802a4ba0c9de0da4824/scripts/download_data.py) and use a separate checkout containing the Orbit motion baseline and no downloaded Branch weights. New weights will have their own digests.

```bash
python tools/artifacts.py fetch orbit-controls
python -m experiments.branch.practice --workers 6
for seed in 0 42 3072
do
  python -m experiments.branch.fit motion single direct branch embed --seed "$seed"
  python -m experiments.branch.targets fit --seed "$seed"
  python -m experiments.branch.audit --seed "$seed" --test motion single direct branch embed --save runs/choices
done
```

The target generation, selector and auxiliary objectives are available for inspection. The upstream training records and derived physics trees are excluded from the archives. The license for the simulator and data remains with the original providers.
