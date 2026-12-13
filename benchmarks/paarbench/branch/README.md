# Branch learns which push leaves a way forward

Imagine two ways to move a block. The first gets very close to the goal but traps the fingertip between the block and a wall. The second leaves a small gap to the goal and room to finish the push. Branch predicts the **quality of the moves still available** after taking each option.

[Live test protocol](protocol.md) · [Registration](registration.json) · [Networks](../../../fiber/branch/) · [Training and evaluation](../../../experiments/branch/) · [Original motion forecasts](../orbit/README.md)

**Result.** On 1,600 fresh regular starts the new opening choice improved success by command 10 from **79.13% to 80.94%**. The gain of 1.81 percentage points fell short of our 2-point target. The difference was near zero by command 25. [See the simulator results](#fresh-simulator-results).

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

## Fresh simulator results

[54,250 trials](fresh.csv) · [Candidate hashes](fresh-receipts.json) · [Curves and paired comparisons](fresh.json) · [Actions, image hashes and grade records](../../artifacts/branch-fresh.json)

We used every registered source and method. The regular panel has 400 new episodes from each of T, L, Z and +. Shift has 50 each of the bar, small tee and square. All versions start from the same images with identical first proposals. The bank chooses from the original predictions. Each trained rule uses three selector fits and the same frozen motion model. A rule beginning with `open_` selects only the first five actions. The bank chooses the remaining actions. Each test continues to 100 and counts the first joint success at five-command intervals. Tables average each fit equally. Repeats of the same start count as a single unit of evidence.

| Selection rule | Regular by 10 | By 25 | By 100 | Shift by 10 | By 25 | By 100 |
|---|---:|---:|---:|---:|---:|---:|
| `bank` | 79.13% | 90.19% | 98.19% | 50.67% | 68.67% | 96.67% |
| `open_embed` | 80.94% | 90.27% | 98.10% | 51.56% | 69.33% | 95.56% |
| `open_point` | 79.04% | 89.54% | 97.92% | 50.00% | 67.78% | 94.44% |
| `open_direct` | 78.96% | 89.77% | 97.77% | 52.67% | 70.22% | 96.22% |
| `embed` | 81.04% | 89.90% | 97.27% | 51.56% | 66.89% | 90.22% |
| `open_single` | 79.31% | 90.08% | 98.00% | 50.44% | 69.33% | 95.56% |
| `open_motion` | 75.44% | 88.21% | 97.67% | 46.22% | 65.78% | 94.22% |
| `open_instant` | 72.42% | 87.33% | 97.73% | 43.33% | 63.78% | 93.11% |
| `open_branch` | 80.42% | 90.33% | 97.92% | 52.00% | 69.33% | 95.56% |
| `point` | 79.42% | 88.98% | 96.71% | 50.67% | 67.78% | 88.00% |
| `direct` | 79.02% | 89.56% | 97.83% | 52.00% | 70.44% | 94.00% |

### Did the forecast help?

The opening embedding reached 3,885 hits in 4,800 attempts by command 10. The bank hit on 1,266 of 1,600 starts. We reuse its one outcome for each fit of the learned selector. Gains and losses count paired attempts. The intervals resample the 1,600 whole sources within shapes, with 98⅓% coverage per comparison.

| Opening embedding against | Gains | Losses | Net by fit (0, 42, 3072) | Gain in points | Adjusted interval |
| --- | ---: | ---: | --- | ---: | --- |
| Bank | 248 | 161 | 26, 34, 27 | +1.81 | +0.25 to +3.40 |
| Direct outcome ranker | 229 | 134 | 40, 36, 19 | +1.98 | +0.88 to +3.10 |
| Nominal target only | 215 | 124 | 32, 42, 17 | +1.90 | +0.88 to +2.96 |

All three intervals exclude zero. **The registered decision was negative** because the bank comparison also required a point estimate of at least +2.00. The comparison with the nominal target changes both the target neighborhood and compression. It does not distinguish their contributions.

By 25, the opening rule had 77 gains and 73 losses against the bank, +0.08 points [−0.67, +0.85]. By 100, the difference was −0.08 [−0.60, +0.44]. On Shift the gain by ten was +0.89 [−4.44, +6.44]. All three are descriptive 95% intervals. Using the embedding repeatedly **lost** 0.92 points by 100 on regular shapes and 6.44 on Shift. Predicting which opening leaves a good second move is useful for a short deadline. It did not reliably improve recovery later in the episode.

## Original public draws

[13,650 trials and archived reference](public.csv) · [Candidate hashes](public-receipts.json) · [Full analysis](public.json) · [Run archives](../../artifacts/branch-public.json)

The public study reused 600 regular draws from 548 sources and 450 Shift draws from 411 sources. We matched the upstream reference to the same starts. All public results are descriptive. The [published AdaJEPA v2 records](../upstream.csv) involve different training, sensors, planning, supervision and compute. Our selector comparisons use a fitted motion predictor with supervised labels and a known shape catalog. This is an independent evaluation and carries no official leaderboard rank.

| Selection rule | Regular by 10 | By 25 | By 100 | Shift by 10 | By 25 | By 100 |
|---|---:|---:|---:|---:|---:|---:|
| `bank` | 78.83% | 88.50% | 97.67% | 46.67% | 68.67% | 94.67% |
| `open_embed` | 80.22% | 89.28% | 98.17% | 48.44% | 69.41% | 94.37% |
| `open_point` | 79.72% | 89.00% | 97.56% | 48.44% | 68.89% | 93.48% |
| `open_direct` | 78.94% | 89.50% | 98.39% | 47.63% | 69.04% | 92.44% |
| `embed` | 80.44% | 88.72% | 97.44% | 48.96% | 68.89% | 90.89% |
| `adajepa_v2` | 10.67% | 51.17% | 69.67% | 6.00% | 26.89% | 40.89% |

## Reproduce

The following verification uses the compact evidence already in the repository.

```bash
python -m experiments.branch.audit
python -m experiments.branch.validation
python -m experiments.branch.study check
python -m experiments.branch.results pilot
python -m experiments.branch.results fresh
python -m experiments.branch.results public
```

For independent controller runs follow [Orbit's simulator setup](../orbit/README.md). We used the pinned PAARBench version with its Python 3.9 environment alongside a separate PyTorch 2.8 environment for the controller. The two exchange pixels and commands. A policy cannot read outcomes from the connection. Fetch the motion checkpoint and the 21 selector weights with the archive tool.

```bash
python tools/artifacts.py fetch orbit-controls branch-models branch-points branch-pilot
python -m experiments.branch.study check --weights
python -m experiments.branch.validation --root results/branch/validation
python -m experiments.branch.results pilot --root results/branch
python tools/artifacts.py fetch branch-fresh branch-public
python -m experiments.branch.results fresh --root results/branch
python -m experiments.branch.results public --root results/branch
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
