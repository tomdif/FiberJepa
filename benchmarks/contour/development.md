# How the design was chosen

[All 76 development runs](pilots.csv) · [Pilot code](../../experiments/contour/pilots) · [54,880 attempts](https://github.com/tomdif/FiberJepa/releases/download/research-v1/contour-pilots.zip) · [Prospective protocol](protocol.md)

The controller was developed on two reusable samples. We also used a third set for engineering checks. Each row below is **one model fit**. The same trials appear in multiple comparisons, and many variants were tried. These numbers helped select a design. They cannot estimate its performance on unseen samples.

| Development comparison | Solved | Rate |
|---|---:|---:|
| Original, seed 0, first 16 pairs of draw 572923 | 132 / 640 | 20.63% |
| Estimate shape, approach faster, include an entry deadline | 244 / 640 | 38.13% |
| Substitute the moving contact frame trained on original play | 340 / 640 | 53.13% |
| Train on varied play and use relative orientation tracking | 446 / 640 | 69.69% |
| Add clipping correction, progress scoring and wider perturbations | 467 / 640 | 72.97% |
| Original, seed 42, 24 pairs of draw 33460029 | 216 / 960 | 22.50% |
| Varied play, progress cost | 733 / 960 | 76.35% |
| Same, with a steady conversion | 737 / 960 | 76.77% |
| Varied play, alternative timing cost | 744 / 960 | 77.50% |
| Contour, seed 0, 28 pairs of draw 572923 | 831 / 1,120 | 74.20% |
| Same, with a steady conversion | 830 / 1,120 | 74.11% |
| Same, with the alternative timing cost | 832 / 1,120 | 74.29% |
| Alternative timing cost with a steady conversion | 822 / 1,120 | 73.39% |

The `swept` pilots used a provisional method for measuring angle during play. They aligned the T-based angle to the initial contour and used the original T free-motion response. The final `contour` version uses multi-order relative orientation tracking during both play and execution. It fits its command response entirely on its own training observations. This avoids borrowing T training information when reporting the varied-play result.

## Reading the run names

The [development driver](../../experiments/contour/pilots/dev.py) accepts the `arm` column verbatim. A prefix before `:` selects a checkpoint family. No prefix means the Pro predictor. The `radial` prefix identifies the new contact predictor trained on the original trajectories. A suffix after `/` changes the proposal type. For portable file paths both separators become a hyphen.

- `shape` estimates the two rectangles. `lock` measures relative orientation against their goal. `radius`, `square` and `half` vary a correction to angular motion based on the measured radius of gyration.
- `rush` moves the waypoints earlier. `race` speeds them up further. `brush` and `sprint` explore alternatives to the original contact sampler. `reach` redistributes clipped commands. `bind` and `pathfit` test projection variants.
- `deadline`, `urgent` and `pace` use different costs for reaching the goal in time. `wide` increases perturbation size. `fresh` changes the initial warm candidates. `tri`, `quad` and `six` change how the search budget is divided. `grad` uses a gradient for refinement, adding computation.
- `base` invokes the published controller. `dummy` checks the unmodified behavior of the pilot wrapper. The selected production controller is a separate [implementation](../../fiber/contour) with the unused alternatives removed from the public policy interface.

The CSV records batch order, exact search configuration, training seed, draw, held successes and denominator. Use the [archive installer](../artifacts/README.md) to check all development scores from their stored poses without a GPU.

```bash
python tools/artifacts.py fetch contour-pilots
python -m experiments.contour.pilots.audit --traces results/contour-dev
```

To run an exploratory comparison in a separate checkout, prepare the [Pro environment](../../docs/push-t-pro.md#2-prepare-a-linux-environment), install the [Contour requirements](../../requirements/contour.txt), and fetch the relevant weights. Use `--save` only in a new results directory. The first 16 pairs of draw 572923 are a prefix of the 28-pair sample.

```bash
source scripts/pro_env.sh
python -m experiments.contour.pilots.dev base swept:shapelockrushreachpacewide \
  swept:shapelockrushreachpacewide/static swept:shapelockrushreachurgentwide \
  --seed 42 --draw 33460029 --n 24
```

To regenerate the early varied-play checkpoint from the archived `continuous` collection, also prepare the original `data/pro/kernel.npy` and use `python -m experiments.contour.train --mixed continuous --name swept --seed 42 --legacy-kernel` in a checkout without that fit. A new training run may differ numerically. Only the frozen weights are used to audit the reported experiment.
