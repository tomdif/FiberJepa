# More examples of returning after contact

[Design](design.md) · [Training-only source hashes](draw.json) · [Rendered outcomes](outcomes.json) · [Resampling and simulation](../../../experiments/shared/loop_sources.py) · [Network training](../../../experiments/shared/loop_fit.py) · [Audit and practice](../../../experiments/shared/loop_bench.py)

The first proposal learner saw [17 qualifying windows](../rare/README.md) at a horizon of 25. Altering the timing and exit of training examples produced **1,830 additional image pairs** with the same measured property. The 25-command subset is drawn from larger and shorter windows. All outcomes remain in the training pool, including cases where a return disturbed the object. No success label entered the data pipeline.

## What the encoder saw

Each fit measures the same 131,072 new rollouts. Qualification uses a visual turn of at least 120° with the directly controlled region returning within half the measured size of the other region. Both endpoints must give reliable estimates by the [previous definition](../rare/README.md).

| Fit | Reliable pairs | Large turns | Also a near return | Both, 25 commands only |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 130,705 | 20,699 | 11,180 | 1,830 |
| 42 | 130,706 | 20,712 | 11,178 | 1,830 |
| 3072 | 130,695 | 20,701 | 11,180 | 1,829 |

There are 33,218 generated training pairs at 25 commands. Multiple paths share starts and source episodes. These frequencies describe the generated training data. Performance needs a separate evaluation.

## Trained models

[All six new checkpoints](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-hindsight.zip) · [Original three checkpoints](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-proposals.zip) · [Pairing, initialization and fit records](fits.json)

Each checkpoint has 3,588,993 parameters and can run alone. The [audit](../../../experiments/shared/loop_bench.py) checks the archive hashes, every retained weight, the batch schedule and the common initialization of the six new learners within each seed. Run the following after restoring the weights.

```bash
python -m experiments.shared.loop_bench weights
```

## Reproduction

Use the [restricted training split](../design.md), training archives, original component fits, [palette](../palette.json), [feature caches](../../../experiments/shared/parts_cache.py) and [Unified fits](../unified.md). The generated RGB and archived reset vectors stay local. Keep the same simulator and rendering backend. The [initial check](design.md) explains why both images come from the new trajectory.

```bash
source scripts/env.sh
python -m experiments.shared.loop_sources resets
python -m experiments.shared.loop_sources prepare
python -m experiments.shared.loop_sources simulate
python -m experiments.shared.loop_features rebuild --device cuda
python -m experiments.shared.loop_features verify

for seed in 0 42 3072
do
    python -m experiments.shared.loop_fit rebalanced --seed "$seed"
    python -m experiments.shared.loop_fit hindsight --seed "$seed"
done
```

The collection splits into 64 groups. Use `--groups` to assign different groups to independent workers. The hash check requires original numerical precision. Training twice can produce different serialized weights. The rebalanced and simulated variants both replace 192 examples per eligible batch. A dedicated random generator for replacement keeps the other demonstration draws and network initialization paired. Both variants use the original coefficient scale.
