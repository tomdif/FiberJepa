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

## What improved in practice?

**The extra trajectories raised success on turns with a return by command 25 from 46 to 78 out of 192.** At the slower camera rate, the same comparison went from 26 to 59. The largest gain came from learning the outcomes of different pushes, including those that disturbed the object. Simply showing the learner more of the large turns in the original archive had a lower overall score than leaving the data alone.

[Every first hit](practice.csv) · [Per-source scores and paired changes](practice.json) · [6,912 command sequences and replay checks](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-hindsight-practice.zip) · [Manifest](../../artifacts/unified-hindsight-practice.json)

Each row contains the same 128 archive and 256 generated practice cases, repeated for three fits. All models have 641 forecasts per decision, the [32 curved options](../curves/README.md) and [finalist checks](../uncertainty/README.md). A miss costs 90 moves for the mean. All 2,304 control first-hit times reproduced the earlier comparison.

| Moves per image | Proposal training | By 25 | By 50 | By 75 | By 90 | Mean moves |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 5 | Original | 817 | 1,003 | 1,003 | **1,113** | 36.59 |
| 5 | Rebalanced | 826 | 990 | 991 | 1,096 | 36.88 |
| 5 | Added rollouts | **880** | **1,007** | **1,008** | 1,109 | **35.09** |
| 10 | Original | 746 | 754 | 785 | 1,079 | 45.78 |
| 10 | Rebalanced | 745 | 754 | 785 | 1,069 | 45.89 |
| 10 | Added rollouts | **795** | **800** | **829** | **1,097** | **43.28** |

At five moves per image, the new data recovered 122 early misses and lost 59 previous successes. By 90, 32 gains and 36 losses left it down four. With ten moves per image the net gains were 49 by 25 and 18 by 90. The [selection rule](design.md#practice-decision) weights both data sources equally and both camera schedules together. The added rollout condition (`hindsight`) scored 18,723 points versus 18,356 for the original and 18,203 for rebalancing. It advances to the [search comparison](../secants/design.md). These repeated practice cases do not measure generalization.

The first attempt to assemble this report looked for command files in the checkpoint manifest and stopped at a missing key. The [loader](../../../experiments/shared/search_practice.py) now reads the separate action manifest. Both practice ledgers were rebuilt from the original traces, with no change to a policy, action or grade.

## Trained models

[All six new checkpoints](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-hindsight.zip) · [Original three checkpoints](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-proposals.zip) · [Pairing, initialization and fit records](fits.json)

Each checkpoint has 3,588,993 parameters and can run alone. The [audit](../../../experiments/shared/loop_bench.py) checks the archive hashes, every retained weight, the batch schedule and the common initialization of the six new learners within each seed. Run the following after restoring the weights.

```bash
python -m experiments.shared.loop_bench weights
python tools/artifacts.py fetch unified-hindsight-practice
python -m experiments.shared.loop_bench report --raw results/shared/hindsight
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
