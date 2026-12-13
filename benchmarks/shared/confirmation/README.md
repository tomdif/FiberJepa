# Independent checks of the shared controller

**[Read the 164,352 verified results](results.md).** Five of eight registered comparisons supported an improvement. [Unified on the same 5,376 cases](../transfer/short.md) adds a separate 16,128 attempts.

[Protocol](protocol.md) · [Fixed image pairs and IDs](draws.csv) · [Sampling](../../../experiments/shared/sampling.py) · [Eight model controls plus two baselines](../../../experiments/shared/controls.py) · [Input checks](../../../experiments/shared/challenge.py) · [Run and replay](../../../experiments/shared/confirm.py) · [Analysis](../../../experiments/shared/confirm_report.py)

The public comparisons use familiar draws. This study reserves different episodes before fitting, and includes later archive episodes and new reachable PushT scenes. Read the [reset audit](../families.md) when interpreting results. There are 5,376 cases and three training fits per arm. All ten Fiber variants run on all eight panels. The external E5 reference also runs on the 1,024 generated cases, bringing the planned total to 164,352 trials.

The control policy receives RGB and its own history. The runner initializes the simulator separately, and verifies each start and goal frame against [the drawing record](draws.csv). After finishing a file it initializes fresh simulators, replays each recorded action without querying a model and checks the native success command. Each file has a companion replay receipt. An interrupted run can reuse a completed file only after replaying it. The programs do not choose models from intermediate scores.

## Frozen inputs

The [registration before scoring](https://github.com/tomdif/FiberJepa/tree/37c1543/benchmarks/shared/confirmation) fixes 30 training and evaluation files with distinct model hashes. The [additional controls](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-controls.zip) complete that set with 15 more fits and assemblies. All have [SHA-256 digests](../../artifacts/shared-controls.json). The [earlier Unified registration](../transfer/protocol.md) also calls for a separate descriptive check of the same 5,376 goals using the larger controller.

From the checkout root, verify the study alone or download all 30 weight files and reconstruct the tensor checks.

```bash
python -m experiments.shared.challenge verify
python tools/artifacts.py fetch shared-base shared-policy shared-replication shared-discovery shared-controls
python -m experiments.shared.challenge weights
```

## Earlier Cube episodes

Before scoring, we compared every Cube draw with 190 distinct episodes used earlier for the [pickup studies](../../hjepa/stride/README.md). None of the 64 reserved Cube sources recurs there. Of the additional 1,024 episodes, **35** occurred in an earlier study. Six were development episodes, 20 were reserved pickups and nine were public H-JEPA tasks. Nineteen are in the random half of the additional draw and 16 in the lifting half. None starts at exactly the same time, but 11 windows share at least one frame.

[All 35 matches](cube-history.json) · [Audit code](../../../experiments/shared/exposure.py) · [State matches in the archive](../../hjepa/split_h_cube.json)

The public window labels use local episode numbers 0–199. We identify the full-archive episode by matching three state sequences and check the 9,800 episode offset. The earlier studies used separate specialist models. Earlier evaluation of an episode is different from training on it. This audit covers these specific studies and cannot establish novelty relative to all prior experiments.

Keep every entry in the [registered comparison](protocol.md). After the complete study, also describe the 989 additional episodes with no source match, including the 493 random and 496 lifting examples separately. This supplementary check has no role in the primary decision. Run `python -m experiments.shared.exposure` to verify the intersections independently of any model score.

## Reproducibility

The [public policy](../policy.md) describes the environment and the three training stages. Install the four full archives and the [reference runtime](../peer.md), then prepare the case files using the [scene generator](../arrangements/README.md). The offline checks require no simulation.

```bash
python -m experiments.shared.sampling --offline
python -m pytest -q tests/test_shared_controls.py tests/test_shared_confirmation.py
```

With the simulation dependencies installed, use practice-only cases to exercise all four environments and the generated scene wrapper. No practice run writes to the confirmation directory. Run Fiber and the E5 reference in separate processes.

```bash
source scripts/env.sh
python -m experiments.shared.sampling
python -m experiments.shared.confirm smoke --seeds 0 --rules shared
python -m experiments.shared.confirm smoke --seeds 0 --panels generated --rules e5
```

Train the matching global and local controls with the caches used by the primary fit. Use the same seed at each stage. The `actions` fit removes explicit global prediction targets. The `velocity` fit omits the local future-code objective and variance penalty. The `plain` fit is the earlier direct action baseline. These controls still use visual supervision derived from the demonstrations and their actions.

```bash
for seed in 0 42 3072
do
    python -m experiments.shared.fit --seed "$seed" --variant actions
    python -m experiments.shared.fit --seed "$seed" --variant plain
    python -m experiments.shared.local_fit --seed "$seed" --no-code
    python -m experiments.shared.combine "models/shared/shared_full_${seed}.pt" --submodel velocity
    python -m experiments.shared.controls "$seed"
done
```

The clipping control executes the exact same candidate-generation, ranking and refinement code as the main controller. Three methods bind the projection call to clipping alone in private function namespaces. This avoids changing the deployed controller or other trials. Tests verify identical code objects, shape, original proposal and bounds, and that some alternative sums really change.

The registration step checks global training data identities, source digests, training lengths, every component tensor in assembled checkpoints, model settings, all input files, the scoring code and all 243 expected result paths. The command `python -m experiments.shared.challenge register` creates `lock.json` once before the first evaluation. Use the existing lock when reproducing registered results. The weights and the code that wrote each checkpoint must be present to verify training provenance. A new run from scratch may have different checkpoint digests and requires its own registration in a separate checkout.

```bash
python -m experiments.shared.challenge weights
python -m experiments.shared.confirm run
python -m experiments.shared.confirm run --panels generated --rules e5
python -m experiments.shared.confirm replay
python -m experiments.shared.confirm replay --panels generated --rules e5
```

The analysis checks the complete grid and file digests before reconstructing the compact first-hit ledger. It measures each of the 50 deadlines, keeps fits paired on each case, and resamples the original reset families for PushT. In the bootstrap implementation, clusters with identical sizes and sums of paired differences are equivalent. Combining them into a multinomial draw gives exactly the same sampling law as drawing their IDs with replacement. No individual member of a family is resampled separately.
