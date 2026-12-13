# How much does the reference share?

We ran the authors' [four-task INTACT E5 Direct checkpoints](https://github.com/zju3dv/INTACT-JEPA/blob/d6e40c039f4c20f1d6e115fa6158e7d098000378/docs/PAPER_CHECKPOINTS.md) locally. The public panel gave **3,283 / 3,600** successes, one below the count implied by their per-fit table. The reference uses a common visual representation and four task-specific networks for prediction and control. This is the closest shared-encoder comparison we ran.

[Every first success](peer.csv) · [Protocol and per-fit totals](peer.json) · [Parameter hashes](peer-size.json) · [Recorded commands](../artifacts/shared-peer.json) · [Local adapter](../../experiments/shared/peer.py)

## The two evaluations

Both use the same frozen model family with training seeds 0, 42 and 3072, 25 commands between observations and 50 commands in total. We used the [existing evaluation harness](../../fiber/evaluate.py), including its reset and success criteria. The actor uses the published horizon of five blocks, each with five commands.

* **Continuation** uses the [original public draws](../standard/official.csv), 100 each for evaluation seeds 0, 1 and 42 per task. The policy can read up to five pre-start actions, left-padded at episode boundaries. The 1,200 draws contain 1,199 distinct starts. The reference authors call this the official LeWM protocol.
* **Cold start** uses the [same source draws](../standard/native.csv) as our 50-case native evaluations, with five zero commands at reset. This is a local sensitivity test using the same policy trained for continuation. It is separate from INTACT's [history-free E1 ablation](https://github.com/zju3dv/INTACT-JEPA/blob/d6e40c039f4c20f1d6e115fa6158e7d098000378/docs/RESULTS.md). Different starts and history mean that subtracting the two rates would not isolate the effect of history.

| Environment | Continuation by 25 | By 50 | Authors' by 50, implied | Cold by 25 | By 50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TwoRoom | 691 | 734 / 900 | 734 | 119 | 124 / 150 |
| Reacher | 596 | 875 / 900 | 875 | 64 | 144 / 150 |
| Cube | 871 | 900 / 900 | 900 | 104 | 125 / 150 |
| PushT | 663 | 774 / 900 | 775 | 83 | 99 / 150 |
| All | 2,821 | 3,283 / 3,600 | 3,284 | 370 | 492 / 600 |

Every task total by training seed matched the published table after rounding to counts except PushT. In seed order, our PushT totals were 254, 259 and 261 against 255, 260 and 260 per 300 draws. The aggregate difference of one does not imply that exactly one episode changed. No individual upstream action traces were used to adjudicate it.

## Weights and computation

In each fit, the encoder (5,501,376 parameters) and projector (792,768) have identical parameter hashes across all four checkpoints. The action encoder, forward predictor, prediction projector and inverse actor each have four different sets of weights. The [counter](../../experiments/shared/peer_size.py) reconciles each shard against the instantiated model's parameter count and deduplicates identical components.

| Convention | Parameters |
| --- | ---: |
| One loaded TwoRoom, Reacher or PushT checkpoint | 21,144,386 |
| One loaded Cube checkpoint | 21,175,286 |
| Four tasks in one fit, shared parts counted once | 65,726,012 |

The larger number describes all unique learned parameters needed to serve the four tasks. A single request uses one task's weights. The smaller numbers include the entire loaded network. Actual per-call computation depends on which parts run.

## What is comparable?

The [paper runtime](https://github.com/zju3dv/INTACT-JEPA/blob/d6e40c039f4c20f1d6e115fa6158e7d098000378/paper_runtime/README.md) uses a different actor layout from [single-task INTACT E1](../standard/README.md). We check the frozen runtime digests, configuration digests and all 12 model hashes. We instantiate the ViT-Tiny/14 encoder with Transformers, load weights strictly and call the released `get_action` method directly. We use math attention, ImageNet pixel normalization, full-dataset per-actuator scaling and no CEM. Our run batches ten starts. It does not execute the authors' entire training or evaluation pipeline.

We pass the returned controls to the environment without adding a clamp. A component exceeded 1 in magnitude by more than 0.000001 in 159 continuation and eight cold trials, all in TwoRoom or Cube. The [record](peer.json) gives counts and extrema. Each environment retains its own action handling. A local result under the same grade can still differ in training data, preprocessing, feedback frequency and compute. In particular, **do not compare these public numbers to validation scores**.

## Verify or rerun

```bash
python -m experiments.shared.published
python -m experiments.shared.peer_size
python tools/artifacts.py fetch shared-peer
python -m experiments.shared.published --raw
```

For simulator reruns, follow the [standard setup](../../docs/standard.md#environment-and-data). The INTACT release script checks its archives. The weights stay under their upstream terms and are excluded from our download. Use a new output directory to avoid reusing any previous records.

```bash
source scripts/env.sh
python tools/checkout.py INTACT-JEPA
bash research/INTACT-JEPA/scripts/download_paper_checkpoints.sh all "$PWD/scratch/e5"
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m experiments.shared.peer --dest results/e5-new
python -m experiments.shared.peer_size --root scratch/e5
```
