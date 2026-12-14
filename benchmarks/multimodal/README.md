# Fiber-JEPA Multimodal

One checkpoint reads any available combination of two camera views, measured robot state, contact or force, previous commands, speech and text. A shared predictor answers questions such as “Which instruction describes this scene?”, “Where will this arm be in eight samples?” or “Which command sequence is most likely to move the object?” Each output includes an embedding. The numeric readout also estimates physical quantities.

[Model](../../fiber/multimodal/model.py) · [Command representation](../../fiber/multimodal/actions.py) · [Training objective](../../experiments/multimodal/objective.py) · [Voice and action](voice.md) · [Data preparation](data.md) · [Tests](../../tests/test_multimodal.py)

This is a research model. The earlier [visual controller results](../shared/README.md) belong to different checkpoints. The setting here is predictive learning from recorded demonstrations, speech and simulated interventions. No hardware control claim follows from these data.

[Development results and limitations](development.md) · [First six development checkpoints](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-development.zip) · [Checksums and individual files](../artifacts/multimodal-development.json). Fetch with `python tools/artifacts.py fetch multimodal-development`. This archive contains eight- and nine-source experiments. It does not include raw footage or audio.

## How the model works

1. A shared camera encoder reads both 64 × 64 views. A second convolutional front end reads a log-mel spectrogram and, where available, a plane of stereo cues. A text front end reads UTF-8 bytes. A single numeric adapter reads both values and channel masks for robot state, contact, force and previous actions. The type and observation time label each token. Neither the benchmark nor the task number is an input.
2. Learned slots attend to the visible observations. Self-attention operates on this fixed set of slots. A streaming inference path combines chunks with online softmax. Its accumulator size is independent of the number of input measurements. The timestamp origin must stay fixed.
3. A request names a target and a delay. For each request the predictor receives only the prefix of commands up to that delay. Requests can share the same scene representation. They cannot transmit a later command to an earlier forecast.
4. The model predicts a unit vector in a shared embedding space. The same encoder embeds the target independently. In training we match the two with a contrastive objective, cosine alignment and a penalty against underused dimensions. Both sides receive gradients. Text retrieval scores candidate strings with that same encoder. There is no fixed class head.
5. A common numeric readout predicts changes around the latest visible sensor value. Hidden coordinates have no residual connection. We train this readout on future state, physical contact and inverse action prediction. These auxiliary labels and the instruction and word pairings make the overall recipe partly supervised.

### What makes it a fiber model?

For a fixed horizon and command mean, many paths share a common integral. Each path is a point in the corresponding fiber. The zeroth coefficient is the mean. The next seven coefficients measure ordered, zero-sum variation along the path. The basis is complete for the trained horizons of one, four and eight commands. On longer paths it is a low-frequency approximation. A common command integral need not imply the same object motion.

The endpoint-only control zeroes all nonconstant coefficients. On the synthetic contact experiment, each pair has exactly the same starting measurements, motor integral, command multiset and final command. The motor returns to the same final position for both alternatives. The cart need not. The program compares these outcomes without camera input.

### Scope and scaling

| Initial configuration | Width | Layers in slot mixer | Slots | Prediction dimensions | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: |
| Micro | 96 | 2 | 8 | 96 | 932,032 |
| Small | 192 | 4 | 12 | 128 | 4,277,104 |
| Base | 320 | 8 | 16 | 192 | 16,824,496 |

For N tokens and L slots, the first attention operation forms L × N scores per head. Each subsequent mixer forms L × L. Candidate search can reuse the observation read and limit the number of plans per call. These cost properties do not guarantee good predictions for longer horizons or unseen sensor types.

The audio paths cover one-second isolated words and 400 ms windows from synchronized stereo microphones. The text path has a 96-byte limit. The two datasets with language have different pairings. Speech Commands supplies real recordings and transcripts. LIBERO supplies simulated robot videos with task descriptions. DROID supplies recorded real motion without motor commands in the copy used here. SoundAct supplies synchronized stereo sound, wrist video and motion. CRIA supplies wrist video, arm and gripper measurements, force and torque, and logged controller setpoints. Additional time series come from physics simulations. No general conversation, free-form instruction following, or speech synchronized with real robot recordings is assumed.

## Run locally

The core and audio feature extractor require PyTorch and NumPy. Run from the repository root. The example below checks shapes and exact causal behavior using random weights. It makes no accuracy claim.

```bash
python -m pip install -e '.[dev]'
python -m pytest -q tests/test_multimodal.py
```

```python
import torch
from fiber.multimodal import FiberJEPA, Signal

model = FiberJEPA().eval()
with torch.inference_mode():
    memory = model.observe({
        "state": Signal(torch.randn(2, 3, 3)),
        "touch": Signal(torch.randn(2, 3, 2)),
    })
    plans = torch.randn(2, 16, 8, 2).clamp(-1, 1)
    result = model.candidates(memory, [("touch", 4), ("state", 8)], plans)
    print(result.latent.shape)    # [2, 16, 2, 96]
    print(result.values[:, :, 1, :3].shape)  # [2, 16, 3]
```

To check the training loop without downloading any footage, run the generated contact task on its own. This short check exercises the same model, optimizer, checkpoint and evaluator.

```bash
python -m experiments.multimodal.shear
python -m experiments.multimodal.train --name check --domains shear --device cpu --precision fp32 \
    --steps 16 --batch 16 --repacked
python -m experiments.multimodal.evaluate models/multimodal/check.pt --domains shear --repacked
```

After [preparing the inputs](data.md), the original reference run uses one optimizer over the first eight sources. The training loop shuffles the sources within each 16-batch cycle. Restarts restore optimizer state and reconstruct sampling from the step and seed. The log retains every loss and pre-clipping gradient norm. An invalid update stops training.

```bash
python -m experiments.multimodal.train --name reference_small --size small --seed 0 \
    --steps 16384 --batch 128 --lr 0.0004 --report 256 --save 2048 \
    --domains pusht tworoom reacher cube libero droid shear speech
python -m experiments.multimodal.evaluate models/multimodal/reference_small.pt --split dev
```

Add `--resume` to the same training command after an interruption. Use a new name for an independent repeat. The local recovery file contains optimizer state. The final checkpoint contains only the model, calibration, fit settings and provenance. A test on a small CPU fit compares all tensors bit for bit across a simulated interruption. GPU runs can differ with hardware and runtime.

The ten-source configuration adds SoundAct and CRIA. Use the same optimizer over a 20-batch cycle. The speech encoder shares both convolution weights and the prediction space with the robot microphone encoder. For mono speech its spatial plane is neutral. Use `--domains` to select a smaller mixture. Selecting SoundAct enables the two-plane front end.

```bash
python -m experiments.multimodal.train --name multisensory --size small --motion --steps 20480 \
    --seed 0 --batch 128 --lr 0.0004 --report 256 --save 2048
python -m experiments.multimodal.evaluate models/multimodal/multisensory.pt --split dev
python -m experiments.multimodal.listening models/multimodal/multisensory.pt --split dev
```

### Two experiments on the shared predictor

**Preserving small changes.** A linear model can extrapolate very small displacements that an attention bottleneck loses. With `--response` the [numeric readout](../../fiber/multimodal/response.py) also receives the latest measured levels, two backward rates, two past commands and the requested command coefficients. The same decoder selects a mixture of 16 learned linear maps for every source, horizon and sensor. A missing interval invalidates the affected rates. Only the last three timestamps per stream are retained. A mask removes hidden values before constructing this path. An aggregate-only checkpoint permanently suppresses the nonconstant coefficients, including in this readout.

**Using the image when the same command leads somewhere else.** The [exploration data](voice.md#intervention-training) add four batches per cycle. A scene and a motor program vary independently. The loss includes the error in the predicted effect of each change. Compare with a model trained on the identical four-way examples with `--aggregate-only` to test the importance of ordered action coefficients. The two training variants have exactly the same number of parameters.

### Reciprocal prediction

With `--reciprocal`, the same output projection predicts additional targets. These include future sound, future contact and the latent representation of an entire action program in an inverse query. For two sensors observed together, encode each separately and ask each to predict the missing one at time zero. The program also asks a written word to predict an audio representation and a written instruction to predict a scene. Repeated captions share a candidate. The network never receives the paired target through another stream of the same query. These objectives require synchronized observations or labels for each trained pair. This is not training on every possible combination.

[Retrieval](../../experiments/multimodal/recall.py) measures whether the predicted embedding picks out its paired measurement from 32 different episodes. A second gallery uses four times within one demonstration, where appearance alone can be less informative. The sliding pad instead has two interventions per group. Exact ties share credit. [Microphone controls](../../experiments/multimodal/synchrony.py) change only the sound at every valid origin, including a deliberate within-episode time shift for diagnosis. That shifted input can be from the future. Only the aligned history is used to measure actual forecasting.

## Related work

[VL-JEPA](https://arxiv.org/abs/2512.10942) motivates predicting continuous language embeddings. [MJEPA](https://arxiv.org/abs/2606.25225) studies audio and video, and [U-JEPA](https://arxiv.org/abs/2611.41048) studies multimodal alignment. [LeJEPA](https://arxiv.org/abs/2511.08544) studies distributional regularization. Our variance floor is a simpler penalty. The fixed latent array draws on [Perceiver IO](https://arxiv.org/abs/2107.14795). The research question here is whether order-sensitive control prediction, masked sensory forecasts and retrieval can coexist in a small shared model. Related architectures already support multiple modalities.
