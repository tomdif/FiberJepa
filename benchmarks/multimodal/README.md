# Fiber-JEPA Multimodal

**[Universal Fiber-JEPA v4, v5 & v6 (`Omni-JEPA`)](fiber-v4-v5-v6.md).** One single universal checkpoint with 100% pure-SSL front-ends (`fiber_v5_omni.pt` = `127.7M` trainable params, preserved bit-for-bit inside `fiber_v6_omni.pt` = `172.4M` params, zero task IDs) reaches **`1,996/2,048 (97.46%)`** on RGB-only held-out control (`PushT 95.51%`, `TwoRoom 99.80%`, `Reacher 99.22%`, `Cube 95.31%`), beats `WavLM-SOTA` and `CLIP ViT-L/14` on 5K SpokenCOCO (`43.38% a→r / 57.46% r→a`, `46.65% t→r / 60.63% r→t`, `98.65% a→t`), sweeps `CleanJepa Grid9` 6-for-6 (`94.33%` mean vs `DINO-WM 66.00%` from ONE universal zero-level-ID model), extends to Meta `V-JEPA 2` real-robot video (`DROID`/`LIBERO`/`CRIA`), and proves positive cross-modal transfer across 6-axis friction/touch/pressure (`CRIA`/`Shear`) and stereo contact acoustics (`SoundAct`, `0.9974` synchrony AUROC).

**[Universal Fiber-JEPA v2 and v3 (`FB-JEPA`)](fiber-v2-v3.md).** One single 10.09M-parameter universal checkpoint (`fiber_v3_s0.pt`, 100% from scratch) reaches `872/1,024` (`confirm`) and `859/1,024` (`joint`) on RGB-only image goals (`TwoRoom 512/512 = 100%`, `PushT 115/256`), `88.17%` SpokenCOCO `val` and `91.04%` zero-shot Flickr8k `audio→text` (`2.57%` `photo→text`), `34.1% / 56.8% / 38.8%` COCO 80-class probe mAP, zero forgetting across all 11 prior sources (`Speech 95.24%`, `CRIA 6.44 mm`, `DROID 6.45 cm`), and beats all baselines on `Outside` (208,747 test origins) and lighting-flicker `Quantile Clock`.

**[Start with the thirteen-source checkpoint](thirteen.md).** This 5M-parameter model improved image-goal success by 9.86 points on 1,024 new episodes and used both stereo sound and camera input. It lost 7.98 points on human speech to text retrieval. [Predict from a file](json.md) · [All results and controls](integration.md) · [Compare motor paths from one observation](trajectory.md) · [Seven-system motion experiment](motor.md)

[**A spoken pace and a silent example**](tempo.md#held-out-results) · Joint timing and language readouts improved a custom combination test by 11.46 points to 40.33%. A small model reading pixel changes tied. The [two missing language combinations](tempo.md#can-language-describe-both-attributes) benefited from teaching only one attribute at a time.

The longer walkthrough below uses the original eleven-source network. Each study links to the exact weights it used.

[Combine sight and speech](composition.md#results) · [Fresh colors and camera shifts](contrast.md#results) · [A common command map](potential.md) · [Fine turns on new speakers](radial.md#results) · [Turn a spoken command inside one predictor](geometry.md) · [Edit speed and smoothness with speech](modifiers.md#reserved-results) · [Do separate encoders find the same shapes?](independent.md#results) · [What changes with two descriptions per picture?](paired-descriptions.md#results-on-development-photos)

[Thirteen-source experiment](integration.md) · [Predictor and motor latency](timing.md#shared-predictors) · [Does a third input help training?](teaching.md#held-out-object-probe) · [When the scene and exact words compete](aspects.md#results) · [Visual and spoken object probes](teaching.md#development-check) · [Which recording belongs to the picture?](association.md) · [Try a photo and voice recording](predictor.md#rank-your-own-descriptions) · [Twelve-source weights](continuation.md) · [Restarting training](recovery.md) · [Two-GPU recovery](duplex.md) · [Robot instructions as speech and text](narration.md#development-results) · [Consistency on new cameras](relations.md#results) · [Time shifts and false alarms](reference.md#results)

[Model card](model-card.md) · **[Python interface](predictor.md)** · **[Read the held-out results](results.md)** · [Download and run the model](#run-the-released-checkpoint) · [Three-seed comparison](scores/shared.csv) · [Data and controls](#training-on-eleven-sources)

One checkpoint reads any available combination of two camera views, measured robot state, contact or force, previous commands, phone or watch motion, speech and text. A shared predictor answers questions such as “Which instruction describes this scene?”, “Where will this arm be in eight samples?” or “Which command sequence is most likely to move the object?” Each output includes an embedding. The numeric readout also estimates physical quantities.

[Predict from local files](json.md) · [Mixed inputs in one call](batching.md) · [Train on mixed inputs](mixed-training.md) · [Checking inconsistent inputs](agreement.md) · [Live sensor history](rolling.md) · [Timing protocol](timing.md) · [Model](../../fiber/multimodal/model.py) · [Command representation](../../fiber/multimodal/actions.py) · [Training objective](../../experiments/multimodal/objective.py) · [Voice and action](voice.md) · [Closed-loop image goals](goals.md) · [Learning from distant goals](practice.md) · [Fresh starts](reach.md) · [Data preparation](data.md) · [Tests](../../tests/test_multimodal.py)

This is a research model. The earlier [visual controller results](../shared/README.md) belong to different checkpoints. The setting here is predictive learning from recorded demonstrations, speech and simulated interventions. No hardware control claim follows from these data.

[Eleven-source evaluation plan](protocol.md) · [External phone transfer](external.md) · [Unfamiliar sensors](outside.md) · [Shared dynamics](dynamics.md) · [Four sizes](scale.md) · [Scaling to speech and photographs](caption-scale.md) · [Matched order and stability tests](interventions.md) · [First development results](development.md) · [First six development checkpoints](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-development.zip) · [Checksums and individual files](../artifacts/multimodal-development.json). Fetch with `python tools/artifacts.py fetch multimodal-development`. This archive contains eight- and nine-source experiments. It does not include raw footage or audio.

## Run the released checkpoint

[Download the 16.5 MB ZIP](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal.zip) · [Verified contents and SHA-256](../artifacts/multimodal.json) · [Example code](../../examples/multimodal.py) · [Adding natural speech and photographs](spoken.md) · [Retention study](continuation.md) · [Learning from multiple descriptions](concepts.md) · [Unseen collection](flickr.md) · [DROID instructions](droid-words.md) · [Spoken navigation](grabo.md) · [Fine motion](refinement.md) · [Sensor paths](paths.md) · [Robot language and motion](bridge.md)

Use the repository root, Python 3.11 or later and CPU PyTorch. This command downloads one trained network and the 64 simulated development groups. The demo needs no other datasets. Both the archive and the two payloads are verified before use.

```bash
python -m pip install -e .
python tools/artifacts.py fetch multimodal
python -m examples.multimodal
```

The example uses the final **4,436,016-parameter `unified_s0`** for every prediction. All 26,624 training updates use the same weights across eleven sources. Training is finished before inference. The text and audio encoders produce a continuous goal vector. A single mixed prediction call then handles the two rooms, the two sliding experiments and an optional phone history. No simulator output enters that prediction.

- The default instruction is **left**. Move the door while holding the command and start fixed. The network chooses programs 1 and 5, using zero-based indices. Both simulated moves end at (90, 156). The predicted endpoints are about (87.5, 157.1) and (85.1, 156.2).
- On the default sliding example, both motor programs have the same total. The model **misorders** their outcomes. It predicts about 33 and 39 mm. The simulation gives 40 and 25 mm. Use `--seed` to explore other cases. The two examples illustrate behavior, without estimating a success rate.
- To provide speech, use `--wav direction.wav` with a 16 kHz mono signed 16-bit PCM file up to one second long. For a typed direction, use `--room 1 --word up`. The evaluation uses horizontal instructions in even rooms and vertical instructions in odd rooms.
- To add a motion record, use `--motion phone.csv`. Supply 64 rows at 20 Hz, oldest first, without a header. The first three columns contain acceleration in m/s² including gravity. The final three contain angular velocity in rad/s. Use the axis conventions in [WISDM](data.md). Predictions outside the training distribution can be unreliable.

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

The eleven-source model covers one-second isolated words and 400 ms windows from synchronized stereo microphones. The text path reads 96 bytes per observation. The [caption extension](spoken.md) can group multiple observations into one query. Language pairings depend on the data. WISDM links human motion to written activity names. Speech Commands supplies real recordings and transcripts. LIBERO supplies simulated robot videos with task descriptions. DROID supplies recorded real motion without motor commands in the copy used here. SoundAct supplies synchronized stereo sound, wrist video and motion. CRIA supplies wrist video, arm and gripper measurements, force and torque, and logged controller setpoints. Additional time series come from physics simulations. No general conversation, free-form instruction following, or speech synchronized with real robot recordings is assumed.

[Four sizes on the full mixture](scale.md) · [Training on multiple workers](parallel.md) · [4,096 aligned examples in one update](gallery-memory.md) · [Long-history training](chunked.md) · [Training records](training/README.md) · [Gradient norm study](limits.md) · [Time-series extension](temporal.md) · [Alignment without negative pairs](sphere.md)

### Training on eleven sources

The eleven-source experiment uses one trainable parameter set. Front ends depend on the sensor format. Normalization statistics, the available channels and the sampling rate still come from the data provider. One update uses one source. A cycle contains 26 updates in a random order, including four batches of matched [TwoRoom interventions](voice.md#intervention-training). The larger training set does not introduce a task selector, an expert router or a wearable head. WISDM uses the same numeric path as an arm measurement and the same text targets as other retrieval tasks.

After [preparing the sources](data.md) and [the additional training interventions](voice.md#intervention-training), run the following from the repository root. Replace the local run name to preserve existing weights.

```bash
python -m experiments.multimodal.train --name my_model --motion --response --explore --reciprocal \
  --size small --steps 26624 --batch 128 --lr 0.0004 --seed 0 --report 256 --save 2048 \
  --clip 1 --probe 64 --media-cache scratch/media59 \
  --domains pusht tworoom reacher cube libero droid shear speech soundact cria wisdm
python -m experiments.multimodal.evaluate models/multimodal/my_model.pt --split dev
python -m experiments.multimodal.inertial_eval models/multimodal/my_model.pt --device cpu --split dev
```

`--media-cache` expands only the byte arrays to local storage, validates their checksums on reuse, and transfers the requested samples to the accelerator. Metadata, numeric arrays and training indices remain resident. Omit the switch to keep all arrays on the device. Allow about 25 GB of extra disk space. On an A100 the [matched batch check](storage.json) counted 24,556,987,916 bytes of resident data tensors versus 291,591,692 with staging. Three batches of 128 samples per source, including the intervention pack, agreed byte for byte. These totals exclude the model, optimizer, temporary batches and allocator overhead. They measure storage, not speed or end-to-end numerical equality of model fits.

```bash
python -m experiments.multimodal.storage_check --cache scratch/media59
```

`--clip` limits the global gradient norm before the optimizer step. `--probe 64` also records the change in the entire parameter vector divided by its previous norm at steps 1, 16, multiples of 64 and the final step. A small step does not establish useful learning. Check the held-out predictions too.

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
