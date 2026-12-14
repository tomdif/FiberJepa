# Fiber-JEPA Multimodal · thirteen sources

One saved network can answer different questions about the same observation. It can predict a missing recording, estimate a future measurement given a sequence of actions or suggest actions given a desired image. This card describes **`fiber13_s0`**, the default model for `fiber-jepa predict`.

[Download 19 MB](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-thirteen.zip) · [Hashed manifest](../artifacts/multimodal-thirteen.json) · [Local files](json.md) · [Python API](predictor.md) · [Comparison with controls](integration.md) · [Cite Fiber-JEPA](../../CITATION.cff)

## Run on CPU

Use a checkout of this repository, Python 3.11 or 3.12 and PyTorch. The example asks about a sliding object and a room crossing in one batch. The download is verified before inference.

```bash
python -m pip install -e '.[unified]'
python tools/artifacts.py fetch multimodal-thirteen
fiber-jepa predict examples/forecast.json --compact
```

| Property | Value |
| --- | --- |
| Author | Thomas DiFiore |
| Checkpoint | `models/multimodal/fiber13_s0.pt` · 20,105,193 bytes |
| SHA-256 | `75ad8ba11c7f68990e75f2a7db3aced71c9e47cb0161af004c2ec2320c45949b` |
| Parameters | 4,998,714 · 19.07 MiB for FP32 parameters |
| Architecture | 12 memory slots of width 192, six attention heads, four mixer layers, two decoder layers, 128 coordinates per target embedding |
| Intended use | Offline prediction, simulation, ranking candidate actions and testing cross-modal transfer |
| Terms | [MIT for original software and weights](../../LICENSE) · [Report and data notice](../../NOTICE) · [External materials](../../THIRD_PARTY.md) |

## What is shared?

Cameras, microphones, text and numeric measurements have input transforms. They all feed the same scene memory and predictor. Requests identify a target type and its time. The model can receive a goal embedding and, for appropriate inverse queries, differences in the corresponding memory slots. The ordered projection preserves differences among paths with the same mean. Later commands cannot inform an earlier forecast. See the [model](../../fiber/multimodal/model.py) and [batching contract](batching.md).

The caller supplies times, sensor masks, physical conventions and units. Two cameras can be represented. Raw audio needs the corresponding speech or stereo frontend. A mix of inputs that is legal to pass to the model may never have occurred during training. Numeric forecasts without a goal can invoke a shared correction. The model has no benchmark identifier or bank of per-task predictors. Calibration depends on the measurement system. The number and arrangement of channels may reveal the dataset.

## Training

The [first eleven sources](data.md) include PushT, TwoRoom, Reacher, single-cube play, LIBERO, DROID, a simulated sliding pad, Speech Commands, SoundAct, CRIA and WISDM. [SpokenCOCO](continuation.md) adds photographs with human speech and text. [BridgeData](narration.md) adds robot clips with written descriptions and synthetic readings. This recipe uses labels, simulator measurements and demonstrations along with joint embedding prediction. Modalities are only aligned where the data supply a connection.

Start from the [twelve-source continuation](../artifacts/multimodal-twelve.json). Add temporal features and signed path areas. Mix earlier examples, caption pairs, goal practice and robot descriptions for 15,600 updates. Two subsequent shared numeric stages use 12,288 and 6,144 updates on a frozen backbone. The [training plan](integration.md#fixed-fits) and [complete registry](frozen/integration.json) cover every control. The selected file is seed 0, fixed before evaluation.

## Where it works and where it fails

| Same checkpoint | Observation |
| --- | --- |
| [Voice and camera](integration.md#what-survived-joint-training) | Chose 1,011 of 1,024 spoken paths correctly. Four words, eight choices per decision. |
| [Image goals](integration.md#can-the-same-weights-reach-the-image) | Reached 758 of 1,024 goals in simulation by 50 commands. Repeating the mean reached 762. |
| [Real event sound](integration.md#what-survived-joint-training) | Mean wrist error 2.82 cm with stereo versus 3.50 cm muted across 32 recordings. |
| [New descriptions](integration.md#robot-descriptions) | Ranked the matching spoken description first on 5.12% of Bridge clips with new wording and 1.06% on the separate DROID collection. |
| [Forgetting](integration.md#what-did-the-new-training-cost) | Human speech to text retrieval on SpokenCOCO fell from 70.98% to 63.00%. |

This is a research prototype. It returns measurements and embeddings, with no general-purpose dialogue, language generation or autonomous execution interface. Speech in the robot-description study is read aloud after recording. The experiments do not establish reliable free-form instruction following, real robot control or safety. The [packing planner](../packing/README.md) and [visual controller](../shared/README.md) are separate systems with different inputs and weights.
