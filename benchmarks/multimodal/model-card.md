# Fiber-JEPA Multimodal Small

**One network predicts missing or future observations from a changing set of sensors.** It can compare future plans, find a matching recording or description and forecast numeric measurements. One call can serve different observations and questions across the batch. This card describes the primary eleven-source model released by Thomas DiFiore.

[Python interface](predictor.md) · [Example](../../examples/multimodal.py) · [Implementation](../../fiber/multimodal) · [Training](README.md#training-on-eleven-sources) · [Results](results.md) · [Data](data.md) · [Terms](../../NOTICE)

| Item | Released model |
| --- | --- |
| Checkpoint | [`unified_s0.pt`](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal.zip), 17,804,738 bytes uncompressed |
| File SHA-256 | `6af3e37e2c3aebc1c820ad62e8059b364dfa0ecdcd6911a87bef3e77e8ca4187` |
| Architecture | 4,436,016 parameters, 12 scene slots, width 192, six attention heads, four slot layers, two prediction layers, 128-dimensional embeddings |
| Training | 26,624 updates, 128 samples per step, seed 0, BF16 training with FP32 master weights, AdamW, global gradient limit 1 |
| Use | Research in multimodal and action-conditioned prediction, offline comparisons and simulated plan ranking |
| License | Original code and weights under [MIT](../../LICENSE). The source materials have [separate terms](../../THIRD_PARTY.md). |

## Try it

From the repository root with Python 3.11 or later and CPU PyTorch, use the following commands. The downloader verifies the checksums of the archive and contents. The example includes a decision where the model gets the order of two sliding outcomes wrong.

```bash
python -m pip install -e .
python tools/artifacts.py fetch multimodal
python -m examples.multimodal
```

For the Python API use `load_checkpoint` with the [file digest](../artifacts/multimodal.json) above. See the [mixed batch example](batching.md) to pose different requests in one call. Use `torch.inference_mode()` for inference.

## What is shared?

Two camera views use the same vision stem. Spectrograms and text have their own front ends. State, contact and action history share numeric layers. Sensor kind and time identify the tokens. A common observation encoder supplies 12 vectors for each example. A request specifies a target sensor and a delay. It can supply a command plan, a desired effect or neither. One cross-attention decoder and projection predict all targets. A common readout estimates numeric values.

| Component | Parameters | Role |
| --- | ---: | --- |
| Observation encoder including all input layers | 3,218,064 | Encode context or target with shared weights |
| Ordered control projection | 176,064 | Represent the relevant command prefix |
| Cue, query and measured-channel projections | 28,992 | Specify what to predict |
| Decoder and final normalization | 740,736 | Read the same scene for each request |
| Embedding projection | 123,264 | Predict the target code |
| Numeric readout and response model | 148,896 | Estimate physical measurements |

The program does not pass a task or dataset identifier to the network. A caller still has to choose sensor conventions, units and how to score a prediction. Images and channel patterns can reveal the domain. Source-specific sampling and losses use available annotations. Several datasets have only one type of input. The model cannot infer arbitrary new sensor meanings.

## Observation and prediction contract

- Supply oldest first with times in sample periods at or before zero. Mark missing observations and numeric channels explicitly. Keep sensor units consistent with their training data. State and contact use training-only normalization. Commands retain recorded units.
- Use 64 × 64 RGB bytes for `rgb` and `wrist`. Convert sound with the matching one-second mono or 400 ms stereo feature transform. A spectrogram block is 64 × 64 bytes with one or two planes. Text uses up to 96 UTF-8 bytes per observation. This checkpoint saw short phrases and isolated speech. The [caption follow-up](continuation.md) adds longer utterances.
- Numeric streams have up to 16 coordinates each. An observation at time zero can supply a residual for future state and contact. Hidden channels supply no value through that connection. Only read the target channels in the relevant schema.
- Use `observe` once and `predict` or `candidates` many times. A horizon of four sees only the first four commands. A time-zero prediction sees no plan or goal cue. The training offsets are 1, 4 and 8 for numeric predictions, with specific target types also queried at zero and eight. The API supports longer offsets. The evidence stops at the tested horizons.
- Use the embedding for similarity comparisons. It is neither a probability nor a generated sentence, sound or image. To identify words supply the list of candidate strings. An inverse request for an action estimates a prefix mean. For path selection supply alternatives and a decision rule.

## Learning and evaluation

The [eleven sources](data.md) cover simulated dynamics, demonstration video, microphones, force and torque, speech and phone motion. The encoder maps the target independently of the observed context. Training combines latent agreement with contrastive negatives, a spread penalty, physical prediction, paired changes, word and description matches, and inverse goals. Both sides receive gradients. This is a partly supervised joint-embedding predictive architecture. The simulated exploration set was designed after weaker development performance.

| Held-out observation | Result | Interpretation |
| --- | ---: | --- |
| Voice, simulated room and motor plans | 1,006 / 1,024 | Four trained direction words, eight programs, 256 paired groups |
| Change the input to remove the camera | 747 / 1,024 | No group solved both opposed door placements for crossing |
| Speech Commands | 10,294 / 11,005 | One of 35 known isolated words |
| LIBERO retrieval among familiar descriptions | 611 / 640 | Recognition of recorded scenes |
| New LIBERO tasks in the 40-description gallery | 24 / 1,288 | Strong bias toward familiar descriptions |
| Sliding at new friction levels | 70.76% | Ordering two outcomes with matching command totals |
| Phone activity across nine held-out people | 17.25% | Below the separate feature classifier at 26.62% |
| SoundAct motion with and without microphones | 3.58 vs 4.44 cm | Eight samples ahead, equal recording weight. Audio helped on 30 of 32 recordings. |

For paired intervals, additional controls and complete losses see the [result tables](scores/shared.csv) and [analysis](results.md). Three independent fits remained finite. Every step reached the clipping limit. Stability of the arithmetic and quality of the predictions are separate measurements. The [parallel training test](parallel.md) used a smaller model. The [timing study](timing.md) accounts for the cost of repeated plan queries.

## Limitations and use boundaries

These weights have not run a physical robot. Commands in recordings can reflect human feedback. The arm forecasts are observational and do not establish what an arbitrary new command would cause. Measured errors vary with the device, sampling rate, environment and distribution of instructions. A physically small change can reverse the preferred path. Missing modalities and domain changes can produce confident-looking mistakes.

The model has no calibrated uncertainty, collision protection or emergency stop. Do not use these scores to authorize autonomous motion, assess individual workers or infer medical conditions. Speech and motion can reveal personal information. Use data with permission. No privacy guarantee or individual fairness evaluation is provided.

Earlier [visual controllers](../shared/README.md) and the [additional correction fits](refinement.md) have their own weights and protocols. Their results do not belong to this checkpoint.
