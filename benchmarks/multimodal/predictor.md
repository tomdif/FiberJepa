# One interface for prediction, retrieval and action proposals

[Predictor](../../fiberjepa/predictive.py) · [Search](../../fiberjepa/search.py) · [Local JSON command](json.md) · [Runnable demo](../../examples/multimodal.py) · [Tests](../../tests/test_predictor.py) · [Model card](model-card.md)

The input is a dictionary of observations. The question is a list of **what to predict and how far ahead**, such as `("text", 0)` for a missing description and `("state", 8)` for future motion. The model predicts both with the same weights. A latent prediction represents a possible observation. It can be compared to a recording, image or string without generating a waveform, a frame or a sentence.

## Start with the published model

```bash
python -m pip install -e .
python tools/artifacts.py fetch multimodal
python -m examples.multimodal
```

The following blocks run in sequence from the checkout. Use the checksum of the file inside the archive. Model loading checks the digest, the training step, all tensor values and the parameter count.

```python
import numpy as np
import torch
from fiberjepa import Predictor, Query, Signal

p = Predictor.from_checkpoint(
    "models/multimodal/unified_s0.pt",
    sha256="6af3e37e2c3aebc1c820ad62e8059b364dfa0ecdcd6911a87bef3e77e8ca4187",
)
with np.load("results/multimodal/rooms/dev.npz", allow_pickle=False) as rooms:
    image = p.image(torch.from_numpy(rooms["images"][0, :1]))
    xy = torch.from_numpy(rooms["state"][:1])
    plans = torch.from_numpy(rooms["plan"][:1])

units = p.calibration["tworoom"]
scene = {"rgb": image, "state": Signal.now(units.normalize("state", xy))}
pred = p.predict(scene, [("state", 4), ("state", 8), ("rgb", 8)], plan=plans[:, 1])
print(units.native("state", pred.values[:, :2, :2]))
print(pred.latent.shape)
```

Each batch element has a 128-dimensional embedding for each request. Only the first two numeric coordinates represent position in this example. The numeric output for an image or a text request has no physical interpretation. Use native units for reporting and training units for model inputs. The calibration object applies a change of units outside the model.

## Ask unrelated questions together

Supply a real waveform or motion record in place of the zero-filled fixtures. These fixtures show the API and have no expected classification.

```python
pcm = torch.zeros(1, 16000)
imu = torch.zeros(1, 64, 6)
motion = p.calibration["wisdm"].normalize("state", imu)
spoken = {"audio": p.word(pcm)}
intent = p.embed({"text": p.text(["left"])})
word, body, goal = p.batch([
    Query(spoken, [("text", 0)]),
    Query({"state": Signal(motion)}, [("state", 1), ("state", 8), ("text", 0)]),
    Query(scene, [("state", 8)], cue=intent),
])
print(word.latent.shape, body.values[:, :2, :6].shape, goal.values[:, :, :2].shape)
```

Use `p.predict` for a batch with common requests. Use `p.batch` for a list of single-example queries with different sensors or requests. A cue expresses a desired outcome and enters positive horizons only. A plan specifies actions and enters only through the prefix up to each horizon. A missing plan asks for passive prediction. A zero plan supplies measured zero commands. For a spoken direction in the room example, use `word.latent[:, 0]` as the cue. No string decoding is needed.

| Input | Helper and layout | Meaning |
| --- | --- | --- |
| `rgb`, `wrist` | `p.image(x)` with uint8 `[B,64,64,3]` | Current camera view in RGB order |
| `text` | `p.text(lines)` | One complete string per example, split at UTF-8 boundaries |
| `audio` | `p.word(x)` with floating `[B,N]` | Mono 16 kHz, at most one second, centered |
| `audio` | `p.speech(x, lengths)` | Complete mono utterances at 16 kHz, optional valid sample counts, four spectral patches |
| `audio` | `p.stereo(x)` with floating `[B,2,19200]` | A past 400 ms window at 48 kHz |
| `state`, `touch`, `action` | `Signal(x, present, times, channels)` with floating `[B,T,C]` | Histories of standardized readings, force or previous commands, up to 16 channels |
| Future control | `plan` with floating `[B,H,A]` | Known candidate commands at offsets 0 through H−1 |

Use normalized PCM samples. A whole utterance can be used only after the recording ends. The eleven-source checkpoint learned isolated words. For sentences use the [caption extension](spoken.md). The helpers move their results to the model device. Create other inputs there too. Keep measurements ordered in time. Omit missing sensors or provide boolean masks. Use `Signal.now` for a batch without a time axis. See [mixed batching](batching.md), [rolling history](rolling.md) and [fixed-origin streaming](timing.md#how-long-histories-are-read).

## Find the nearest matching observation

```python
words = ["left", "right", "up", "down"]
def alternatives():
    for i in range(0, len(words), 2):
        yield p.embed({"text": p.text(words[i:i+2])})

match = p.retrieve(spoken, ("text", 0), alternatives(), k=2)
print([words[j] for j in match.indices[0]], match.scores)
```

The candidate stream can supply a tensor or a one-pass iterator of `[rows, dimensions]` embedding blocks, including blocks stored on the CPU. The same method works for other observation types that were paired during training. For existing predictions import `nearest` from `fiberjepa` and call `nearest(word.latent[:, 0], alternatives(), k=2)`. Indices refer to the global order of the stream. Similarities are cosine scores, without probability calibration. Search visits every candidate. Exact ties prefer the earlier index. The [benchmark protocol](spoken.md) uses fractional credit for ties when measuring retrieval quality.

## Propose and compare actions

```python
picture = {"rgb": image}
# The current picture as a dummy target exercises both interfaces.
proposal = p.propose(picture, picture, axes=2, slot_differences=False)
rank = p.rank_plans(picture, ("rgb", 8), plans, picture, k=3, block_size=2)
print(proposal.shape, rank.count, rank.indices)
```

In a real evaluation replace the second picture with the desired observation. `propose` inverts predicted command averages at offsets 1, 4 and 8. It returns an eight-step candidate in the simulators' normalized range. Use `slot_differences=True` for `practice_slots` and `practice_short`, and `False` for `unified_s0`, `practice_cue` and `practice_replay`. The [direct action study](practice.md) uses the shared 112-to-64 pixel resize and replans every four commands. Apply the same preprocessing before calling `image`.

`rank_plans` is an independent forward comparison. It scores predicted future embeddings against the goal, never passing the goal to the forward predictor. It accepts `[B,K,H,A]` candidate tensors or blocks of them. It retains only the best scores and indices and reads the initial scene once. It does not implement the three-component combined rule or the numeric direction rule in the [spoken control study](voice.md). These APIs are for offline and simulator experiments. They include no physical robot interface or safety controller.

## Search cost and numerical checks

For Q queries, N candidates and D coordinates, exact search takes work proportional to Q × N × D. The largest score block uses at most `query_block_size × block_size` elements before keeping k winners per row. The input gallery can live outside accelerator memory. A fully resident CPU gallery still uses its full storage. Close scores can change order due to floating-point rounding. Zero-length, zero-norm and nonfinite vectors raise an error.

[Raw CPU samples](search/apple.json) · [Real cross-modal comparison](search/rtx_partial4096_dev.json) · [Measurement code](../../experiments/multimodal/search_check.py)

We queried 128 generated 128-dimensional vectors against synthetic candidates on one M3 Max CPU thread. Each method ran in its own process. The memory figure is the increase in peak resident size after loading the input and a small warm-up. Timings are medians of five calls with ten returned matches. The baseline computes the full matrix and uses `topk`. The streaming call uses blocks of 4,096 candidates.

| Candidates | Dense time | Blocked time | Dense peak increase | Blocked peak increase | Changed positions / 1,280 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 3.18 ms | 8.73 ms | 16.81 MiB | 20.09 MiB | 0 |
| 131,072 | 26.77 ms | 61.43 ms | 130.91 MiB | 20.44 MiB | 0 |
| 1,048,576 | 197.16 ms | 521.49 ms | 1,007.48 MiB | 15.91 MiB | 0 |

The largest CPU gallery already occupied 512 MiB. Blocking saved memory for the largest search and took longer at every tested size. For a real comparison we used 1,024 SpokenCOCO development photographs and 5,123 recorded descriptions. We predicted audio from images with `partial4096` and compared both searches on the RTX PRO 6000. All **10,240** returned positions and their scores agreed. The extra peak allocation in PyTorch was 23.25 MiB for dense and 10.90 MiB for blocked. Other training processes were active on this accelerator. We use that run for parity and memory only. Search agreement does not measure whether the network linked the correct captions.

```bash
python -m experiments.multimodal.search_check --host apple --out scratch/search
# With the converted development recordings and the multimodal-concepts weights
python -m experiments.multimodal.search_check --host rtx --model models/multimodal/partial4096.pt --out scratch/search
```

### Searching a million candidates on GPU

Both methods start with the same host gallery. We time copying the necessary vectors and computing the ten highest scores for each of 128 queries. Peak figures are additional live PyTorch allocations on the GPU. Every ordered top-ten result matched across both searches at all three sizes.

| Device | Candidates | Dense ms | Blocked ms | Dense MiB | Blocked MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| [RTX PRO 6000](search/rtx.json) | 16,384 | 0.93 | 2.34 | 24.15 | 24.16 |
| RTX PRO 6000 | 131,072 | 5.55 | 16.24 | 192.59 | 24.16 |
| RTX PRO 6000 | 1,048,576 | 50.94 | 129.13 | 1,540.09 | 24.16 |
| [A100 SXM4](search/a100.json) | 16,384 | 1.51 | 2.53 | 24.15 | 24.16 |
| A100 SXM4 | 131,072 | 8.59 | 18.60 | 192.59 | 24.16 |
| A100 SXM4 | 1,048,576 | 65.63 | 150.67 | 1,540.09 | 24.16 |

On the [full SpokenCOCO test gallery](search/rtx_shared12_s0_val.json), the twelve-source checkpoint queried 25,035 recordings from 5,000 photographs. All 50,000 ranked positions matched, with maximum score discrepancy below 0.0000005. Extra GPU allocation fell from 493.81 to 28.65 MiB. This tests computational fidelity. See [caption accuracy](integration.md#what-did-the-new-training-cost) for whether the right answers were present at the top.

## Check for conflicting observations

You can attach an [optional consistency check](relations.md#results) to the eleven-source model with `load_agreement`. Then `model.agreement(history)` returns an intact score and one score per supplied input type in canonical order. Provide at least three visible input streams per example. The scores are advisory and do not affect the other methods. The check produces frequent false alarms in unfamiliar rooms.

## Rank your own descriptions

[Command implementation](../../fiberjepa/describe.py) · [Tests against separate predictions](../../tests/test_describe.py) · [Twelve-source model](continuation.md) · [Human caption task](spoken.md)

Use the same checkpoint to rank candidate sentences given a photograph, a recording of a spoken description, or both together. This is a closed list. The model cannot answer outside it, and the highest cosine similarity is not a confidence estimate. It may prefer an incorrect answer even when both signals agree.

Run from the source checkout. The image option uses the OpenCV dependency in the `unified` extra. Audio alone needs only the base install. No data leave the machine during inference.

```bash
python -m pip install -e '.[unified]'
python tools/artifacts.py fetch multimodal-twelve
fiber-jepa describe --image photo.jpg --wav description.wav \
  --candidate "A train traveling over a bridge." \
  --candidate "A small dog is playing with a red ball in the grass." \
  --candidate "Several people standing in a kitchen."
```

Use your own filenames. Omit either input to run the other alone. With a picture, repeat `--wav` for each of several alternatives to [select a matching recording](association.md#try-two-voices) before ranking sentences. Supply a single spoken sentence as a mono 16 kHz 16-bit PCM WAV recording. The image is resized to 80 × 80 and center cropped to 64 × 64 as in the caption study. The code ignores EXIF orientation. Rotate the pixels first if necessary. Use `--gallery sentences.txt --top 10` in place of the repeated `--candidate` arguments for a longer list, with one distinct sentence per line in UTF-8.

When both inputs are present the JSON includes `rgb`, `audio` and `rgb+audio`. All three rows use one batched prediction. For each row the model predicts a text embedding before seeing the candidates. Each sentence is then encoded once and compared with all rows. The gallery is processed in blocks of 128. Candidate indices start at zero and exact cosine ties retain input order. Benchmark tables use fractional credit at ties.

For programmatic use, the same scoring routine takes unprocessed RGB pixels of shape [1, 64, 64, 3] and single-channel floating-point samples of shape [1, samples]. Omit unobserved inputs. The command and this example both pin the checksum to the twelve-source release.

```python
from fiberjepa import Predictor
from fiberjepa.describe import DEFAULT, SHA256, rank

model = Predictor.from_checkpoint(DEFAULT, sha256=SHA256)
# Supply image_tensor and audio_tensor as described above.
answers = rank(model, ["A woman is cooking.", "A train is moving."],
               pixels=image_tensor, waveform=audio_tensor)
print(answers["rgb+audio"][0])
```
