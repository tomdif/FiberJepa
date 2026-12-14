# Training sources and splits

Use the repository root. Install `python -m pip install -e '.[multimodal]'` for preprocessing. The original run used Python 3.12, PyTorch 2.8, NumPy 2.2.6 and OpenCV 4.13. All arrays in the local packs are numeric. The published [indices](data) give split membership or counts, exclusions, offsets where available and per-pack SHA-256 values. The original recordings and images stay with the data providers.

| Source | Training windows or words | Development | Test | Additional holdout |
| --- | ---: | ---: | ---: | ---: |
| [PushT](data/pusht/index.json) | 42,519 | 7,515 | 7,555 | |
| [TwoRoom](data/tworoom/index.json) | 31,202 | 5,283 | 5,450 | |
| [Reacher](data/reacher/index.json) | 65,131 | 12,224 | 12,224 | |
| [Cube](data/cube/index.json) | 73,344 | 12,224 | 12,224 | |
| [LIBERO](data/libero/index.json) | 155,036 | 24,476 | 24,399 | 52,624 from eight other tasks |
| [DROID](data/droid/index.json) | 105,412 | 12,920 | 13,528 | |
| [Sliding pad](data/shear/index.json) | 98,304 | 4,096 | 8,192 | 8,192 at higher friction |
| [Speech Commands](data/speech/index.json) | 84,843 | 9,981 | 11,005 | |

Windows overlap within episodes. A new time window rarely amounts to a new independent experiment. Evaluation uses up to four windows per eligible robot episode, all paired pad interventions and all spoken words. Use episodes, intervention pairs or speakers as resampling units. The physical experiments use offsets in recorded samples. These can correspond to different durations.

## Prepare the data

The complete recipe is large. The four original HDF5 files require about 260 GB before any compressed copies. LIBERO needs another 35 GB of source files. DROID has dozens of video shards. Check the source agreements and available space before downloading. The [contact-only example](README.md#run-locally) is sufficient to exercise the training code without any downloads.

```bash
# Skip acquisition for any set of complete local data you already have.
python -m experiments.multimodal.acquire
python -m experiments.multimodal.robot_data
python -m experiments.multimodal.download all --workers 4
python -m experiments.multimodal.libero_data --workers 4
python -m experiments.multimodal.speech_data
python scripts/get_droid.py
python -m experiments.multimodal.droid_data --workers 4
python -m experiments.multimodal.shear
```

Default directories are `data` for robot archives, `sources` for downloaded files and `scratch/joint` for numeric packs. To select a smaller subset, pass e.g. `--tasks tworoom` to both acquisition and packing and `--domains tworoom speech` to training after also preparing speech. A fresh training run uses train-only normalization and leaves commands in recorded units. The released runs use the exact pack hashes in the repository. Different codec versions or compression libraries may produce different hashes. An independently prepared dataset can be used with `--repacked` during training and evaluation. This still checks the local metadata and records the resulting hashes. Compare membership, excluded episodes and counts before comparing scores.

## Observation rules

- **Four simulated tasks.** The [LeWM archives](../../scripts/download.py) are identified by SHA-256. We use complete files with measured proprioception, available gripper contact and commands. The shared [episode split](../../fiber/data.py) excludes reserved public draws. Reacher uses sines and cosines for joint angles. Resize RGB to 112 then 64 pixels. Gaps invalidate a window. A sample at t uses past commands only up to t−1. Forward prediction can separately receive a proposed command sequence beginning at t.
- **LIBERO.** Use the [pinned HuggingFaceVLA copy](https://huggingface.co/datasets/HuggingFaceVLA/libero/tree/86958911c0f959db2bbbdb107eb3e17c5f9c798e) and [380-file manifest](libero.json). Validate all 273,465 per-camera frame joins against the episode and instruction tables. Reserve eight of 40 instructions with their 322 complete episodes. For each of the other 32 instructions reserve five development and five test episodes. The 1,051 other episodes train the model. A repeated task description can occur in many episodes.
- **DROID.** Follow the [published H-JEPA file list](https://huggingface.co/datasets/jepa-world-models/h-jepa/tree/cc05cb8d2aaf9aec0d5364d073c6369ff760b60b/droid) excluding the curated 16. Preserve the existing [DROID episode permutation](../../scripts/cache_droid.py), taking 3,072 training and 384 episodes per evaluation partition before checking video availability. Require 48 frames, one every two recorded indices, at the same indices in both external views and the arm stream. The usable counts are 2,774, 340 and 356. This split holds out episodes. Operators and locations can recur. Use measured translation, sine and cosine of orientation and gripper position. Do not compute action inputs from future states. The auxiliary camera slot is named `wrist` for its LIBERO use. Both cameras here are external.
- **Speech Commands.** [Pete Warden, Google, v0.02](https://arxiv.org/abs/1804.03209), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [pinned archive](../../experiments/multimodal/download.py) supplies official speaker-disjoint lists. Use all 35 words, excluding noise tracks. Test speakers number 250. Center each recording in one second of 16 kHz audio and compute 64 log-mel bands, time resampling and within-clip normalization. The 35-word retrieval experiment differs from the smaller standard keyword and rejection task.
- **Sliding pad.** The [synthetic simulator](../../experiments/multimodal/shear.py) uses a one-dimensional cart, normal spring, viscous drag and tangential Coulomb friction. A pair shares both measurement intervals and the initial state. The future commands have the same sum, same multiset and same last element in different orders. Neither friction nor stiffness is exposed. The coefficient ranges are 0.08–0.75 for ordinary examples and 0.85–1.10 in the separate holdout. Units here refer to the simulator. This is distinct from the contact indicator in Cube.

The [attribution register](../../THIRD_PARTY.md) identifies the data providers. This repository does not distribute raw training clips.
