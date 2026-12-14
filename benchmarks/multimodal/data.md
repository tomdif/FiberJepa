# Training sources and splits

Use the repository root. Install `python -m pip install -e '.[multimodal,stereo]'` for preprocessing. The original run used Python 3.12, PyTorch 2.8, NumPy 2.2.6 and OpenCV 4.13. All arrays in the local packs are numeric. The published [indices](data) give split membership or counts, exclusions, offsets where available and per-pack SHA-256 values. The original recordings and images stay with the data providers.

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
| [SoundAct](data/soundact/index.json) | 24,869 | 3,224 | 3,150 | |
| [CRIA](data/cria/index.json) | 962,551 | 162,406 | 163,216 | 477,603 from five held-out tasks |
| [WISDM](data/wisdm/index.json) | 2,064,486 | 563,425 | 566,118 | 551,839 from watches |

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
python -m experiments.multimodal.soundact
python -m experiments.multimodal.stereo_data
python -m experiments.multimodal.cria
python -m experiments.multimodal.contact_data --workers 4
python -m experiments.multimodal.inertial_data --download
```

Default directories are `data` for robot archives, `sources` for downloaded files and `scratch/joint` for numeric packs. To select a smaller subset, pass e.g. `--tasks tworoom` to both acquisition and packing and `--domains tworoom speech` to training after also preparing speech. A fresh training run uses train-only normalization and leaves commands in recorded units. The released runs use the exact pack hashes in the repository. Different codec versions or compression libraries may produce different hashes. An independently prepared dataset can be used with `--repacked` during training and evaluation. This still checks the local metadata and records the resulting hashes. Compare membership, excluded episodes and counts before comparing scores.

## Observation rules

- **Four simulated tasks.** The [LeWM archives](../../scripts/download.py) are identified by SHA-256. We use complete files with measured proprioception, available gripper contact and commands. The shared [episode split](../../fiber/data.py) excludes reserved public draws. Reacher uses sines and cosines for joint angles. Resize RGB to 112 then 64 pixels. Gaps invalidate a window. A sample at t uses past commands only up to t−1. Forward prediction can separately receive a proposed command sequence beginning at t.
- **LIBERO.** Use the [pinned HuggingFaceVLA copy](https://huggingface.co/datasets/HuggingFaceVLA/libero/tree/86958911c0f959db2bbbdb107eb3e17c5f9c798e) and [380-file manifest](libero.json). Validate all 273,465 per-camera frame joins against the episode and instruction tables. Reserve eight of 40 instructions with their 322 complete episodes. For each of the other 32 instructions reserve five development and five test episodes. The 1,051 other episodes train the model. A repeated task description can occur in many episodes.
- **DROID.** Follow the [published H-JEPA file list](https://huggingface.co/datasets/jepa-world-models/h-jepa/tree/cc05cb8d2aaf9aec0d5364d073c6369ff760b60b/droid) excluding the curated 16. Preserve the existing [DROID episode permutation](../../scripts/cache_droid.py), taking 3,072 training and 384 episodes per evaluation partition before checking video availability. Require 48 frames, one every two recorded indices, at the same indices in both external views and the arm stream. The usable counts are 2,774, 340 and 356. This split holds out episodes. Operators and locations can recur. Use measured translation, sine and cosine of orientation and gripper position. Do not compute action inputs from future states. The auxiliary camera slot is named `wrist` for its LIBERO use. Both cameras here are external.
- **Speech Commands.** [Pete Warden, Google, v0.02](https://arxiv.org/abs/1804.03209), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [pinned archive](../../experiments/multimodal/download.py) supplies official speaker-disjoint lists. Use all 35 words, excluding noise tracks. Test speakers number 250. Center each recording in one second of 16 kHz audio and compute 64 log-mel bands, time resampling and within-clip normalization. The 35-word retrieval experiment differs from the smaller standard keyword and rejection task.
- **Sliding pad.** The [synthetic simulator](../../experiments/multimodal/shear.py) uses a one-dimensional cart, normal spring, viscous drag and tangential Coulomb friction. A pair shares both measurement intervals and the initial state. The future commands have the same sum, same multiset and same last element in different orders. Neither friction nor stiffness is exposed. The coefficient ranges are 0.08–0.75 for ordinary examples and 0.85–1.10 in the separate holdout. Units here refer to the simulator. This is distinct from the contact indicator in Cube.
- **SoundAct.** [Four stereo microphone archives](soundact.json) at the [pinned revision](https://huggingface.co/datasets/joonsu0109/soundact_data/tree/37d5e438b3f85518d7a54a4aefe5a7bbb81f39b2). We retain the 32 designated evaluation episodes. Choose 32 others for development, stratified by task. The other 247 train the model. Use one of every four wrist frames and arm readings, giving 5 Hz. No action plan is supplied. Each [audio feature](../../fiber/multimodal/stereo.py) at time t uses 400 ms of completed intervals strictly before t. Mark the sound missing until the first complete buffer. Use a 64-band log-mel image and a second plane of delay correlations, band level differences and microphone levels. Do not expose the task. For early forecasting [compare](../../experiments/multimodal/listening.py) five origins from 0.4 to 2.0 seconds, using the identical 1.6-second horizon. Silence masks the audio. Exchanging it uses another episode of the same task at the same time. The energy-only control retains the first plane.
- **CRIA.** [File list](cria.json) for 2,852 real demonstrations at the [pinned revision](https://huggingface.co/datasets/Joringell/CRIA/tree/af288f2a470189c3991db73873f9d64171620a43). Reserve one task per family for transfer. Split the other thirteen by complete episodes. [Read](../../experiments/multimodal/contact_data.py) wrist video, measured end-effector pose, gripper state and six wrist force and torque channels. Average only valid raw samples in the **previous** interval. Missing packets break a window. Exclude task names, quality flags, rewards and all annotations. The recorded action contains pose and gripper setpoints. The conditional forecast assumes a known command program. These are logged closed-loop commands that may reflect human feedback. They can strongly predict motion. The passive evaluation with no future commands addresses a different question.
- **WISDM.** [Gary Weiss, 2019](https://doi.org/10.24432/C5HK59), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Split 51 participants](../../experiments/multimodal/inertial_data.py) before making windows. Use phones from 33 people for training and nine for development. Reserve the other nine people's phones and watches for separate tests. No watch readings enter training or calibration. For each participant and activity, place both instruments on a 50 ms grid using the most recent reading at or before that tick. Reject samples older than 75 ms. Gaps break windows. Each input has 64 ticks and six axes. Forecast 50, 200 and 400 ms ahead and retrieve one of [18 written activities](data/wisdm/labels.json). The model sees neither the participant nor the activity code, device identifier or clock time. The labels supervise retrieval. No camera, microphone or command program is supplied.

The [wearable checks](../../experiments/multimodal/inertial_eval.py) use up to four fixed origins per participant and activity. Use participants as the independent units. Evaluate the watches with the original phone calibration and candidate strings. The two devices share the same test participants. The controls are persistence, constant velocity, linear autoregression and an activity classifier using summary statistics, autocorrelation and spectral bands. Fit both linear models on every sixteenth eligible row from training people. For models without phone training, we still supply the same phone normalization and label list. This is a diagnostic for transfer with calibration.

## Simple dynamics control

[Fit a separate ridge regression](../../experiments/multimodal/ridge.py) to each source and horizon with only measured state, contact, two past increments and available actuators through the requested time. The regressions receive training-only centering and scaling. The model must compete with both these specialists and the last measurement. Only the measured coordinates are scored. For example, the PushT readout is about the pusher and does not measure the pose of the object.

```bash
python -m experiments.multimodal.ridge --split dev
```

The [attribution register](../../THIRD_PARTY.md) identifies the data providers. This repository does not distribute raw training clips.
