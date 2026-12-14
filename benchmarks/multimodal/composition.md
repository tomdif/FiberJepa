# Can the same command map combine sight and speech?

Suppose you show a robot two frames of a movement, then say “west.” Its job is to reproduce the displacement with an extra step to the west. Neither cue tells it the final location. Can the [same frozen function](potential.md) solve this without a list of candidate paths?

[Study lock](frozen/composition.json) · [Scene generator](../../experiments/multimodal/compose_world.py) · [Action generator](../../experiments/multimodal/compose_eval.py)

## Specification recorded before inference

We use a **new combination task with reused recordings**. Three frozen `shared12` checkpoints and their existing readouts receive exactly the same examples. Each of the 3,486 validated direction clips from the [English MSWC test panel](mswc.json) gets one independently sampled TwoRoom movement. This panel has appeared in earlier evaluations. The readouts were fitted on training data, including direction targets and MSWC training speech. We know the seven test words in advance. No claim about unseen vocabulary.

The robot sees the first and last 64 × 64 frames of an eight-step demonstration. The first four controls follow one side of a bow and the last four follow the other. Heading, bend, length and starting point vary continuously. Write `d` for the demonstration's mean command and `e` for the true cardinal unit vector of the word. The target position is `start + 40 (d + 0.33 e)`, measured in the simulator's 224-unit coordinates. The extra step spans 13.2 units. A success requires **strictly less than four units** of Euclidean endpoint error after eight steps. Also report mean error and a stricter two-unit score.

The system sends the same continuous command eight times. The main prediction is

```text
u = Φ(last frame) − Φ(first frame) + 0.33 Φ(recording)
```

We cap the vector norm at 0.78. The predictor receives neither the location nor simulator state, labels, correct demonstration commands or candidate trajectories. Both the addition rule and its scale are supplied. This is a test of whether learned coordinates compose under a known operation. It is not a language parser or obstacle-avoidance experiment. The scene design puts all requests in open space. The maximum travel of 31.2 units lets us check endpoint calculations against the simulator.

### What would count as evidence?

Use the mean of the three models' individual success rates. Compare the full map with each row below on the original colors. Report paired 95% percentile intervals by resampling the 3,048 speaker groups 20,000 times with seed 4811973, preserving all models and all rows per speaker. Report each model, retain all trials and treat the intervals as descriptive across comparisons. They do not measure retraining uncertainty.

| Comparison | What it checks |
| --- | --- |
| Direct labels | Fit the same capacity to true command coordinates for each cue |
| Plain correction | Remove the protection against interference with movement |
| Separate | Use only raw image measurements for movement and the full map for speech |
| Nearest | Round spoken coordinates to the nearest cardinal direction |
| Wrong voice | Shift the recordings cyclically by one position |
| Wrong demonstration | Shift the frame pairs cyclically by one position |

Beating the two swap controls would show use of both cues. **To support the case for sharing**, the lower interval limits against the separate, direct and plain alternatives must also exceed zero. Test whether discretizing known words is sufficient. Evaluate omitting either cue, removing the learned correction, removing the raw base, substituting written vocabulary or motor demonstrations, supplying one correct component and supplying both correct components. The latter checks use privileged information.

Stress tests use identical trials after exchanging red and blue, taking the rounded channel mean or inverting all three channels. Apply each change to both frames. These shifts test reliance on appearance. Do not retrain or select a model from this panel.

## Results

The full map achieved **90.97%** with both cues (95% speaker interval 90.14 to 91.80). Each cue was necessary on these inputs. A simpler split design was just as successful. The study met the test for using both cues and missed the registered test for a benefit from sharing.

| Program input | Within 4 units | Within 2 units | Mean error |
| --- | ---: | ---: | ---: |
| Frame pair and voice, full map | 90.97% | 84.00% | 1.98 |
| Direct targets | 90.95% | 84.09% | 1.99 |
| Unrestricted correction | 88.73% | 75.50% | 2.21 |
| Raw visual measurements and full voice map | 91.04% | 86.35% | 1.91 |
| Full map with nearest cardinal word | **95.87%** | **94.09%** | **1.70** |
| Shift the recordings | 25.91% | 24.04% | 15.17 |
| Shift the demonstrations | 5.52% | 1.71% | 17.68 |
| Only the voice | 0.19% | 0.05% | 13.93 |
| Only the frames | 0.00% | 0.00% | 13.22 |
| Substitute the written word | 99.97% | 98.07% | 0.83 |
| Substitute the demonstrated motor commands for frames | 91.09% | 86.76% | 1.87 |

For the full map, the paired gain over direct labels was +0.02 percentage points (−0.21 to +0.25). Against the separate map it was −0.07 (−0.17 to +0.04). Filtering the correction helped by 2.25 points (+1.82 to +2.67). Replacing the speech estimate with its nearest known direction helped by 4.90 points (+4.38 to +5.44). The last comparison uses a constraint on what the speaker could mean.

Providing the true displacement and leaving the voice uncertain scored 91.06%. Supplying the correct direction instead scored 99.97%. In this setting most remaining error came from decoding speech.

### The failure that prompted a second study

The full map fell to **0.05%** exchanging red and blue, **0.20%** in monochrome and **0.06%** with inverted colors. A representation intended for physical commands should give a similar movement when object appearance changes. We tested a [contrast-based alternative on fresh starts](contrast.md#results).

### Audit

All **324,198 programs** (3,486 trials × 31 conditions × 3 fits) ran in TwoRoom. Every one of 2,593,584 position updates matched the eight-step open-space calculation exactly. The repeated conditions are paired measurements, not independent examples.

[All scores](scores/geometry/composition.csv) · [Speaker intervals and words](scores/geometry/composition.json) · [Simulator runner](../../experiments/multimodal/compose_replay.py) · [Analysis](../../experiments/multimodal/compose_report.py) · [Download data](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-composition.zip)

The check below requires the release archives for the three parent models, fitted maps and simulated scenes. It verifies digests and controls without speech downloads. Raw English [MSWC](https://mlcommons.org/datasets/multilingual-spoken-words/) recordings are excluded. To repeat inference, prepare the [source panel](../../experiments/multimodal/mswc_data.py) first.

```bash
python tools/artifacts.py fetch multimodal-twelve multimodal-continual multimodal-integral multimodal-transverse multimodal-composition
python -m experiments.multimodal.compose_report
python -m pytest -q tests/test_observed_changes.py
```
