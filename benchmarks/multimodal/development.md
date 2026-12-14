# Development record for the first six multimodal fits

**Can one checkpoint make useful predictions on speech, simulated manipulation, physical contact and real robot recordings?** Yes on these development partitions, with important gaps. The nine-source fit matched **94.11%** of spoken words to text, recognized **95.62%** of the LIBERO task descriptions and forecast the recorded arm position on SoundAct with **3.44 cm** mean error. It failed to adapt its route to a visible change in a doorway. It also lost to simpler physical baselines on several measures.

[Model and training](README.md) · [Data and units](data.md) · [All metrics](development.json) · [Six checkpoints and raw evaluations](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-development.zip) · [SHA-256 manifest](../artifacts/multimodal-development.json) · [Independent summaries](../../experiments/multimodal/development.py)

All numbers below are **exploratory**. These data guided design decisions. These six fits predate the reciprocal objectives and random interventions in TwoRoom. None used CRIA as a training source.

## One set of weights per row

| Checkpoint | Parameters | Updates | Speech ↑ | LIBERO ↑ | DROID cm ↓ | Sliding cart mm ↓ | Correct order ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prototype` | 932,032 | 4,096 | 83.00% | 94.06% | 7.706 | 16.595 | 64.36% |
| `prototype_small` | 4,277,104 | 4,096 | 87.80% | 94.22% | 7.653 | 14.464 | 67.33% |
| `reference_micro` | 932,032 | 16,384 | 91.57% | 94.53% | 7.521 | 12.461 | 72.56% |
| `reference_small` | 4,277,104 | 16,384 | 93.53% | 96.25% | 7.553 | 11.207 | 75.20% |
| `motion_small` | 4,366,192 | 16,384 | 93.71% | 94.53% | 6.443 | 10.565 | 77.20% |
| `spatial_small` | 4,367,392 | 18,432 | 94.11% | 95.62% | 6.365 | 10.462 | 76.81% |

Speech uses all 9,981 development clips and 35 written choices. LIBERO uses four observations from each of 160 held-out episodes and 32 familiar instructions. The main listener sees cameras, sensors and previous actions. The nine-source model gets 94.84% from cameras alone. The DROID metric averages Euclidean translation error over 1,360 windows from 340 demonstrations without a future command program. The sliding task uses 2,048 intervention pairs. It scores position RMSE and whether sorting two predicted cart positions gives the correct ordering. Ties earn half credit. The motor returns to the same final position in both trials.

The two early pilot runs use seed 22. All longer runs use seed 0, batch 128 and peak learning rate 0.0004. The reference comparisons increase capacity while holding training exposures fixed. More parameters improved speech and the sliding task, while DROID worsened slightly. The motion fit adds sensor rates, ordered area, paired effects and written direction cues together. The spatial fit also adds real stereo recordings and a second audio plane. Its schedule preserves the number of batches from the original eight sources. These are single-seed comparisons on two different GPUs. They do not establish a scaling law.

## When simple models win

The table gives eight-step root mean squared error in training-standard-deviation units, averaged over observed state coordinates and windows before taking the square root. Smaller is better. A separate ridge regression is allowed for each domain and horizon. Both learned methods see the same motor program where available. The regressions receive no images or microphones.

| Measured state | Last value | Linear specialist | `spatial_small` |
| --- | ---: | ---: | ---: |
| PushT pusher | 1.0758 | **0.0015** | 0.1267 |
| TwoRoom position | 0.4023 | 0.1238 | **0.1010** |
| Reacher joints | 0.7939 | 0.2577 | **0.1117** |
| Cube arm | 0.8215 | 0.3573 | **0.3082** |
| LIBERO arm | 0.3299 | 0.1324 | **0.1041** |
| Sliding pad | 1.3813 | 0.5624 | **0.3611** |
| SoundAct arm | 0.8376 | 0.6055 | **0.4393** |
| DROID arm | 0.4605 | 0.4389 | **0.4118** |

On PushT the measured pusher closely follows commands. A low error here does not establish that the pushed object would reach its goal. On DROID the overall state score includes orientation and gripper motion. Considering translation alone, the linear specialist wins with **6.07 cm** against **6.37 cm**. The [shared response kernels](../../fiber/multimodal/response.py) were introduced after seeing these gaps.

## Does the microphone signal need to be correct?

The primary development sample has four origins per demonstration. The nine-source model gives 3.44 cm with synchronized sound, 3.99 cm muted, and 8.47 cm for copying the latest position. The separate linear fit gives 4.96 cm. The following follow-up uses **all 3,224 valid windows**, averaging errors within each of the 32 demonstrations first. The horizon is 1.6 seconds. The changed sound is diagnostic only. For example, rolling the recording by half its duration can substitute later speech or noise for an earlier buffer.

| Inputs at the same forecast origin | Error in cm | Increase over full, cm | 95% paired interval | Full better in |
| --- | ---: | ---: | ---: | ---: |
| Synchronized stereo, camera, arm | **3.318** | — | — | — |
| No microphone | 3.909 | 0.590 | 0.474 to 0.706 | 31/32 |
| Mel energy only | 3.970 | 0.652 | 0.525 to 0.789 | 31/32 |
| Same task, different demonstration | 3.800 | 0.482 | 0.284 to 0.690 | 25/32 |
| Same recording, shifted by half its length | 5.003 | 1.685 | 1.515 to 1.855 | 32/32 |
| Reversed microphone features | 4.297 | 0.978 | 0.814 to 1.152 | 32/32 |
| No camera | 3.478 | 0.159 | 0.076 to 0.249 | 24/32 |
| Arm measurements only | 4.671 | 1.353 | 1.162 to 1.546 | 32/32 |
| Hold position | 8.022 | 4.704 | 4.366 to 5.044 | 32/32 |
| Constant velocity | 6.553 | 3.234 | 3.039 to 3.420 | 32/32 |

Intervals resample whole demonstrations within each of the four tasks, 20,000 times. They are descriptive and unadjusted. Changes are computed before rounding. The results show sensitivity to the timing and spatial features of the recording. A model could exploit actuator noise correlated with movement. These observations cannot establish sound localization, causal understanding or successful control.

**The early interval gives the opposite impression.** Take five observations between 0.4 and 2.0 seconds in every episode. Only six of 160 have at least two centimeters of subsequent lateral movement. Holding the current position gives 0.237 cm error. The full model gets 1.417 cm, muting gives 1.971 cm, and exchanging recordings gives 1.356 cm. A stationary baseline matters when the robot is waiting.

## Speech can specify movement while the camera is ignored

On the [constructed voice task](voice.md), `reference_small` got 48 of 256 decisions right. Adding weak descriptions of movement raised this to 182. But removing the image still gave 181. Using the command mean alone gave 180. Only one of 64 groups had both crossings correct. The stereo-trained model got 179 with and without the camera and zero groups with both crossings. This motivated adding camera interventions to training.

## Stability and replay

All six optimizer runs finished with finite model tensors. Every training step, source choice, pre-clipping gradient norm, loss, learning rate and weight digest is available. For `spatial_small` the median gradient norm was 3.37 and the 99th percentile was 17.98. The global limit of 1 affected **18,424 of 18,432** updates. The limit effectively normalized gradients. These traces cannot show how training would behave without it. The [machine-readable results](development.json) also include per-source early and late losses and effective ranks of evaluated embeddings.

```bash
python tools/artifacts.py fetch multimodal-development
python -m experiments.multimodal.development
```

This check uses the published weights and per-example logs. To regenerate predictions, prepare the [data](data.md) and pass a fresh output directory to the evaluation commands. Use the [reference implementation](https://github.com/tomdif/FiberJepa/tree/60357be), [motion implementation](https://github.com/tomdif/FiberJepa/tree/ac92c71) or [stereo implementation](https://github.com/tomdif/FiberJepa/tree/4b21447) to match the training source hashes. The two earliest four-thousand-update pilots predate the public streaming interface. Their original training logs and weights are included. Their **rescored** ledgers under `results/multimodal/development` correct tie handling and wrong-goal assignment in the first evaluator. The superseded pilot scores are excluded.
