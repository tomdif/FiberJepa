# What a change of direction looks like inside Fiber-JEPA

Say “right”. Now ask the model to turn that instruction 90° clockwise. On a camera image, down is the desired destination. Can we make this change inside the predictor without playing the word “down”, substituting its embedding or retraining the network?

**Yes, for four known direction words in a particular simulation.** Editing three coordinates of a spoken command gave 96.88% success on additional quarter-turn decisions. A simpler lookup did better (98.28%). In a room with 16 choices, the hidden edit got just 26.51% of the in-between directions. These experiments locate a useful control in one model and show its limits.

[Continuous directions from one shared readout](harmonics.md#results) · [Fresh inputs and exact comparisons](compass-transfer.md#results) · [Code for the edit](../../fiberjepa/compass.py) · [Individual scores](scores/geometry) · [Rebuild the results](#reproduction)

## A position, a direction and an extra sign

Imagine placing the four commands on a piece of paper. Right and left occupy opposite ends of one line. Up and down occupy opposite ends of the other. A flat drawing leaves out one feature of the model. Horizontal commands also sit above the paper, while vertical commands sit below it. Moving right to left keeps the height. Moving right to down **must also change the height**. This picture describes an estimated subspace of the decoder. The third coordinate is unrelated to the physical height of a robot.

1. **Find the axes on development data.** Obtain the model's 192-number internal state immediately before it predicts movement from a written goal. Average each of the four words over 128 pictures. Center those four means. They span three dimensions. Separately observe how hidden states change when two actuator channels move a little in either direction. Use their projections into this span to infer a cyclic order. No pairing of specific words with actions enters that ordering step.
2. **Read a real recording.** The model predicts a continuous text embedding from audio. Feed that prediction and the two current observations, camera and position, to the same network. Project its hidden goal into three coordinates. The first two are along orthogonalized diagonals of the recovered cycle. The third is the leftover direction in the written span.
3. **Change the goal, leave the rest alone.** Replace (x, y, r) by (−y, x, −r) for one positive quarter turn. Preserve all 189 remaining directions. Apply the original numerical prediction heads. The angle is supplied to the edit. The network never has to understand the spoken phrase “turn clockwise”.
4. **Choose an actual movement.** The original predictor forecasts endpoints for eight possible motor programs from the current camera and position. Choose the program making greatest predicted progress along the altered intent. Check its actual endpoint in the simulator. Opposing door layouts require different paths for the same word. The policy has no access to future positions.

The four centered vectors for any four points have rank at most three because they sum to zero. The **test** is whether coordinates learned from writing control behavior when supplied with human speech and a new scene. Neither an orderly plot nor the algebraic rank can demonstrate that.

## How we found it

| Question | Result | Evidence |
| --- | --- | --- |
| Does language about pace have the same shape as movement? | Weak evidence. Speech and writing shared wording and duration effects. The relationship broke across phrase sets. | [Timing](shape.md#results) · [Normalization and rotation controls](normalization.md#results) |
| Does the original spatial embedding form a square? | Direct speech-to-text matches reached 6,086 of 6,144. Constructing the missing corner succeeded zero times. | [Full layers](compass.md#results) |
| Can action directions reveal the square? | Two fixed axes selected by small motor changes gave 47.14% completion, up from 25.85% with principal components. | [Fixed planes](plane.md#results) |
| Does changing those two coordinates reverse an instruction? | Only 7 of 1,536 times. Changing just the other coordinates reached the opposite goal every time. | [Failed intervention](interchange.md#results) |
| What if we keep only the part of motor variation also found in writing? | The same swap now reached the opposite goal 1,516 times. A target word was supplied. | [Overlap and PushT](overlap.md#results) |
| Can the model turn with no replacement word? | The two-coordinate rotation alone gave 62.03% on quarter turns. | [Signed turns](turn.md#results) |
| Does changing the third coordinate matter? | With the inferred diagonals, 64.49% became 96.03% on those same rooms. | [Discovery](parity.md#results) |
| Does the change replicate on other recordings? | 64.54% became 96.88% on 368 additional recordings. Lookup was stronger. Interpolating the sign for finer angles was ineffective. | [Replication](compass-transfer.md#results) |

A [follow-up](harmonics.md#results) calibrated one linear map on written commands and motor programs. Reading its first two outputs reached 98.35% for writing and 98.28% for motor inputs between named directions, but only 69.68% for human speech. The additional second pair did not pass its primary test. On [2,188 clips from another corpus](word-transfer.md#results), adding a penalty for differences between speech and writing brought fine turns from 51.61% to 61.66%, at a cost to both other inputs.

The three runs use the same trials, with a separate 4,436,016-parameter [twelve-source model](continuation.md) per seed. These are averages of per-run outcomes, never a vote among networks. Every fit uses the same observation encoder and predictor for all modalities. There are sensor-specific input layers. [Weak language supervision](../../experiments/multimodal/intent.py) labeled the dominant direction of displacement during training and the speech task paired real words with their spellings. Predicted unit embeddings have 128 coordinates. The steering operation is **earlier**, at the output of the 192-dimensional decoder before its heads.

The [previous checkpoint](results.md) is included throughout. The [independent-encoder experiment](independent.md#results) asks a different question about the effect of shared scenes with no joint neural training. This project does not claim that every modality, instruction or dimension is interchangeable or interpretable. These are custom tests and simulated movements, without a physical robot trial.

## Fine turns and image requests

On [additional recordings](radial.md#results) a soft mixture improved on the first linear readout. It missed the registered threshold against nearest-word matching. Our [imagined-action calibration](consequences.md) helped interpret curved paths and hurt image goals. A [shared displacement map](potential.md) trained on more words handled both. A simple image statistic exposed an important limit on what the scores demonstrate.

## Reproduction

Use the repository root and the dependencies for the [multimodal project](README.md). The commands below read numeric archives. They need no microphone, speech download, simulator installation or GPU. They verify hashes and identities, recompute path choices from forecasts and compare the resulting metrics with the checked-in tables. The tables include the earlier parent, all three seeds, weak controls and random projections. All equality checks have explicit tolerances for aggregate floating point statistics.

```bash
python -m pytest -q tests/test_command_geometry.py
python tools/artifacts.py fetch multimodal multimodal-controls multimodal-twelve multimodal-continual
python tools/artifacts.py fetch multimodal-compass multimodal-overlap multimodal-turn
python tools/artifacts.py fetch multimodal-parity multimodal-compass-transfer
python -m experiments.multimodal.compass_report
python -m experiments.multimodal.overlap_report
python -m experiments.multimodal.turn_report
python -m experiments.multimodal.parity_report
python -m experiments.multimodal.transfer_report

# Optional timing and recording-length controls
python tools/artifacts.py fetch multimodal-modifiers multimodal-modifier-norm multimodal-command-shape
python -m experiments.multimodal.modifier_norm_report
python -m experiments.multimodal.command_shape_report
```

Use [the frozen study records](frozen) to identify the exact inputs. [Transfer worlds](../../experiments/multimodal/transfer_world.py) and [inference code](../../experiments/multimodal/transfer_eval.py) show how the final experiment was generated. Regenerating sensor features or the environments requires [the original sources](data.md) and compatible simulation packages. Source recordings and third-party model files are excluded from the download.
