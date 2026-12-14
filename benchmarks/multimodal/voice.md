# Can a spoken direction select a physical path?

This is a constructed transfer experiment. It pairs real, held-out speech with a simulator. No person was recorded giving commands to this robot. It tests a narrow vocabulary with two alternatives per scene. The listener also scores distractions from the other two directions.

[Room and candidate generator](../../experiments/multimodal/speech_world.py) · [Program selection](../../experiments/multimodal/speech_control.py) · [Training cues](../../experiments/multimodal/intent.py)

## What is held apart

During fitting, an utterance can be matched to its text transcript. In a separate robot batch, we give a written description of the dominant direction of the measured movement in the image plane. These weak labels come from PushT and TwoRoom. They are used only to specify the goal of a separate inverse problem. The same model must estimate a state and mean action given the written description. No microphone recording from Speech Commands and robot example share a training query.

At evaluation the primary listener predicts a continuous text embedding from sound. It uses that vector as a cue to forecast the desired state. It independently forecasts the outcomes of eight motor programs from a single camera view and current position. The requested displacement and each predicted displacement are in the same calibrated coordinates. Select the largest inner product. The program receives no transcript, target coordinates, wall parameters, simulator feedback or label-to-motor lookup. The predicted word identity is evaluated separately.

## Fixed task construction

Use the native TwoRoom simulator with an invisible dummy goal. Hold the starting point and eight commands fixed, move the door, then repeat with the opposite word. There are two programs for each of four compass directions. Both curves in a pair request the same total displacement. One bends to each side. The direction toward the wall needs a different curve under the two door placements. The opposite direction leads to open space. Score only the final position after eight requests. Success is strictly less than eight pixels from a 40-pixel displacement in the requested direction.

Each group has four decisions. There are 64 development groups and 256 final groups, balanced across wall orientations and starting sides. Final scoring uses 512 distinct recordings from the official test speakers, each repeated across the two door placements. Source recordings and task labels are withheld from the decision function except for separately named diagnostic controls. A single episode can never be counted as four independent worlds.

Compare speech, the true written instruction, the image removed or exchanged between doors, the cue removed or exchanged between words, losing the nonconstant action coefficients, and selecting the closest transcript before predicting intent. Report every intervention, overall success, crossings, both crossings in a group and success on all four decisions. A policy that listens correctly but chooses curves without seeing the door can average 75% overall while solving at most one of each pair of crossings.

## Reproduction

Use the [evaluation dependencies](../../requirements/evaluation.txt), the [speech pack](data.md) and a trained multimodal checkpoint. Hold out the final split while developing changes.

```bash
python -m experiments.multimodal.speech_world dev
python -m experiments.multimodal.train --name motion_small --size small --motion \
    --seed 0 --steps 16384 --batch 128 --lr 0.0004 --report 256 --save 2048 \
    --domains pusht tworoom reacher cube libero droid shear speech
python -m experiments.multimodal.speech_control models/multimodal/motion_small.pt
```

The motion option also supplies backward sensor differences and the signed area swept by each pair of actuators, and compares paired effects in the sliding-pad training data. Areas are calculated from commands only. A straight path has zero area, and changing the order can reverse its sign. These are joint changes. An improvement from the combined recipe cannot isolate any one of them.
