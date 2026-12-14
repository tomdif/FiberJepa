# Can a spoken direction select a physical path?

This is a constructed transfer experiment. It pairs real, held-out speech with a simulator. No person was recorded giving commands to this robot. It tests a narrow vocabulary with two alternatives per scene. The listener also scores distractions from the other two directions.

[Room and candidate generator](../../experiments/multimodal/speech_world.py) · [Program selection](../../experiments/multimodal/speech_control.py) · [Training cues](../../experiments/multimodal/intent.py)

## Replay every decision

[Download **Two doors, one voice**](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-listen.html) and open it in a browser. The file works offline. It includes the camera frames, every scored motor program and the resulting simulator positions. It excludes the original audio. The requested word identifies each held-out clip. The ring is an overlay for evaluation. The goal was invisible to the model.

On the first pair, leave the word set to *left*. Plan 3 and plan 6 have the same total command. One bends upward, the other downward. Each solves one of the two crossings. Select **Hide command order** to see both plans get the same score. Then select **Voice misses** to inspect the ten word and room pairs containing all 18 errors by the full listener. The totals always describe the entire test under the chosen input condition.

The file contains 2,346,415 bytes. SHA-256 is `4a201ee99cb25cd1cf08792f9611a1dfc56facd44404010aed3f6e7946a8fe53`. [Export code](../../experiments/multimodal/voice_export.py) · [Browser test](../../viewer/listen/check.cjs) · [Viewer](../../viewer/listen/listen.js)

```bash
python tools/artifacts.py fetch multimodal-controls multimodal-shared
python -m experiments.multimodal.voice_export
# Optional with Chrome, Node and playwright-core
node viewer/listen/check.cjs
python -m experiments.multimodal.voice_export --verify artifacts/browser/audio-replay.json
```

The browser check decodes all 512 RGB views and rebuilds each of the eight conditions. The offline verifier compares the resulting 28 digests against the original arrays, including all 65,536 scores. A byte-for-byte rebuild of the HTML itself can depend on the PNG compression library.

## What is held apart

During fitting, an utterance can be matched to its text transcript. In a separate robot batch, we give a written description of the dominant direction of the measured movement in the image plane. These weak labels come from PushT and TwoRoom. They are used only to specify the goal of a separate inverse problem. The same model must estimate a state and mean action given the written description. No microphone recording from Speech Commands and robot example share a training query.

At evaluation the primary listener predicts a continuous text embedding from sound. It uses that vector as a cue to forecast the desired state. It independently forecasts the outcomes of eight motor programs from a single camera view and current position. The requested displacement and each predicted displacement are in the same calibrated coordinates. Select the largest inner product. The program receives no transcript, target coordinates, wall parameters, simulator feedback or label-to-motor lookup. The predicted word identity is evaluated separately.

## Fixed task construction

Use the native TwoRoom simulator with an invisible dummy goal. Hold the starting point and eight commands fixed, move the door, then repeat with the opposite word. There are two programs for each of four compass directions. Both curves in a pair request the same total displacement. One bends to each side. The direction toward the wall needs a different curve under the two door placements. The opposite direction leads to open space. Score only the final position after eight requests. Success is strictly less than eight pixels from a 40-pixel displacement in the requested direction.

Each group has four decisions. There are 64 development groups and 256 final groups, balanced across wall orientations and starting sides. Final scoring uses 512 distinct recordings from the official test speakers, each repeated across the two door placements. Source recordings and task labels are withheld from the decision function except for separately named diagnostic controls. A single episode can never be counted as four independent worlds.

Compare speech, the true written instruction, the image removed or exchanged between doors, the cue removed or exchanged between words, losing the nonconstant action coefficients, and selecting the closest transcript before predicting intent. Report every intervention, overall success, crossings, both crossings in a group and success on all four decisions. A policy that listens correctly but chooses curves without seeing the door can average 75% overall while solving at most one of each pair of crossings.

## Intervention training

We first tried the direction labels with the ordinary archive. On development data that model succeeded on 182 of 256 decisions with speech, but still solved 181 without a camera. It solved both crossings in only one of 64 groups. This motivated adding examples where the camera can change the outcome of a fixed command. This design is informed by the development task. Any later gain on that task tests generalization within the simulator, not zero-shot transfer to a new simulator.

The [generator](../../experiments/multimodal/explore.py) uses the original physics engine. It samples 16,384 subpixel starts, two nearby doorway positions and two continuous motor sequences per start. The sequences are a randomly accelerated command program and its time reversal. Dyadic commands give exactly matching totals. We keep all 65,536 outcomes. No training sequence is one of the evaluation programs and no training start is an evaluation start. This restriction does not preclude repeated wall positions. No speech is attached to a simulated trajectory during fitting.

Under the same plan, the final positions differ by over five pixels in 17,089 of 32,768 pairs when the image changes. Within the same image, reversing the commands has that effect in 7,054 of 32,768 pairs. The [index](data/explore/index.json) includes the hash. The predictor receives the current image and position, then the command prefix appropriate to each forecast horizon. The sampler uses the existing TwoRoom calibration. Sensor dropout is identical across all four members of a group. Training compares both the absolute outcome and the two paired changes. It supplies no crossing label or door location. Generate these training inputs with `python -m experiments.multimodal.explore` and train with `--motion --explore`.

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
