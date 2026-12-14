# One rule for words and continuously varying directions

## Question and origin

On [153 recordings](harmonics.md#results), four-word lookup worked well for speech and failed for commands between words. A continuous linear map had the opposite problem. Penalizing disagreement between modalities [improved speech at a cost to both other inputs](word-transfer.md#results). Can one function of the existing decoder vector handle both kinds of input?

In the earlier examples, hidden vectors from writing and speech were closer to the four written centers than vectors from motor inputs. This separation could implement a **soft switch** even without supplying a sensor label. It may reflect how the predictor receives goals and motor plans. Success would not show that the whole representation is independent of the sensor.

## Rule chosen before running the new cases

Let `z` be the 192-dimensional hidden state, `F` the first two outputs of the [earlier linear fit](harmonics.md) and `cᵢ` the mean of the hidden vectors for word `i` over its 128 development pictures. Keep the four known unit headings `uᵢ` for right, left, down and up.

1. Compute `A`, the mean squared distance of a written query to its own center on development data. Compute `B`, the mean squared distance of a motor query to the nearest written center on the same pictures. Use `R² = (A + B)/2` and `v = A/32`.
2. Compute five weights with one softmax. The first logit is zero. The four others are `(R² − ‖z − cᵢ‖²)/(2v)`.
3. Average `F(z)` and the four headings with those weights. Rotate that vector by the supplied angle and apply the previous median-distance candidate score. The radius is common to all four words in a fit. Camera, current state and the supplied observation still enter the model as before.

This is a supervised readout, not a newly trained backbone. The global map uses 386 numbers. Storing the centers adds 768 numbers and the two scales bring the total to **1,156** per checkpoint, plus four known unit directions. The implementation is [here](../../fiberjepa/radial.py).

**Exploratory selection.** We tried several distance kernels on the old 153 examples, including means over all twelve calibration queries and individual training vectors. Those variants lost performance between directions. For the mixture above we swept sharpness 0.5, 1, 2, 4, 8, 16, 32 and 64, where `v = A / sharpness`. At 32 and 64 we saw 97.57% for speech, 99.47% for writing and 98.28% for motor programs. Use 32 for every new case. The old examples are development evidence only.

## New evaluation

- Use the [same three frozen models and earlier parent](word-transfer.md). Use the publisher's **development** partition of English [MSWC](https://mlcommons.org/datasets/multilingual-spoken-words/) as a second external panel. Reserve all 2,188 “right”, “left” and “down” clips for this evaluation, with the **1,771** from speakers absent in the prior seven-word test as primary. No “up” was available. Report separately all 1,299 valid occurrences of “east”, “west”, “south” and “north”. No recording in this partition has been used to fit, tune or choose a model or probe. No MLCommons training clip enters this study. The extra training partition is reserved for a separately labeled experiment.
- Generate 128 disjoint open TwoRoom starts, each with 32 equally spaced straight eight-step candidate programs and two families of curved motor inputs. Run each trajectory twice. At 16 choices keep the even-indexed candidates and an eight-pixel tolerance. At 32 choices use all programs and a four-pixel tolerance. Shuffle the candidates. Preserve a single eligible action per goal. Rotate each input through all choices and measure the turns between multiples of 90°. Use a fixed balanced random assignment of recordings to starts. Never choose the picture based on the word or the prediction. These are simulated choices in open space. There are no new obstacles in this test.
- Report the 16-choice result as primary. Compare the shared mixture to the original linear rule, the speech consistency fit, direct supervised speech fit, physical displacement, nearest hidden word, discrete routing and a known-source reference. The routing control explicitly uses nearest text key for words, supplied command mean for motors and predicted inverse action for images. This control knows more than the hidden readout. The known-source rule uses the label or direction only as a reference. A control that snaps the linear direction to the closest axis tests whether regular quantization suffices. All methods use exactly the same candidate forecasts.
- For writing, evaluate all four words on every scene. For motor inputs, evaluate every heading halfway between the relevant calibration grid points, plus two curved paths whose transverse terms have opposite order and zero sum. The 16-way panel uses odd multiples of 22.5°. The 32-way panel uses odd multiples of 11.25°. The straight and curved programs have different lengths. Direction is the target. For a further stress test, supply the final RGB image from the corresponding straight motion as a goal cue, without its coordinates, and test the same headings. Report the unedited inverse action separately. The model was trained for inverse actions with image goals. A hidden state queried for position using a picture need not resemble a direction word.
- Primary contrast is the mixture minus the original linear rule on fine turns, with speaker resampling over the 1,771 recordings. Also require a lower 95% bound above −2 percentage points for the difference against nearest text key on those clips, and against the original linear rule on writing, straight motor and both curved motor subsets. Average the three model scores before resampling. Use 20,000 draws of whole speakers for speech or complete starts for the others. Report the probability weight on the global rule by input to test for implicit routing. Treat the intervals as marginal and conditional on the fixed simulator bank and trained models. Image goals, new vocabulary and 32 choices are diagnostic. They do not enter the decision.

The test scripts, readout, source receipts, checkpoints and simulator traces are hashed before new predictions. These tests do not require the model to infer a rotation angle from language.

## Results

**The shared rule failed the joint criterion.** On 1,771 familiar-word recordings from 1,669 new speaker groups, it gained 35.11 percentage points over the linear map (paired 95% interval +33.77 to +36.46). It still trailed the nearest text key by 4.96 points (−5.71 to −4.23). The two-point allowance excluded that loss. Writing and all three program comparisons passed.

The percentages below average the three frozen fits. For each query, the 16-choice score averages 12 non-cardinal rotations, with the same scoring rule and simulator-verified options for every method.

| Query | Shared mixture | Global linear | Physical displacement | Explicit routing | Known direction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Familiar word, new speaker | 86.71 | 51.60 | 41.32 | 91.67 | 99.46 |
| Compass word | 27.76 | 9.74 | 14.74 | 43.32 | 99.56 |
| Written direction | 99.50 | 98.33 | 52.90 | 99.50 | 99.50 |
| Straight program | 98.22 | 98.22 | 98.19 | 99.75 | 99.75 |
| Left curve | 90.75 | 90.76 | 99.11 | 99.75 | 99.75 |
| Right curve | 86.75 | 86.74 | 98.89 | 99.75 | 99.75 |
| Image goal | 5.13 | 5.59 | 12.42 | 67.57 | 99.75 |

The mixture gave its global prediction 7.98% weight on the new voices and effectively 100% on motor programs. A single function differentiated these inputs implicitly. Its poor image performance led to the [imagined-action experiment](consequences.md) and the [shared command map](potential.md). Both reuse these cases and are exploratory.

[All results](scores/geometry/radial.csv) · [Per-fit and per-heading statistics](scores/geometry/radial.json) · [Lock](frozen/radial.json) · [Analysis](../../experiments/multimodal/radial_report.py) · [Archive](../artifacts/multimodal-radial.json)

### Recompute

Start with the [word transfer archives](word-transfer.md#reproduce-without-audio), then run the following.

```bash
python tools/artifacts.py fetch multimodal-radial
python -m experiments.multimodal.radial_report
```
