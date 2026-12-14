# From WISDM to a different phone study

This separate transfer check was specified while the first eleven-source models were training. It uses a different research group, recording format, sample rate and device. No MotionSense data enter training, feature fitting, calibration, checkpoint selection or the primary evaluation design.

[Fixed data and code digests](external.json) · [Evaluation code](../../experiments/multimodal/external_motion.py) · [Core evaluation plan](protocol.md)

The [temporal follow-up](temporal.md#do-the-gains-travel) retests this same participant set after changing the shared numeric representation. The original comparison below remains fixed.

## Results on the 24 new participants

The [frozen](frozen/shared.json) primary network correctly named **79.38%** of activities given five options and **51.91%** given all 18. A linear classifier fitted to motion features on WISDM scored **88.26%** and **69.34%** respectively. The difference was −8.89 percentage points [−13.44, −3.89] for five choices and −17.43 [−23.09, −11.81] for 18. The same five activities occur in both tests.

[Scores, intervals and confusion matrices](scores/external.json) · [All predictions and individual errors](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-external.zip) · [Manifest](../artifacts/multimodal-external.json) · [Analysis](../../experiments/multimodal/external_report.py)

| Phone-trained predictor | 5 options | 18 options | 50 ms error | 200 ms | 400 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fiber, seed 0 | 79.38% | 51.91% | 1.400 | 1.384 | 1.337 |
| Fiber, seed 42 | 84.10% | 57.92% | 1.400 | 1.384 | 1.331 |
| Fiber, seed 3072 | 81.56% | 57.36% | 1.404 | 1.382 | 1.336 |
| Mean of three runs | 81.68% | 55.73% | 1.401 | 1.383 | 1.335 |
| Separate linear classifier and autoregression | 88.26% | 69.34% | 1.339 | 1.288 | 1.282 |
| Repeat the current reading | | | 1.634 | 2.036 | 2.144 |

Errors are root mean squared deviations in WISDM-normalized units. At 400 ms the primary model improved on holding still by 0.806 [0.678, 0.938], but had 0.055 [0.023, 0.089] more error than autoregression. The unadjusted 95% intervals resample 24 people 20,000 times. Each person's five activity averages receive equal weight. Each fit sees the same people.

### Where did the extra choices hurt?

In the primary model jogging stayed at 186 correct out of 192 windows under both candidate lists. Sitting went from 139 to 25 of 192 and standing from 175 to 55. The model called 74 standing windows “folding clothes” when given all 18 choices. A phone in a pocket may record little about hand activity. The confusion counts show which answers competed. They cannot tell us the cause.

Reversing the sign of acceleration in the sensor conversion gave 69.13% and 49.06% for the primary model and 87.43% and 77.05% for the linear classifier. The original convention remains the reported one.

To audit these values after downloading the output ledgers, run `python tools/artifacts.py fetch multimodal-external` and `python -m experiments.multimodal.external_report`. The steps below repeat inference from the source data.

## Use a second collection

[MotionSense](https://github.com/mmalekzadeh/motion-sense/tree/261cb0d60611a049ab38127738e42cc510ed50f4) provides measurements from 24 participants carrying an iPhone 6s in a front pocket. Malekzadeh, Clegg, Cavallaro and Haddadi describe this work in [Mobile Sensor Data Anonymization](https://doi.org/10.1145/3302505.3310068). Use the combined 50 Hz DeviceMotion archive only. No subject attributes are read. The separate accelerometer and gyroscope archives have different lengths for all 360 trials. Their row numbers cannot safely serve as common timestamps.

The combined archive has 1,412,865 readings across 360 trials. Each participant contributes 15 trials. At 20 Hz tick k take original row floor(5k/2). The file includes row numbers but lacks source timestamps. We assume the nominal 50 Hz clock. This conversion never interpolates with future readings. It may alias high-frequency motion. Use four equally spaced valid origins per trial. Each history contains 64 observations. Keep 1,440 predictions but use people as the units of replication.

[Apple's gravity and user acceleration vectors](https://developer.apple.com/documentation/coremotion/cmdevicemotion) are summed and multiplied by −9.80665 to approximate the [Android accelerometer convention](https://developer.android.com/develop/sensors-and-location/sensors/sensors_motion). Keep the three [angular rates](https://developer.apple.com/documentation/coremotion/cmrotationrate) as provided. We have no common physical calibration experiment across studies. Report the opposite sign as a sensitivity check on both history and targets. Never choose a sign by accuracy. Do not fit rotations, demographic predictors, device-specific parameters or normalization on this collection.

## Frozen questions

Use the three eleven-source training seeds from the [primary plan](protocol.md) and the two fixed WISDM linear controls. The primary checkpoint remains `unified_s0`. Calibration comes entirely from WISDM training phones. Use the same pretrained byte encoder for all choices.

1. Which activity best describes this history? Score top choice among five shared descriptions, then also among **all 18 training descriptions**. Map both upstairs and downstairs to “using stairs”. The five-way setting gives the model the candidate set. It is easier than finding the corresponding words among 18.
2. What will the six measured values be after 50, 200 and 400 ms? Compare standardized RMSE with a WISDM autoregression and holding the last reading constant.

Average windows within each participant and shared activity, then weight the five activities and 24 participants equally. For errors take the square root after the averaging. Report per-activity accuracy and paired participant intervals. All labels and trial boundaries are available to the scorer. Only six observed axes enter the prediction. This experiment checks transfer of the existing activity vocabulary. It cannot establish general recognition of unseen activities.

## Reproduce

Obtain the WISDM regression parameters from the [intervention archive](../artifacts/multimodal-interventions.json). Obtain the three frozen fits separately. The preparation step fetches only the motion archive and checks its SHA-256 before reading any measurements.

```bash
python tools/artifacts.py fetch multimodal-interventions
python -m experiments.multimodal.external_motion prepare --download
python -m experiments.multimodal.external_motion test --models \
  models/multimodal/unified_s0.pt models/multimodal/unified_s42.pt models/multimodal/unified_s3072.pt
```

Dataset credit and terms are in [THIRD_PARTY.md](../../THIRD_PARTY.md). The output ledgers contain scores, predicted classes and opaque trial indices. No sensor traces, names or demographic data are included.
