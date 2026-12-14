# From WISDM to a different phone study

This separate transfer check was specified while the first eleven-source models were training. It uses a different research group, recording format, sample rate and device. No MotionSense data enter training, feature fitting, calibration, checkpoint selection or the primary evaluation design.

[Fixed data and code digests](external.json) · [Evaluation code](../../experiments/multimodal/external_motion.py) · [Core evaluation plan](protocol.md)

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
