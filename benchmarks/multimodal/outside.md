# Can the predictor read sensors it has never trained on?

Feeding six accelerometer and gyroscope channels into the same network that reads arm position shows flexibility. Both kinds of signals were in training. Here we ask the harder question of what carries over to new instruments, units, sampling intervals and physical processes.

This extension has a development phase. We examined development forecasts from the [eleven-source primary model](model-card.md) before adding the larger calibration controls. The first pass exposed large errors in the home sensors. An eight-step forecast had 0.619 normalized error against 0.342 for repeating the last reading and 0.299 for linear regression. These findings also motivate the later study of sensor dynamics. The test portion is reserved for frozen comparisons.

## New measurements

| UCI collection | Individual records | Channels | Interval | 8 steps |
| --- | ---: | --- | ---: | ---: |
| [Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G) | 19,735 | 16 temperature and humidity readings, T1 and RH_1 through T8 and RH_8 | 10 min | 80 min |
| [Individual Household Electric Power Consumption](https://doi.org/10.24432/C58K54) | 138,350 | Seven power, voltage, intensity and submeter measurements | 15 min | 2 h |
| [Beijing Multi-Site Air Quality](https://doi.org/10.24432/C5RK5G) | 35,064 per station at 12 stations | Six pollutant and five numeric weather readings | 1 h | 8 h |

[Input manifest](outside.json) · [Attribution](../../THIRD_PARTY.md) · [Conversion](../../experiments/multimodal/outside_data.py) · [Forecasts](../../experiments/multimodal/outside.py)

Check every original timestamp before packing. Use the final minute as the clock for each non-overlapping 15-minute mean on the electricity data. Discard the trailing nine minutes. A missing minute makes the corresponding channel missing in that interval. Use the other recordings at their original rates. Exclude wind direction, time, station identity and metadata. Keep each recording separate. There is no information flow between stations.

Use the earliest 40% of each series for normalization and the fitted controls, the next 20% for development and the final 40% for test. Take floors at both boundaries. Normalize each channel by its early mean and population standard deviation among recorded values. Previous observations can cross the split boundary. Future labels must lie in the scored split.

## Same question at every origin

Ask for state at offsets 1, 4 and 8 with 64 observations through the current reading. Only numeric history enters the model. Keep explicit masks on missing values. No future controls or global date are supplied. Establish fixed blocks of 64 consecutive query times starting at the split boundary. Issue predictions on complete current readings. Require 32 or more valid previous pairs for comparison with the short-context methods. Score all methods on the same origins with all coordinates present at all three target times. Label availability does not select the history used to predict those labels.

The primary transfer check compares `unified_s0` directly against repeating the current reading and the fixed regression in each collection at offset eight. All three held-out fits use their original weights. Report the root mean squared error across scored origins and coordinates separately by delay. For Beijing, average the 12 station errors with equal weight. Do not combine datasets. Give paired descriptive intervals from resampling consecutive seven-day blocks with common dates across stations. Nearby readings are dependent and these records provide few independent environments. They do not establish a general forecasting law.

## What gets fitted?

| Method | Available information |
| --- | --- |
| `repeat`, `day` | Current value, or the reading one day before the requested target. Fall back to the current channel for a missing daily value. |
| `frozen` | Original neural forecast after applying the prefix normalization. |
| `reverse` | Reverse the order of the input channels and undo that reversal on output. A sensitivity test for dependence on channel position. |
| `prefix` | Fit a linear function of the current value and differences at lags 1, 2, 4, 8, 16, 32 and 63. Use all eligible origins whose targets are in the initial 40%. |
| `prefix_numeric`, `prefix_latent`, `prefix_joint` | Fit that same readout with the network's three forecast changes, predicted embeddings or both added as features. These checks were added after inspecting the initial development results. |
| `recent` | Fit on up to 256 completed pairs in the preceding 512 steps. Add the full 64-step change history and measurement masks to the lag features. |
| `numeric`, `latent`, `joint` | The recent fit plus predicted changes, predicted embeddings or both. |

The fitted methods use a [common context readout](../../fiber/multimodal/context.py) with no optimizer. Fit the future changes, with an unpenalized intercept and a ridge penalty of 0.02 times the squared weight norm added to mean squared loss summed over outputs. Center each feature block, divide by its root mean squared vector length with a floor of 0.0001, and cap vector length at three. All normalization here uses only the completed pairs. Replace missing lag differences with zero.

For the recent fits, every support origin plus eight must be at or before the first query in its block. Each block uses a fresh fit. A support example can include an earlier test outcome once the sensor has recorded it. This is online adaptation. The model parameters stay fixed. These rows answer a separate question from zero-update transfer. Fitting context does not make new sensor conventions interchangeable.

```bash
python -m pip install -e '.[multimodal]'
python tools/artifacts.py fetch multimodal multimodal-shared
python -m experiments.multimodal.outside_data --download
python -m experiments.multimodal.outside models/multimodal/unified_s0.pt --device cpu --split dev
python -m pytest -q tests/test_multimodal_context.py tests/test_multimodal_outside.py
```
