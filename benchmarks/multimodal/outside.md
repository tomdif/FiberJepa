# Can the predictor read sensors it has never trained on?

Feeding six accelerometer and gyroscope channels into the same network that reads arm position shows flexibility. Both kinds of signals were in training. Here we ask the harder question of what carries over to new instruments, units, sampling intervals and physical processes.

This extension has a development phase. We examined development forecasts from the [eleven-source primary model](model-card.md) before adding the larger calibration controls. The first pass exposed large errors in the home sensors. An eight-step forecast had 0.619 normalized error against 0.342 for repeating the last reading and 0.299 for linear regression. These findings also motivate the later study of sensor dynamics. The test portion was reserved for frozen comparisons.

## Held-out results

**The original eleven-source model failed this transfer check.** At eight steps, its seed-0 forecast was much worse than repeating the current reading on home sensors. The paired differences on electricity and air measurements were inconclusive. Reversing the channels changed home error from 0.975 to 0.770 even though the underlying signals were the same.

The [new shared sensor readout](dynamics.md) improved on all three collections. The independent estimate trained on generated signals alone accounts for most of the gain. It did slightly better on home sensors and appreciably better on air measurements. The joint model did slightly better on power. The same model and coefficients were used for all 14 series. We used early observations to set units in all cases.

| Eight-step normalized RMSE ↓ | Home | Power | Air |
| --- | ---: | ---: | ---: |
| Scored origins | 7,886 | 53,688 | 147,173 |
| Repeat last value | 0.3825 | 1.0650 | 0.9063 |
| Previous day | 0.8280 | 1.0703 | 1.0018 |
| `unified_s0` | 0.9751 | 1.0657 | 0.9354 |
| `unified_s42` | 1.1183 | 1.0872 | 1.0269 |
| `unified_s3072` | 1.2244 | 1.0395 | 0.9174 |
| `precision11_latent` | 0.8941 | 1.1305 | 1.0000 |
| Independent dynamics only | 0.3574 | 0.9007 | 0.7738 |
| `adaptive11_s0` | 0.3605 | 0.8973 | 0.7852 |
| `adaptive11_s0` with reversed channels | 0.3575 | 0.8922 | 0.7812 |

**How much does fitting on the new instrument help?** Ordinary regression fitted to the first 40% beat every uncalibrated neural forecast at eight steps. Including the adaptive model's predicted changes and latent representations in that regression reduced error by a further 0.0045, 0.0048 and 0.0056. The paired 95% intervals for these changes were [−0.0072, −0.0020], [−0.0070, −0.0023] and [−0.0085, −0.0023]. On two of the three collections adding only the numeric forecast did a little better than including the latent values too. The result does not isolate a benefit of the learned embedding beyond the numerical signal model.

| Fitted eight-step comparison | Home | Power | Air |
| --- | ---: | ---: | ---: |
| Early regression | 0.3473 | 0.8263 | 0.7330 |
| Add adaptive changes | 0.3396 | 0.8238 | 0.7262 |
| Add adaptive embeddings | 0.3515 | 0.8237 | 0.7342 |
| Add both | 0.3428 | 0.8216 | 0.7274 |
| Recent regression | 0.3876 | 0.8465 | 0.7752 |
| Recent with both | 0.4133 | 0.8770 | 0.8130 |

The short rolling context was worse than the early fit. Additional features made it worse again. Delays matter too. At one step the adaptive home forecast scored 0.0880 and repeating the measurement gave 0.0871. A good result at one horizon provides limited evidence at another.

The 208,747 timestamps are highly dependent. Use 20,000 shared draws of calendar blocks starting at each split boundary, including the last short block. Retain each sampled week's actual number of valid origins, take a square root within each station, then give each station the same weight. Only eight home weeks, 83 power weeks and 84 air weeks enter the final split. Intervals are descriptive, with no adjustment for multiple comparisons. This is the first adaptive fit on these collections. Its design followed the earlier development findings.

[Every delay and model](scores/outside/forecast.csv) · [Home](scores/outside/test_house.json) · [Power](scores/outside/test_power.json) · [Air and individual stations](scores/outside/test_air.json) · [Forecast ledgers](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-outside.zip) · [Manifest](../artifacts/multimodal-outside.json)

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

### Rebuild both partitions without the original recordings

```bash
python tools/artifacts.py fetch multimodal-outside
python -m experiments.multimodal.outside_report
```

The [report](../../experiments/multimodal/outside_report.py) checks the evidence hashes, split boundaries, support timing, matched origins and shared controls before recomputing the intervals. After preparing the UCI recordings, add `--raw` to reconstruct eligibility and verify every hold error directly. For a new forecast run, fetch `multimodal-refinement` and `multimodal-adaptive` as well. Run `outside` on each model and `outside_scalar` separately with `--split dev` or `--split test` and a new output path.
