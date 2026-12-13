# Forecast model study

December 2026. Real measurements from `data/raw_data` only. Reproduce with:

```powershell
python model/forecast.py
```

The model predicts how the room temperature changes 1 to 48 hours ahead. It does not know which room it is.

| Data | Winters |
|---|---|
| Training | 2022/23 and 2023/24 |
| Validation: stops the training, chooses the inputs | 2024/25 |
| Test: only reported | 2025/26 and 2026/27 up to November |

Errors are mean absolute errors in °C on the test winters. "No change" assumes the temperature stays as it is.

The study ran in steps. **The model now used is the one under [One model for the device](#one-model-for-the-device): 8.8 % better than "no change".** The first result below is its starting point.

## Result

| | 1 h | 3 h | 6 h | 12 h | 24 h | 48 h |
|---|---|---|---|---|---|---|
| No change | 0.077 | 0.140 | 0.200 | 0.256 | 0.289 | 0.388 |
| Network, trained 2022-24 | 0.081 | 0.143 | 0.197 | 0.245 | 0.293 | 0.383 |
| **Network, 2024/25 added** | **0.075** | **0.126** | **0.174** | **0.225** | **0.281** | **0.373** |

This first model was 7 % better than "no change" on average, and up to 13 % at 6 hours.

It has two hidden layers (32 and 16 neurons) and 30 inputs: the present values, 48 hours of history, and the time of day and of year.

## What was tested

| Change | Effect on the test winters |
|---|---|
| Add the 2024/25 winter to the training | **Clear gain**: from 0.5 % worse to 7 % better than "no change" |
| Add 48 h of history | Large gain over the 4 present values alone (network: from 12 % worse to about level) |
| Add time of day and of year | Very small |
| Add the water temperatures (training on 2024/25 only) | Gain: from 11 % to 6 % worse than "no change" |
| Add a perfect weather forecast | None |
| Linear model instead of a network | Slightly worse with history, better with 4 inputs only |
| Much larger model (gradient boosting) | Better up to 6 h, worse at 24 and 48 h: no large reserve left |
| Predict a room never seen in training | 12 % worse than "no change" |

## Reading the result

- **The data matters more than the model.** The one clear gain came from training on a winter heated the same way as the test. The first two training winters used another control formula.
- **Not yet fit for any room.** On a room it never saw, the model is worse than "no change". Four rooms of one house are too few to learn from.
- **The gains are small** because the rooms are held very steady.
- **It does not choose the heating.** It has no valve input, so it cannot say what another opening would do.

The retraining was tried after seeing the other test results, so treat its 7 % as slightly optimistic until another winter confirms it. Three training seeds differed by 0.006 °C at most.

## Second round

Reproduce with `python model/improve.py`. Each change was judged on two earlier winters (train on the winters before, judge on 2023/24 and on 2024/25). Scores are the error relative to "no change": below 1 is better.

| Change | 2023/24 | 2024/25 | Mean |
|---|---|---|---|
| As before | 0.933 | 1.050 | 0.991 |
| Smaller network, 16 and 8 neurons | 0.938 | 1.008 | 0.973 |
| Latest training winter counts double | 0.933 | 1.025 | 0.979 |
| History up to 96 h | 0.934 | 1.040 | 0.987 |
| Stronger regularisation | 0.933 | 1.045 | 0.989 |
| Larger network, 64 and 32 neurons | 0.924 | 1.106 | 1.015 |
| Heating calculated from the control formulas | 0.940 | 1.095 | 1.017 |
| A sample every 5 minutes instead of 15 | 0.948 | 1.294 | 1.121 |

No single change made a clear difference, and combining the helpful ones did not help (1.003). More samples of the same winters add nothing.

**Averaging five models** (the smaller network, five random starts) did help on the test winters:

| | 1 h | 3 h | 6 h | 12 h | 24 h | 48 h | vs no change |
|---|---|---|---|---|---|---|---|
| Single model, first round | 0.075 | 0.126 | 0.174 | 0.225 | 0.281 | 0.373 | -7.1 % |
| Smaller network, single | 0.075 | 0.127 | 0.176 | 0.223 | 0.282 | 0.377 | -6.8 % |
| **Average of five** | **0.074** | **0.124** | **0.171** | **0.218** | **0.277** | **0.368** | **-8.8 %** |

The five are merged into one network of 80 and 40 neurons with identical output. The test winters have now been looked at several times: the next winter is the real check.

## One model for the device

`python model/general.py` trains the chosen network (the merged five) and keeps all six times ahead in **one model**: `[1, 30]` in, six temperature changes out. Its test errors are those of "Average of five" above, 8.8 % better than "no change".

The device runs it as plain C++ (`model/output/forecast_model.h`, about 24 KB of weights), so no TensorFlow Lite component is needed. On a PC, the C++ and `forecast.tflite` differ by less than 0.00001 °C.

A variant with the time ahead as a 31st input, one output, was tried: 7.7 % better than "no change", so it was not kept.

"One model" refers to the times ahead only: it is still no better than "no change" on a room it never saw (see above).

## Valve openings as inputs

The openings are recorded since April 2024. `model/with_valves.py` adds those of the room's own valve: now, and averaged 0-3, 3-12, 12-24 and 24-48 hours ago, plus a flag for winters without them. Only openings up to the moment of the prediction are used. Its data files are not part of the published raw data.

Error compared with "no change", same network and winters, test on 2025-26 onwards (33 weeks):

| | without valves | with valves |
|---|---|---|
| 5 networks merged, four different sets | -7.5 to -8.8 % | -10.5 to -11.0 % |
| single networks, mean of 20 | -6.3 % | -8.4 % |
| trained on 2024-25 only, 5 merged | -4.3 % | -4.5 % |

With all 20 networks averaged and the test weeks drawn again at random, the gain is 3.0 points, 95 % range 1.4 to 4.5, and it holds at every time ahead. It is small in degrees: at 48 hours, 0.368 becomes 0.354 °C in the first set.

The first published model does not use the valves; a [second version](forecast-valves-model.md) does. This result says nothing about what a different opening would do: the openings were decided by the control formula from the room temperature.

## Next improvements

1. Retrain after each winter.
2. Add the water temperatures to the main model once two winters have them.
3. Record more rooms, or rooms of other homes, to make it work for any room.
4. Vary the openings on purpose for a while, so that a model can learn what heating does and choose them.

## Files

`model/output/forecast_model.h` and `forecast.tflite`, from `general.py`. Their inputs are computed features, listed in order in `model/output/forecast_report.json`, not raw values. The separate models of `forecast.py` and `improve.py` are written to `model/output/per_horizon/`. Nothing has been tested on an ESP32.
