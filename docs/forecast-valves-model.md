# Forecast with valve openings, explained

A second version of the forecast model that also knows how far the room's valve has been open. It sits next to the [first version](forecast-model-spec.md), which stays unchanged. December 2026.

## In short

| | [First version](forecast-model-spec.md) | This version |
|---|---|---|
| Predicts | change of the room temperature after 1, 3, 6, 12, 24 and 48 hours | the same |
| Inputs | 30 | 36: the same 30, then 6 about the valve |
| Needs | 48 hours of temperatures, target and weather | the same, and 48 hours of valve openings |
| Error compared with "no change" | -8.8 % | -10.5 % |
| Files in `model/output/` | `forecast.tflite`, `forecast_model.h` | `forecast_valves.tflite`, `forecast_valves_model.h` |

It predicts. It does **not** say how far to open a valve, and must not be used to choose one (see [below](#why-it-cannot-choose-the-opening)).

## Why the valve helps

Floor heating reacts late. Water that went through the floor hours ago is still warming the room, and the room temperature alone does not show it yet. The past openings do: they say how much heat is on its way.

## The six new inputs

| Index | Name | Value |
|---|---|---|
| 30 | `valve_now` | present opening, 0 (closed) to 1 (full) |
| 31 | `valve_0_3h` | mean opening over `(t-3h, t]` |
| 32 | `valve_3_12h` | mean over `(t-12h, t-3h]` |
| 33 | `valve_12_24h` | mean over `(t-24h, t-12h]` |
| 34 | `valve_24_48h` | mean over `(t-48h, t-24h]` |
| 35 | `valve_known` | 1 |

The valve is the one of the room being predicted. A controller reports percent: divide by 100. Inputs 0 to 29 are exactly those of the [first version](forecast-model-spec.md#inputs).

**No valve history, no prediction.** `valve_known` exists because winters before April 2024 have no recorded openings, so training used zeros and `valve_known = 0` for them. That does not make a usable fallback: run like this on the test winters, the model was 2.7 % **worse** than "no change". After a restart, wait 48 hours, or run the first version.

## The file

| Property | Value |
|---|---|
| Input | one tensor, float32, `[1, 36]` |
| Output | one tensor, float32, `[1, 6]`, six regression values in °C |
| Operators | `FULLY_CONNECTED` only (ReLU is fused) |
| Layers | 36 → 80 ReLU → 40 ReLU → 6 linear (five small networks merged) |
| Scaling | none: it is built into the weights |
| SHA-256 | `9fa4f4cd6952ad407ee59da2641c7d86d1d65a1dbaa6eacb1787ec31f6f8bd56` |

[`forecast-valves-test-vectors.json`](forecast-valves-test-vectors.json) holds five input vectors and their outputs, to check a port.

On the device, [`esphome/forecast_features.h`](../esphome/forecast_features.h) builds inputs 0 to 29 and [`esphome/valve_features.h`](../esphome/valve_features.h) builds 30 to 35:

```cpp
thermal::History history;
thermal::ValveHistory valves;

// about once a minute
history.add(room, target, outdoor, solar);
valves.add(position_percent / 100);

// every 15 minutes
history.close_step();
valves.close_step();

float x[36], change[6];
if (history.features(hour, day_of_year, x) && valves.features(x + 30))
  thermal_valves::predict(x, change);  // room temperature in 1 h = room + change[0]
```

## How good it is

Mean absolute error in °C, winter 2025/26 onwards, rooms of the training house:

| Ahead | 1 h | 3 h | 6 h | 12 h | 24 h | 48 h |
|---|---|---|---|---|---|---|
| With valves | 0.073 | 0.122 | 0.167 | 0.218 | 0.273 | 0.354 |
| First version | 0.074 | 0.124 | 0.171 | 0.218 | 0.277 | 0.368 |
| "No change" | 0.077 | 0.140 | 0.200 | 0.256 | 0.289 | 0.388 |

The gain over the first version is real but small. Trained again and again with other random starts, the valve version stayed ahead by about 3 points (95 % range 1.4 to 4.5 over 33 test weeks, see [the study](model-study.md#valve-openings-as-inputs)). The first version's published networks were a lucky draw, so the two published files differ by less than that.

## What the model relies on

Each group of inputs was shuffled between samples, so that it carried no information, and the error measured again. A larger increase means the model leans on the group more. Groups overlap, so the figures do not add up.

| Inputs | Error increase when shuffled |
|---|---|
| Past room temperature | 13.5 % |
| Present room, outdoor, sun and target | 11.9 % |
| Past outdoor temperature and sun | 6.1 % |
| Valve openings | 5.4 % |
| Past target | 4.7 % |
| Clock and season | 4.2 % |

## Why it cannot choose the opening

The same test situations were given to the model three times, changing only the openings:

| All openings set to | 1 h | 3 h | 6 h | 12 h | 24 h | 48 h |
|---|---|---|---|---|---|---|
| closed | -0.014 | -0.033 | -0.049 | -0.037 | -0.025 | -0.037 |
| half open | +0.005 | +0.022 | +0.031 | +0.005 | +0.002 | +0.000 |
| fully open | -0.006 | +0.013 | +0.018 | -0.064 | -0.011 | -0.003 |

(mean predicted change in °C)

A heated floor would give a room that gets steadily warmer the more its valve is open. The model does not: after 12 hours, a fully open valve gives a **colder** prediction than a closed one. It learned from a house where the control formula opened the valve when the room was cold, so an open valve also means "it is cold here". The model uses that as a clue for forecasting, which is fine, but it is not the effect of heating.

To learn that effect, the openings have to be varied on purpose for some weeks, independently of the room temperature.

## Limits

- Four rooms of one house, heating months only. On a room it never saw, the first version was worse than "no change"; assume the same here.
- The device code keeps 15 minute averages, training used single minutes. On two weeks of the bathroom, predictions differed by 0.007 °C on average; 99 % of moments were within 0.12 °C, the worst was 0.33 °C after a sudden temperature jump.
- Compiled and compared on a PC only. Nothing has run on an ESP32.

## Rebuild it

```powershell
python model/export_valves.py
```

It needs `data/raw_data/ch<n>_valve_position.csv` (n = 4, 6, 7, 8), which are not part of the published data.
