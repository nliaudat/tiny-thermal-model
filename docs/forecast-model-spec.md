# Forecast model specification

Everything needed to write a component that runs this model, for example `tflite_forecast` in [esphome_ai_component](https://github.com/nliaudat/esphome_ai_component). December 2026.

## What it does

Predicts how the temperature of a floor heated room **changes** over the next 1, 3, 6, 12, 24 and 48 hours, from the present values, 48 hours of history and the clock. It takes **no valve input**: it predicts, it does not say what to open.

```text
predicted temperature in H hours = room temperature now + output for H
```

## The file

`model/output/forecast.tflite`, written by `python model/general.py`. It is included in this repository, with the same model as plain C++ (`forecast_model.h`) and the list of its inputs (`forecast_report.json`). Running `general.py` again replaces them, and the test values below then no longer apply.

| Property | Value |
|---|---|
| Input | one tensor, float32, `[1, 30]` |
| Output | one tensor, float32, `[1, 6]`, **six regression values** in °C, not class scores |
| Order of outputs | 1, 3, 6, 12, 24, 48 hours |
| Operators | `FULLY_CONNECTED` only (ReLU is fused) |
| Layers | 30 → 80 ReLU → 40 ReLU → 6 linear |
| Size | about 25 KB |
| Scaling | none needed: it is built into the weights, pass the features as defined below |
| SHA-256 of the version tested here | `b0d9f1539718f6a0fbbcb0283f703be46998334a3c40e1168dbe667a62986720` |

It is five small networks merged into one, so most weights of the second layer are zero.

## Signals

| Signal | Unit |
|---|---|
| `room`: room temperature | °C |
| `target`: thermostat target | °C |
| `outdoor`: outdoor temperature | °C |
| `solar`: solar radiation | W/m² |
| local time (the training used `Europe/Zurich`) | |

## Inputs

`room` below is the room temperature **now**. `t` is now.

| Index | Name | Value |
|---|---|---|
| 0 | `room_level` | `room - 21` |
| 1 | `outdoor` | `outdoor - room` |
| 2 | `solar` | `solar / 500` |
| 3 | `target` | `target - room` |
| 4 to 9 | `past_room_1h`, `3h`, `6h`, `12h`, `24h`, `48h` | room temperature that long before `t`, minus `room` |
| 10 to 13 | `past_room_0_3h`, `past_target_0_3h`, `past_outdoor_0_3h`, `past_solar_0_3h` | means over `(t-3h, t]` |
| 14 to 17 | the same, `3_12h` | means over `(t-12h, t-3h]` |
| 18 to 21 | the same, `12_24h` | means over `(t-24h, t-12h]` |
| 22 to 25 | the same, `24_48h` | means over `(t-48h, t-24h]` |
| 26, 27 | `time_day_sin`, `time_day_cos` | `sin`, `cos` of `2π * (hour + minute/60) / 24` |
| 28, 29 | `time_year_sin`, `time_year_cos` | `sin`, `cos` of `2π * day_of_year / 365`, 1 January = 1 |

In every mean, **room, target and outdoor have `room` subtracted**, and **solar is divided by 500**.

### History

- Training used one reading per minute; a window counted only if at least 80 % of its values were present.
- [`esphome/forecast_features.h`](../esphome/forecast_features.h) is a working reference in plain C++: it stores a **15 minute average** per signal, 193 steps, and uses the step that ended `h` hours ago for `past_room_h`. On two weeks of recorded data its predictions differed from those of the training code by 0.006 °C on average, 0.06 °C at most.
- A window `(t-b, t-a]` hours is then the steps `4a` to `4b - 1` ago, step 0 being the one just closed.

### No prediction when

- less than 48 hours are recorded, for example after a restart;
- a signal is missing now, a `past_room` value is missing, or a window is under 80 %;
- the time is not set.

Never fill in zeros: publish nothing.

## Range seen in training

1 % and 99 % of the training samples. Far outside, the output means little.

| Input | 1 % | median | 99 % |
|---|---|---|---|
| `room_level` | -3.2 | 1.2 | 2.7 |
| `outdoor` (minus room) | -28 | -16 | -1 |
| `solar / 500` | 0 | 0 | 1.1 |
| `target` (minus room) | -4.1 | -0.9 | 7.9 |
| `past_room_1h` | -0.35 | 0 | 0.30 |
| `past_room_48h` | -1.5 | 0 | 1.4 |

Only heating months (October to April) were used. Outdoor warmer than the room was never seen.

## Accuracy

Mean absolute error in °C on winter 2025/26 onwards, rooms of the training house:

| Ahead | 1 h | 3 h | 6 h | 12 h | 24 h | 48 h |
|---|---|---|---|---|---|---|
| Model | 0.074 | 0.124 | 0.171 | 0.218 | 0.277 | 0.368 |
| "No change" | 0.077 | 0.140 | 0.200 | 0.256 | 0.289 | 0.388 |

About 9 % better than assuming no change. On a room it never trained on, a model of this kind was **worse** than assuming no change. It learned from four rooms of one house.

## Test values

[`forecast-test-vectors.json`](forecast-test-vectors.json) holds input vectors and the outputs of the version above, computed with LiteRT on a PC. A device should match within 0.001 °C. The first case is a constant history, which also tests the feature code: feed the listed constant signals for 48 hours.

## For a component

What `tflite_tabular` does not do today, as of its `dev` branch at commit `2f4af99`:

1. **Several regression outputs.** It reads more than one output as class scores.
2. **History.** Keeping 48 hours per signal and building the lags and means.
3. **Refusing to predict** while something is missing.

Wanted behaviour:

- Configure the four sensors, a time source and one published sensor per horizon.
- Build the inputs itself, in the order above. A generic design would let the YAML list signals, lags, windows and offsets; this model needs: "minus present room" for temperatures, division by 500 for solar, and the four clock features.
- Publish `room + output`, or the change, as chosen.
- Say how many hours of history it has.
- Keep predicting only: heating control and safety limits stay outside.
- Optional: keep the history over a restart.

A sketch, not a required syntax:

```yaml
tflite_forecast:
  - id: dining_forecast
    model: models/forecast.tflite
    room: dining_temperature
    target: dining_target
    outdoor: outdoor_temperature
    solar: solar_radiation
    time_id: ha_time
    outputs:
      - hours: 1
        name: "Dining in 1 h"
      - hours: 6
        name: "Dining in 6 h"
```

## Other models of this repository

They give one value, so `tflite_tabular` already loads them (`esphome config` passes on ESP32 and ESP32-C3; not compiled or run).

| File | Input `[1, N]`, raw values | Output |
|---|---|---|
| `controller_need.tflite` | outdoor, solar, room, target, heating need | valve 0 to 1 |
| `controller.tflite` | outdoor, solar, room, target | valve 0 to 1 |
| `valve.tflite` | outdoor, solar, room, target | valve, limit to 0..1 |

Heating need and their limits are described in [using-the-models.md](using-the-models.md) and [comparison.md](comparison.md).

## Licence

Code [MIT](../LICENSE); measurements [CC BY 4.0](../data/LICENSE).
