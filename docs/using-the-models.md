# Using the model files

What each file in `model/output/` expects. **None has run on an ESP32 or controlled a heating system.** For the forecast, an ESPHome package that only publishes predictions is in [esphome](../esphome/README.md); it computes the inputs below. There is no package for the valve models yet. The wider plan is in [design.md](design.md).

| File | Made by | Input | Output |
|---|---|---|---|
| `forecast_model.h` | `general.py` | 30 computed features | temperature change after 1, 3, 6, 12, 24 and 48 h, °C |
| `forecast.tflite` | `general.py` | the same | the same, `[1, 6]` |
| `per_horizon/forecast_<hours>h.tflite` | `forecast.py`, `improve.py` | 30 computed features | one change, °C: for study |
| `valve_model.h`, `valve.tflite` | `valve.py` | outdoor, solar, room, target, raw values | valve, limit to 0..1 |
| `controller.tflite` | `controller.py` | outdoor, solar, room, target | valve 0 to 1 |
| `controller_need.tflite` | `controller.py` | the same, plus heating need | valve 0 to 1 |
| `controller_rooms.tflite` | `calibrate.py` | the same, plus heating need | valve 0 to 1 |
| `controller_need_*.espdl` | `quantize.py` | 5 **scaled** features | valve 0 to 1 |

`forecast_model.h` is the same model as plain C++, with a `thermal::predict(features, change)` function and no library. It is what the ESPHome package runs; `tflite_tabular` cannot read six outputs as values. All `.tflite` files take and give float32. Temperatures are in °C and solar radiation in W/m².

## Valve model

```cpp
#include "valve_model.h"

float valve = thermal_valve::valve_opening(outdoor, solar, room, target);  // 0 to 1
```

Nothing to store and no waiting after a restart. It opens about 1 % at target, 44 % when 0.5 °C too cold and 98 % at 1 °C. The model does not check its inputs: handle a missing sensor before calling it. Results and limits are in [valve-study.md](valve-study.md).

## Forecast inputs

The device computes these, in this order. `room` is the present room temperature; the names are those of `forecast_report.json`.

| # | Name | Value |
|---|---|---|
| 1 | `room_level` | room − 21 |
| 2 | `outdoor` | outdoor − room |
| 3 | `solar` | solar / 500 |
| 4 | `target` | target − room |
| 5 to 10 | `past_room_1h` ... `48h` | room 1, 3, 6, 12, 24 and 48 h ago, − room |
| 11 to 26 | `past_<signal>_<window>` | for each window 0–3, 3–12, 12–24, 24–48 h ago: mean room, target and outdoor, each − room, then mean solar / 500 |
| 27, 28 | `time_day_sin`, `cos` | of 2π × local hour / 24 |
| 29, 30 | `time_year_sin`, `cos` | of 2π × day of year / 365 |

The predicted temperature is `room` + output.

Training means are built from one value per minute, and a window needs at least 80 % of its values. So the device has to keep 48 hours of history, and give no prediction until it has it, for example after a reboot.

## Heating need

The average valve opening divided by the average difference between room and outdoor temperature, over about 2 days. With a step of 15 minutes:

```text
keep   = 1 - 1/192
effort = keep * effort + (1 - keep) * valve
demand = keep * demand + (1 - keep) * (room - outdoor)
need   = effort / max(demand, 3)
```

Start with `effort = 0.2` and `demand = room - outdoor`. Compute `need` before adding the present step. It settles only after some days.

## Scaled features for ESP-DL

`(target - room) / 2`, `(room - 21) / 3`, `(outdoor - 7) / 10`, `solar / 500`, `need * 50`, in this order.

## Before controlling anything

1. Run the model beside the normal controller and only log its output.
2. Compare predictions with what happened, for weeks.
3. Keep the normal control curve as the fallback, for a missing sensor or an unavailable model.
4. Limit what the model may change, and be able to switch it off.
