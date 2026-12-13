# Design

Proposals written before the code. What was built differs:

- The forecast has no valve input, as the records hold no valve openings, so "predict, then choose" is not possible yet. A separate [valve model](valve-study.md) predicts the opening directly.
- The device runs plain C++ headers, so neither `tflite_tabular` nor the component sketched below is needed.
- Nothing has run on an ESP32.

## Predict, then choose

1. The model predicts the room temperature for a **planned** valve opening.
2. The controller runs it for several openings.
3. It keeps the opening whose prediction is closest to the target.
4. If a sensor is missing or the model is unavailable, the existing control curve takes over.

A model trained to output the valve position directly would mostly learn to copy the current control curve.

## Thermal zones

Rooms that are open to each other are **one zone**, even with several valves. If they share one temperature sensor, their valves have mostly moved together, so the data cannot show what each one contributes.

- Use the average valve opening as the heating input, or a weighted average if one pipe loop is much longer or covers more floor.
- Apply the chosen opening to all valves of the zone at first.

## Model

- A very small feed-forward network. Past values are separate inputs, so no recurrent layer is needed.
- Input: `[1, N]` float32.
- Output: `[1, 1]`, the temperature **change** over the next hours.
- Input scaling is built into the model, so the device passes raw values.

Candidate inputs:

- room temperature now, and 1, 3 and 6 hours ago
- recent average valve opening
- planned valve opening
- water supply temperature
- outdoor temperature
- solar radiation
- time of day

## Running it on the device

[`tflite_tabular`](https://github.com/nliaudat/esphome_ai_component/tree/main/components/tflite_tabular) can already run such a model. It treats an output wider than one value as class scores, so several horizons (1 h, 3 h, 6 h) need either several models or a multi-value regression option.

An ESPHome configuration with a dummy `[1, 8] → [1, 1]` model has been validated for a classic ESP32. It has **not** been compiled, flashed or run.

`tflite_waveform` from the same repository does not fit: it is made for audio samples.

## Possible component: `tflite_forecast`

A generic component in `esphome_ai_component` that replaces hand-written YAML lambdas. It does not exist yet.

- reads the listed sensors and keeps their history
- builds the input vector with lags and time of day
- publishes one sensor per horizon, always as a number
- gives no prediction while history is incomplete, for example after a reboot
- runs "what if" predictions with a planned valve opening

Sketch of the configuration:

```yaml
tflite_forecast:
  - id: zone_forecast
    model: models/zone.tflite
    interval: 15min
    inputs:
      - sensor: room_temperature
        lags: [0h, 1h, 3h, 6h]
      - sensor: outdoor_temperature
      - sensor: supply_temperature
      - sensor: zone_valve
        lags: [1h]
    planned_input: zone_valve
    outputs:
      - horizon: 1h
        name: "Zone in 1 h"
      - horizon: 3h
        name: "Zone in 3 h"
```

The heating logic (try openings, apply limits, fall back) stays in the controller. The forecaster can then run for weeks without controlling anything.

The simpler alternative is to add multi-value regression to `tflite_tabular` and keep the history in lambdas. It is less work for one experiment, but gets messy with several zones.
