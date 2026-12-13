# Forecasting on the ESP32, without controlling anything

Publishes the predicted room temperature 1, 3, 6, 12, 24 and 48 hours ahead, so that it can be compared with what happens.

**State:** the configuration passes `esphome config` (ESPHome 2026.12.0-dev), and the code building the model inputs matches the Python on real data. It has **not been compiled or run** on a device.

## Use

1. The model is included: `model/output/forecast_model.h`, plain C++ that needs no extra component. To train it again: `python model/general.py`.
2. Change the entity ids in `example.yaml`.
3. Add `wifi_ssid` and `wifi_password` to a `secrets.yaml` in this folder.

```powershell
esphome run esphome/example.yaml
```

## Good to know

- **The first prediction comes after 48 hours.** The history is kept in memory, so a restart or an update starts it again.
- The model learned from four rooms of one house. On a room it never saw, such a model was worse than assuming no change.
- One room per device. The target is read from the `temperature` attribute, which a thermostat in heat/cool mode does not have.
- `forecast_features.h` needs no ESPHome, so it can be tested on a PC.
- `valve_features.h` adds the six valve inputs of the [second forecast version](../docs/forecast-valves-model.md). No package uses it yet.

## Checking the forecasts

Record the forecast sensors in Home Assistant and compare each with the temperature measured that many hours later. To score the same model on new raw data on a PC, use `model/score.py`.

This package does the forecast only. The [valve model](../docs/using-the-models.md#valve-model) is not part of it.

## Testing the controller on the dining room

`dining_valve.yaml` is a package for [floor-heating-controller](https://github.com/nliaudat/floor-heating-controller). It runs the controller with heating need for the dining open space: one sensor, channels 3, 4 and 5.

**State:** both modes pass `esphome config` on a copy of the controller. The code in its lambdas has **not been compiled**, and nothing has run on a device.

### Set up

1. `python model/controller.py`, then `python model/export_controller.py`.
2. Copy `model/output/controller_need.h` and `esphome/dining_valve.yaml` next to the controller's `config.yaml`.
3. Add to its `packages:`: `dining_test: !include dining_valve.yaml`
4. Set `dining_outdoor_entity` and `dining_solar_entity` if yours differ.

### 1. Watch (1 to 2 weeks)

Nothing moves differently. Compare in Home Assistant **Dining: model opening** with **Dining: tanh opening** and the room temperature. The heating need starts from a default and needs a few days to settle.

Go on only if the model opens when the room is cold, closes when it is warm, and never jumps without reason.

### 2. Drive the valves

In `config.yaml`, set channels 3, 4 and 5 to `packages/heating_channel_remote_controlled.yaml`, and include the package with control on:

```yaml
dining_test: !include {file: dining_valve.yaml, vars: {dining_control: "true"}}
```

The switch **Dining: model drives the valves** then selects the model or tanh. It is off after every restart. With a missing sensor or a lost Home Assistant connection the package falls back to tanh. It follows the **dining** thermostat only: the living and kitchen targets are ignored.

To go back, restore `heating_channel_tanh.yaml` for the three channels and remove `dining_control`.

### 3. Judge

The floor is slow: compare whole weeks, alternating model and tanh, with similar weather. Note the share of time within 0.5 °C of the target and the average opening.

### What a replay of the records shows

On the dining records of October 2025 to November 2026, the model would have opened almost as tanh did: 5.8 % on average against 7.6 %, differing by more than 20 points 3 % of the time. When more than 1 °C too cold it opens about 77 %, against nearly 100 %. A replay cannot show what the room temperature would have been.
