# Forecasting on the ESP32, without controlling anything

Publishes the predicted room temperature 1, 3, 6, 12, 24 and 48 hours ahead, so that it can be compared with what happens.

**State:** the configuration passes `esphome config` (ESPHome 2026.12.0-dev), and the code building the model inputs matches the Python on real data. It has **not been compiled or run** on a device.

## Use

1. Train the model, which is not in the repository: `python model/general.py`. It writes `model/output/forecast_model.h`, plain C++ that needs no extra component.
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

## Checking the forecasts

Record the forecast sensors in Home Assistant and compare each with the temperature measured that many hours later. To score the same model on new raw data on a PC, use `model/score.py`.

This package does the forecast only. The [valve model](../docs/using-the-models.md#valve-model) is not part of it.
