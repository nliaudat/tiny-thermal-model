# tiny-thermal-model

Room temperature forecasting for floor heating, small enough to run on an ESP32.

**Status: design notes only.** No model has been trained and no code has been written.

## Goal

A heated floor reacts hours late. A controller that only looks at the current temperature error cannot anticipate: it closes the valves after the room has overshot, and opens them after the room has cooled.

This project aims to predict the room temperature a few hours ahead with a small TensorFlow Lite model, so that a controller can choose the valve opening accordingly.

The model **predicts the temperature, it does not command the valve**. The controller tries several openings, keeps the one whose prediction is closest to the target, and falls back to its normal curve when no prediction is available.

## Related projects

| Project | Role |
|---|---|
| [floor-heating-controller](https://github.com/nliaudat/floor-heating-controller) | ESPHome controller for the motorized valves. Heating logic and safety fallback stay there |
| [esphome_ai_component](https://github.com/nliaudat/esphome_ai_component) | TFLite Micro runtime for ESPHome, used for inference |
| tiny-thermal-model (this one) | Data preparation, training, evaluation and the resulting model |

## Documents

- [Design](docs/design.md): model, inputs, deployment on the ESP32
- [Data and evaluation](docs/data.md): data needed, risks, how to judge a model
- [Prior art](docs/prior-art.md): existing models and projects

## Next steps

1. Export the history of one thermal zone.
2. Measure two baselines: "the temperature does not change", and a simple thermal (RC) model.
3. Train a first small network and compare it on days it has never seen.
4. Run the best model for a few weeks without letting it control anything.
5. Only then, let it choose valve openings.
