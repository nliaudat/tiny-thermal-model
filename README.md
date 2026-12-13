# tiny-thermal-model

Room temperature forecasting for floor heating, small enough to run on an ESP32.

**Status (December 2026): experimental.** Models are trained and evaluated on a PC. Nothing has run on an ESP32 or controlled a heating system.

| Part | State |
|---|---|
| Temperature forecast, 1 to 48 h ahead, real data of four rooms | About 9 % better than "the temperature does not change" on the latest winters. Worse than that on a room it never trained on |
| Valve controller for any room, trained on **simulated** rooms | Better than a tanh curve and PI in simulation only |
| Choosing the valve from the forecast | Not possible yet: the real data has no valve openings |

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

How to:

1. [Collect data](docs/collecting.md): what to record, export, training tables
2. [Train](docs/training.md): set up, which script, how to judge the result
3. [Use the model files](docs/using-the-models.md): inputs, outputs, precautions

Background:

- [Design](docs/design.md): model, inputs, deployment on the ESP32
- [Data and evaluation](docs/data.md): data needed, risks, how to judge a model
- [Prior art](docs/prior-art.md): existing models and projects
- [Floor heating inertia](docs/floor-heating-inertia.md): how slowly floor heating reacts, with references
- [Forecast model study](docs/model-study.md): which inputs and models were tested, and the results

The first two predate the code and describe the initial plan.

## Code

| Folder | Contents |
|---|---|
| [tools/raw_convert](tools/raw_convert/README.md) | Turns raw per-minute CSV files into the training table |
| `tools/analysis` | Measures how slowly the rooms react |
| [model](model/README.md) | Training, evaluation, quantization |
| [esphome](esphome/README.md) | Forecasting on an ESP32, without controlling anything |

Data and trained models are not in the repository: they come from a private home.

## Next steps

1. Check the forecast on the rest of winter 2026/27 as it arrives: `model/score.py --since 2026-12-01`.
2. Record the valve openings, so that a model can learn what heating does.
3. Get data from more rooms and homes, to make it work for any room.
4. Run the [prediction-only package](esphome/README.md) on an ESP32. It is validated, not yet compiled.
5. Only then, let it choose valve openings.
