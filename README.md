# tiny-thermal-model

Temperature forecasting and valve control models for floor heating, small enough to run on an ESP32.

**Status (December 2026): experimental.** Models are trained and evaluated on a PC. Nothing has run on an ESP32 or controlled a heating system.

| Part | State |
|---|---|
| Temperature forecast 1 to 48 h ahead, real data of four rooms, one model | About 9 % better than assuming the temperature does not change, on the latest winters. On a room it never trained on, worse than assuming no change |
| [Valve model](docs/valve-study.md) from real records, four present values in | In simulation, slightly better than a tanh curve, not better than PI |
| Valve controller trained on **simulated** rooms | With a heating-need input, better than tanh and PI in simulation |
| Choosing the valve from the forecast | Not possible yet: the real data has no valve openings |

## Goal

A heated floor reacts hours late. A controller that only looks at the current temperature error cannot anticipate: it closes the valves after the room has overshot, and opens them after the room has cooled.

This project trains small models for two questions:

- **What will the room temperature be?** A forecast 1 to 48 hours ahead.
- **How far should the valve open?** A valve model that uses only what is known now.

On the device they run as plain C++ headers, without a machine learning library. The existing control curve stays as the fallback.

## Related projects

| Project | Role |
|---|---|
| [floor-heating-controller](https://github.com/nliaudat/floor-heating-controller) | ESPHome controller for the motorized valves. Heating logic and safety fallback stay there |
| tiny-thermal-model (this one) | Data preparation, training, evaluation and the resulting models |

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
- [Valve model study](docs/valve-study.md): how the valve model learns, and how it compares
- [Comparison with linear, tanh and PI](docs/comparison.md): every controller under identical conditions
- [Forecast model specification](docs/forecast-model-spec.md): everything needed to run it in a component, with test values
- [Forecast with valve openings, explained](docs/forecast-valves-model.md): a second version that also knows the past openings

The first two predate the code and describe the initial plan.

## Code

| Folder | Contents |
|---|---|
| [tools/raw_convert](tools/raw_convert/README.md) | Turns raw per-minute CSV files into the training table |
| `tools/analysis` | Measures how slowly the rooms react |
| [model](model/README.md) | Training, evaluation, quantization |
| [esphome](esphome/README.md) | Forecasting on an ESP32, without controlling anything |

The [baseline measurements](data/README.md) of one house are included, so the results can be reproduced. The forecast model is included too, in `model/output/`. Derived tables and the other models are not: the scripts build them.

## Next steps

1. Check the forecast on the rest of winter 2026/27 as it arrives: `model/score.py --since 2026-12-01`.
2. Record the valve openings, so that a model can learn what heating does.
3. Get data from more rooms and homes, to make it work for any room.
4. Run the [prediction-only package](esphome/README.md) on an ESP32. It is validated, not yet compiled.
5. Test the valve model against PI on one real room, before letting either replace the present curve.

## Licence

- **Code and documentation:** [MIT](LICENSE).
- **Measurements in `data/`:** [Creative Commons Attribution 4.0](data/LICENSE) (CC BY 4.0). Reuse them for any purpose, with credit to Nicolas Liaudat and a link to this repository.
