# Model

Training, evaluation and quantization. The data comes from `data/raw_data` (see [collecting.md](../docs/collecting.md)); the order of the steps is in [training.md](../docs/training.md).

From the repository root:

```powershell
pip install -r model/requirements.txt
```

| Script | Does |
|---|---|
| `general.py` | The forecast model for the device: `forecast_model.h`, `forecast.tflite` |
| `valve.py` | The valve model from real records: `valve_model.h`, `valve.tflite` |
| `forecast.py`, `improve.py` | Studies behind the forecast model; files in `output/per_horizon/` |
| `score.py` | Scores `forecast.tflite` on new data |
| `controller.py`, `calibrate.py`, `quantize.py` | Controllers trained on simulated rooms, and their int8 versions |

## Controller for any room

`controller.py` trains a valve controller on **simulated** floor heated rooms, so it uses no household history.

```powershell
python model/controller.py
```

| Model | Inputs (raw values) | Output |
|---|---|---|
| `controller.tflite` | outdoor °C, solar W/m², room °C, target °C | valve 0 to 1 |
| `controller_need.tflite` | the same, plus heating need | valve 0 to 1 |

**Heating need** is the average valve opening divided by the average indoor-outdoor difference (at least 3 °C) over about 2 days. A low value means an efficient room. The device computes it from its own output.

Results on 2000 unseen simulated rooms (mean distance to target, share of time within 0.5 °C, one training seed):

| Controller | Error °C | Within 0.5 °C | Valve travel per day |
|---|---|---|---|
| tanh 0.70 | 0.961 | 48 % | 2.30 |
| tanh 2.0 | 0.896 | 55 % | 4.05 |
| PI | 0.874 | 55 % | 1.91 |
| network, 4 inputs | 0.899 | 56 % | 4.71 |
| network + heating need | 0.822 | 59 % | 1.93 |
| network + history | 0.816 | 62 % | 9.46 |

These are simulation results. Nothing has been tested in a real room.

## Quantization

`quantize.py` makes int8 `.espdl` files for ESP-DL from the controller with heating need. It needs `esp-ppq`, `onnx` and `torch`.

```powershell
python model/quantize.py
```

| Version | Error °C | Within 0.5 °C |
|---|---|---|
| float32 | 0.822 | 58.5 % |
| int8 | 0.819 | 58.9 % |
| int8 + TQT | 0.820 | 58.9 % |
| int8 + QAT | 0.822 | 58.8 % |

The differences are too small to matter: plain int8 is enough for this network. The int8 results are simulated on the PC, not run on a chip.

The `.espdl` models take **scaled features**, not raw values: `(target-room)/2`, `(room-21)/3`, `(outdoor-7)/10`, `solar/500`, `need*50`.

## Forecast on real data

```powershell
python model/general.py
```

One model for 1 to 48 hours ahead, from `data/training/real_1min.parquet`: 30 features in, six temperature changes out, 8.8 % better than assuming no change on 2025/26 onwards. See [the study](../docs/model-study.md).

## Valve model from real data

```powershell
python model/valve.py
```

Present values only: outdoor °C, solar W/m², room °C, target °C, to a valve opening. In C++: `thermal_valve::valve_opening(outdoor, solar, room, target)` from `model/output/valve_model.h`.

It learns from hindsight on the recorded data: the applied opening, corrected by how far the room was from 0.25 °C below target one hour later. The applied openings are calculated from the control formulas, as they were not recorded.

Tested in simulated rooms only:

| Controller | Mean error °C | Within 0.5 °C | Above target on average | Valve travel per day |
|---|---|---|---|---|
| This model | 0.97 | 52 % | +0.13 °C | 1.62 |
| tanh 0.70 | 0.98 | 48 % | +0.07 °C | 1.16 |
| PI | 0.91 | 55 % | +0.29 °C | 1.06 |

It opens about 1 % at target, 10 % when 0.25 °C too cold, 44 % at 0.5 °C and 98 % at 1 °C. The weather changes the result little. A steeper version without the margin kept more time within 0.5 °C (55 %) but ran 0.36 °C warm. See [the study](../docs/valve-study.md). Simulated results from `controller.py` above use other rooms and are not comparable with this table.
