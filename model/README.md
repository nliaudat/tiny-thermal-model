# Model

Trains the zone temperature forecast from `data/history_5m.csv` (see [tools/influx_import](../tools/influx_import/README.md)).

## Use

From the repository root:

```powershell
pip install -r model/requirements.txt
```

```powershell
python model/train.py
```

The default zone is the open space (`--rooms dining,kitchen,living --valves 3,4,5`). Other options: `--horizons 1,3,6`, `--val-from`, `--test-from`, `--seed`.

Only October to April is used. Data is split by date: training, then validation from `--val-from`, then test from `--test-from`.

## What is compared

| Name | Meaning |
|---|---|
| no change | The temperature stays as it is |
| linear | Least squares on the same inputs |
| network | Two small layers (16 and 8 neurons) |

For each, the script shows the mean error on the test period, and what the model expects from opening the valve 25 % more. A model that often predicts a lower temperature for a more open valve must not be used for control.

The linear model is a simple stand-in, not yet the physical (RC) model described in [data.md](../docs/data.md).

## Output

`model/output/` (ignored by Git) holds one `zone_<hours>h.tflite` per horizon and `report.json`.

Input `[1, 13]` float32, raw values in the order listed under `features` in `report.json`. Output `[1, 1]`: temperature change in °C.

`valve_planned` is the average opening planned between now and the horizon.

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

`forecast.py` compares inputs and models on `data/training/real_1min.parquet` and exports the chosen one. See [the study](../docs/model-study.md).
