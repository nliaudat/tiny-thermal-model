# Training

From the data to a model file. Build the data first: see [collecting.md](collecting.md). All commands run from the repository root.

## Set up

Tested with Python 3.12 on a PC, without a GPU.

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS: `source .venv/bin/activate`.

```powershell
pip install -r model/requirements.txt
```

`esp-ppq` and `onnx` are only needed by `quantize.py`.

## Which script

| Goal | Script | Needs | Valve input |
|---|---|---|---|
| Forecast the room temperature | `forecast.py` | `data/training/real_1min.parquet` | No |
| Improve that forecast | `improve.py` | the same | No |
| Forecast for a planned valve opening | `train.py` | `data/history_5m.csv` | Yes |
| Controller learned in simulated rooms | `controller.py` | nothing | Output |
| Adapt that controller to your rooms | `calibrate.py` | `data/real/rooms_15min.csv`, `controller.py` | Output |
| int8 files for ESP-DL | `quantize.py` | `controller.py` | Output |

Everything is written to `model/output/`, which Git ignores. A new run overwrites the previous files: copy the folder to keep them.

## Forecast

```powershell
python model/forecast.py
```

```powershell
python model/improve.py
```

`forecast.py` compares sets of inputs, keeps the best one on the validation winter and exports it. `improve.py` then tries changes on two earlier winters, merges five models of the best one, and **overwrites** the `forecast_<hours>h.tflite` files.

If `improve.py` picks a change that adds inputs, `forecast_report.json` no longer describes the exported files: check `config` in `improve_report.json`.

### Winters

The winters are written in the scripts, not given as options:

| Script | Where | Training | Validation | Test |
|---|---|---|---|---|
| `forecast.py` | `TRAIN`, `VALIDATION`, `TEST` | 2022/23, 2023/24 | 2024/25 | 2025/26 on |
| `improve.py` | `FOLDS`, `main()` | earlier winters | 2023/24, 2024/25 | 2025/26 on |
| `calibrate.py` | `TEST_SEASONS` | the older ones | none | 2025/26 on |

With other data, change them first. `forecast.py` needs at least three winters, the last one for the test, and its two extra comparisons (water temperatures, "latest winter added") name `2024-25` and two dates of 2025: adapt or remove them. It also turns times into `Europe/Zurich` for the time of day.

## Forecast with a valve input

```powershell
python model/train.py --rooms dining,kitchen,living --valves 3,4,5 --val-from 2026-01-01 --test-from 2026-10-01
```

Give the rooms of one thermal zone and their channels. Other options: `--data`, `--horizons 1,3,6`, `--seed`, `--out`.

It needs the valve positions from the [InfluxDB export](collecting.md#b-influxdb-export). It writes `zone_<hours>h.tflite` from the constrained network, which cannot predict a lower temperature for a more open valve, and `report.json`.

## Controller

```powershell
python model/controller.py
```

Trains on simulated rooms. Options: `--iterations` (800), `--seed`, `--out`.

```powershell
python model/calibrate.py
```

Fits the simulated room to each of your rooms, then continues the training of `controller_need` on rooms close to them. Options: `--fit-iterations`, `--tune-iterations`, `--spread`, `--data`, `--models`.

In its output, read the prediction error first: if the fitted room predicts a new winter no better than "no change", do not trust the comparison that follows.

```powershell
python model/quantize.py
```

Makes the int8 `.espdl` files. See [model/README.md](../model/README.md#quantization).

## Judging a result

- Compare with **"no change"**. Rooms are held steady, so a small error in °C alone means little.
- Look at every horizon, not only the mean.
- Run other seeds. A difference smaller than the spread between seeds is noise.
- Choose on validation winters, then look at the test winters. Every further look makes the test score more optimistic.
- With a valve input, check `valve_wrong_way` and `valve_no_effect` in `report.json` before any use for control.
- A simulated result says nothing certain about a real room.

Results so far: [model-study.md](model-study.md) and [model/README.md](../model/README.md).

## Each new winter

1. Add the new records and rebuild the tables.
2. First score the existing model on the new winter: it is the only untouched test.
3. Then move that winter into training and train again.

No script scores a saved model on new data yet: add the new winter to `TEST` and compare before changing `TRAIN`. `forecast.py` trains again from the same data and seed, so the result is close to the previous model, not guaranteed identical.
