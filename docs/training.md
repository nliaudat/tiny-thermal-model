# Training

From the data to a model file. Build the data first: see [collecting.md](collecting.md). All commands run from the repository root.

## Set up

Tested with Python 3.12 on a PC, without a GPU. There, building the tables and `forecast.py` took about a minute each, `calibrate.py` and `quantize.py` about 3 minutes, and `controller.py` 20 minutes.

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
| The forecast model for the device | `general.py` | the same | No |
| Valve model from real records | `valve.py` | the same | Output |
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

```powershell
python model/general.py
```

`general.py` writes the model the device uses, one for all six times ahead: `forecast_model.h` and `forecast.tflite`.

`forecast.py` compares sets of inputs, keeps the best one on the validation winter and exports it. `improve.py` then tries changes on two earlier winters, merges five models of the best one. Both are studies: they write one file per horizon to `model/output/per_horizon/`.

`general.py` has its own fixed choice, in `CONFIG`. If `improve.py` picks another one, change it there.

### Winters

The winters are written in the scripts, not given as options:

| Script | Where | Training | Validation | Test |
|---|---|---|---|---|
| `forecast.py` | `TRAIN`, `VALIDATION`, `TEST` | 2022/23, 2023/24 | 2024/25 | 2025/26 on |
| `improve.py` | `FOLDS`, `main()` | earlier winters | 2023/24, 2024/25 | 2025/26 on |
| `general.py`, `valve.py` | `TRAIN`, `TEST` | 2022/23 to 2024/25 | none (March and April 2025 stop the training) | 2025/26 on |
| `calibrate.py` | `TEST_SEASONS` | the older ones | none | 2025/26 on |

With other data, change them first. `forecast.py` needs at least three winters, the last one for the test, and its two extra comparisons (water temperatures, "latest winter added") name `2024-25` and two dates of 2025: adapt or remove them. It also turns times into `Europe/Zurich` for the time of day.

## Valve model

```powershell
python model/valve.py
```

Trains on the recorded winters with the hindsight correction, searches the correction settings in simulated rooms, and writes `valve_model.h` and `valve.tflite`. The settings tried are `AHEAD`, `GAINS`, `MARGINS` and `MAX_OFFSET` in the script; `TANH_SINCE` and the formulas in `records()` belong to this home. See [valve-study.md](valve-study.md).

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
- A simulated result says nothing certain about a real room.

Results so far: [model-study.md](model-study.md), [valve-study.md](valve-study.md) and [model/README.md](../model/README.md).

## Each new winter

1. Add the new records and rebuild the tables.
2. First score the existing model on the new winter: it is the only untouched test.
3. Then move that winter into training and train again.

For step 2, after rebuilding the tables, score the forecast model. Give the first day of the new data:

```powershell
python model/score.py --since 2026-12-01
```

It compares `forecast.tflite` with "no change". Options: `--data`, `--models`.
