# Raw data conversion

Turns per-minute CSV files into one table of real measurements.

```powershell
python tools/raw_convert/convert_raw.py
```

## Input

`data/raw_data/`, files without header, two columns (UTC time, value), as `.csv` or `.csv.gz` (`pack_raw.py` makes the compressed copies):
`<room>_temperature.csv`, `<room>_target_temperature.csv`, `outdoor_temperature.csv`, `solar_radiation.csv`, `heating_circuit_input_temp.csv`.

## Output

`data/real/rooms_15min.csv`, one row per room and 15 minutes, heating months only.

| Column | Meaning |
|---|---|
| `time` | UTC, start of the step |
| `room_name`, `season` | Room and heating season |
| `outdoor`, `solar`, `room`, `target` | The four controller inputs |
| `valve` | 0 to 1, **calculated** with the formula in use at the time, not measured |
| `formula` | `linear` before October 2024, `(target - room + 1) / 2` in steps of 0.1; then `tanh`, `tanh(0.70 * (target - room))` |
| `need` | Heating need: average valve per degree of indoor-outdoor difference |
| `supply` | Water supply temperature, empty before December 2024 |

Days on which a measurement never changes are removed, as they are filled gaps.

## What this data can and cannot do

`valve` is a function of `target` and `room`, so a model trained on it only learns those formulas. Use the table for real weather and real room behaviour, for example to check that the simulator of `model/controller.py` is realistic.

## Training data (real measurements only)

```powershell
python tools/raw_convert/make_training_data.py
```

Writes `data/training/real_1min.parquet`: one row per room and minute, heating months. Floor heating reacts up to about 2 days late, so each row covers that span. It has no valve column, nothing simulated and nothing calculated from a control formula.

| Columns | Meaning |
|---|---|
| `outdoor`, `solar`, `room`, `target`, `supply`, `return` | Now |
| `room_1h_ago` ... `room_48h_ago` | Room temperature 1, 3, 6, 12, 24 and 48 hours ago |
| `<signal>_mean_<a>_<b>h` | Average between `a` and `b` hours ago: 0-3, 3-12, 12-24, 24-48 |
| `room_in_1h` ... `room_in_48h` | Measured room temperature 1, 3, 6, 12, 24 and 48 hours later |

`supply` and `return` are empty before December 2024, and a longer lookahead is empty where the data has a gap.

Neighbouring minutes are nearly identical, so split training and test data by season, never by row.
