# InfluxDB import

Exports the heating history from InfluxDB v2 to `data/`, for model training. It only reads from the database and needs nothing but Python 3.

## Use

In PowerShell, from the repository root:

```powershell
$env:INFLUX_URL = "http://your-influxdb:8086"
```

```powershell
$env:INFLUX_TOKEN = "your-read-only-token"
```

```powershell
python tools/influx_import/export_influx.py
```

Options: `--start 2024-04-01`, `--every 5m`, `--out <folder>`. The bucket is `home_assistant`, or `INFLUX_BUCKET` if set.

Edit `ZONES`, `VALVES` and `SHARED` at the top of the script for another installation.

## Output

| File | Contents |
|---|---|
| `data/history_5m.csv` | One row per 5 minutes (UTC, start of the step), one column per signal |
| `data/signals.csv` | Source, number of values and date range of each column |

`data/` is ignored by Git: it is a record of the home.

## Before training

- **Empty cells are not filled.** A valve position is written when it changes, so an empty cell usually means "unchanged": carry the last value forward. Do not do the same across long gaps in temperatures. Solar radiation is not written while it stays at zero, so most of its gaps are nights.
- Temperatures are averages over the step. Targets and valve positions are the last value.
- Valve positions are percentages (0 to 100).
