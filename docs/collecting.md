# Collecting data

The data comes from the files in `data/raw_data/`. This page gives their format and how to turn them into training data. What each signal is for, and the traps to avoid, are in [data.md](data.md).

Start early: floor heating is slow, and only the heating months count (October to April).

## What to record

| Signal | Source with [floor-heating-controller](https://github.com/nliaudat/floor-heating-controller) | Without it |
|---|---|---|
| Room temperature, per zone | `current_temperature` of the `climate` entity | Forecast impossible |
| Target temperature, per zone | `temperature` of the `climate` entity | Comfort cannot be judged |
| Valve opening, per channel | `current_position` of the `cover` entity `CH1` to `CH8` | A model cannot choose the heating |
| Water supply and return | the two DS18B20 probes on the circuit | Weaker forecast |
| Outdoor temperature | a probe or a weather service | Forecast impossible |
| Solar radiation, W/m² | a weather service | Required by the scripts |

The valve position is what the controller believes, from motor run time and end stops. It is not a measured flow.

Also write down what changes over time: the control curve and its settings, renamed entities, replaced sensors, holidays, work on the house. It cannot be recovered from the numbers later.

## Raw files

One file per signal in `data/raw_data/`, **without a header line**, two columns: UTC time and value.

```text
2026-01-15 06:00:00,21.4
2026-01-15 06:01:00,21.4
```

No script of this repository writes these files. They hold one value per minute, and all must exist:

| File | Content |
|---|---|
| `<room>_temperature.csv` | °C |
| `<room>_target_temperature.csv` | °C |
| `outdoor_temperature.csv` | °C |
| `solar_radiation.csv` | W/m² |
| `heating_circuit_input_temp.csv` | supply water, °C |
| `heating_circuit_output_temp.csv` | return water, °C |

The room names are listed in `ROOMS` at the top of `tools/raw_convert/convert_raw.py`: change it for another home. `tools/analysis/measure_inertia.py` has its own list.

Do not fill gaps when adding data. A day on which a signal never changes is treated as filled and removed (targets excepted).

**There are no valve positions**, so no model trained on this data can say what another valve opening would do.

## Build the training tables

From the repository root:

```powershell
python tools/raw_convert/make_training_data.py
```

This writes `data/training/real_1min.parquet`, used by the forecast.

```powershell
python tools/raw_convert/convert_raw.py
```

This writes `data/real/rooms_15min.csv`, used by `calibrate.py`. Its valve column is calculated from the control formulas of this home (`TANH_SINCE` and `--steepness` in the script): adapt them to yours.

Both are described in [tools/raw_convert](../tools/raw_convert/README.md).

## Check the data

Before training:

1. The row count and first and last date printed per room match what you expect.
2. No winter is missing or mostly empty.
3. Plot a few weeks: no steps after a sensor change, no flat stretches, no impossible values.

```powershell
python tools/analysis/measure_inertia.py
```

This shows how slowly your rooms react ([background](floor-heating-inertia.md)).

## Record the effect of the valve

This needs valve openings, which `data/raw_data` does not hold: they would have to be recorded first. Under normal control, the valve opens because the room is cold, so records alone cannot say what opening it does. To learn that, vary the openings on purpose:

- One zone, for several weeks in the heating season.
- A different opening every day or two, since the floor reacts over many hours. Choose it from a random list, not from the weather.
- Stay within comfortable limits, and stop the test if the room leaves them.
- Keep the normal control on the other zones, and record the dates.

This has not been tried yet with this project.

## Privacy

The records show when people are home. This repository publishes [one house's measurements](../data/README.md) on purpose: `data/raw_data/*.csv.gz` is the only part of `data/` that Git includes. With your own data, do not push it to a public copy unless you mean to. Never put addresses or tokens in a file of this repository.

To refresh the published files after adding data:

```powershell
python tools/raw_convert/pack_raw.py
```
