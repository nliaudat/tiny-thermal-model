#!/usr/bin/env python3
"""Build the training table from real measurements only.

Input: data/raw_data/*.csv. Output: data/training/real_1min.parquet, one row per room
and minute of the heating months. Nothing is simulated or calculated from a control
formula, and there is no valve column, as the raw files do not record it.

Floor heating reacts slowly, up to about 2 days. So each row also carries the past
48 hours (values and averages) and the room temperature up to 48 hours later, which is
what a model can learn to predict.
"""
import argparse
from pathlib import Path

import pandas as pd

from convert_raw import HEATING_MONTHS, ROOMS, ROOT

AHEAD_HOURS = [1, 3, 6, 12, 24, 48]
PAST_HOURS = [1, 3, 6, 12, 24, 48]                 # room temperature that long ago
WINDOWS = [(0, 3), (3, 12), (12, 24), (24, 48)]    # averages between hours ago
AVERAGED = ["room", "target", "outdoor", "solar", "supply", "return"]


def read(folder, name):
    """One signal at 1 minute steps, without the days on which it never changes."""
    path = folder / f"{name}.csv"
    if not path.exists():  # the published copy is compressed
        path = folder / f"{name}.csv.gz"
    series = pd.read_csv(path, header=None, names=["time", name],
                         parse_dates=["time"], index_col="time")[name]
    series = pd.to_numeric(series, errors="coerce").dropna()
    series = series[~series.index.duplicated()].sort_index().tz_localize("UTC")
    if not name.endswith("target_temperature"):  # a target can stay the same for weeks
        daily = series.resample("D").nunique()
        series = series[~series.index.floor("D").isin(daily.index[daily <= 1])]
    return series.resample("1min").last()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "raw_data")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "training" / "real_1min.parquet")
    args = parser.parse_args()

    shared = {column: read(args.raw, name) for column, name in [
        ("outdoor", "outdoor_temperature"), ("solar", "solar_radiation"),
        ("supply", "heating_circuit_input_temp"), ("return", "heating_circuit_output_temp")]}
    for column in ("supply", "return"):  # 85 °C is what these probes report on a fault
        shared[column] = shared[column].where(shared[column] < 80)
    tables = []
    for room in ROOMS:
        table = pd.concat({**shared,
                           "room": read(args.raw, f"{room}_temperature"),
                           "target": read(args.raw, f"{room}_target_temperature")}, axis=1)
        table = table.asfreq("1min")
        table["target"] = table["target"].ffill(limit=24 * 60)

        added = {}
        for hours in PAST_HOURS:
            added[f"room_{hours}h_ago"] = table["room"].shift(60 * hours)
        for near, far in WINDOWS:
            minutes = 60 * (far - near)
            for column in AVERAGED:
                # empty unless at least 80 % of the window was measured
                mean = table[column].rolling(minutes, min_periods=int(0.8 * minutes)).mean()
                added[f"{column}_mean_{near}_{far}h"] = mean.shift(60 * near)
        for hours in AHEAD_HOURS:  # a real later measurement, empty across gaps
            added[f"room_in_{hours}h"] = table["room"].shift(-60 * hours)
        table = pd.concat([table, pd.DataFrame(added)], axis=1)

        # The water temperature exists only from December 2024: it may stay empty, and
        # so may the longer lookaheads. Everything else must be complete.
        required = ["outdoor", "solar", "room", "target", f"room_in_{AHEAD_HOURS[0]}h"]
        required += [name for name in added if name.endswith("_ago") or
                     ("_mean_" in name and not name.startswith(("supply", "return")))]
        table = table.dropna(subset=required)
        table = table[table.index.month.isin(HEATING_MONTHS)]
        table.insert(0, "season", [f"{y}-{(y + 1) % 100:02d}"
                                   for y in table.index.year - (table.index.month < 8)])
        table.insert(0, "room_name", room)
        tables.append(table)
        print(f"{room:10} {len(table):8} rows  {table.index[0].date()} -> {table.index[-1].date()}")

    result = pd.concat(tables).rename_axis("time").reset_index()
    numbers = result.select_dtypes("float").columns
    result[numbers] = result[numbers].astype("float32")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.out, index=False, compression="zstd")
    print(f"\n{len(result)} rows written to {args.out} ({args.out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
