#!/usr/bin/env python3
"""Convert the raw per-minute CSV files into one training table.

Input: data/raw_data/*.csv, two columns without header (UTC time, value).
Output: data/real/rooms_15min.csv, one row per room and 15 minutes.

The valve column is calculated, not measured, with the formula in use at the time,
both limited to 0..1:
    before October 2024:  valve = (target - room + 1) / 2, in steps of 0.1
                          (target is the midpoint of the low and high targets)
    from October 2024:    valve = tanh(steepness * (target - room))
A model trained on it learns these formulas, not how a room reacts to heating.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ROOMS = ["bathroom", "bedroom", "dining", "office"]
HEATING_MONTHS = [10, 11, 12, 1, 2, 3, 4]
STEP = "15min"
PER_DAY = 96
NEED_MEMORY = 2 * PER_DAY  # same averaging as model/controller.py
TANH_SINCE = pd.Timestamp("2024-10-01", tz="UTC")


def read(folder, name):
    """One signal at 15 minute steps. Days without any change are filled gaps: removed."""
    path = folder / f"{name}.csv"
    if not path.exists():  # the published copy is compressed
        path = folder / f"{name}.csv.gz"
    series = pd.read_csv(path, header=None, names=["time", name],
                         parse_dates=["time"], index_col="time")[name]
    series = pd.to_numeric(series, errors="coerce").dropna()
    series = series[~series.index.duplicated()].sort_index().tz_localize("UTC")
    if not name.endswith("target_temperature"):  # a target can stay the same for weeks
        daily = series.resample("D").nunique()
        flat = daily.index[daily <= 1]
        series = series[~series.index.floor("D").isin(flat)]
    how = "last" if name.endswith("target_temperature") else "mean"
    return series.resample(STEP).agg(how)


def heating_need(table):
    """Average valve opening per degree of indoor-outdoor difference, over about 2 days.

    The value at each step uses the steps before it only. It restarts after a gap of
    more than a day, and the first 4 days after a restart are not usable.
    """
    keep = 1 - 1 / NEED_MEMORY
    need = np.full(len(table), np.nan)
    effort = demand = 0.0
    previous, count = None, 0
    for i, (time, valve, difference) in enumerate(
            zip(table.index, table["valve"], table["room"] - table["outdoor"])):
        if previous is None or time - previous > pd.Timedelta("1D"):
            effort, demand, count = 0.2, difference, 0
        if count >= 4 * PER_DAY:
            need[i] = effort / max(demand, 3)
        effort = keep * effort + (1 - keep) * valve
        demand = keep * demand + (1 - keep) * difference
        previous, count = time, count + 1
    return need


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "raw_data")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "real" / "rooms_15min.csv")
    parser.add_argument("--steepness", type=float, default=0.70)
    args = parser.parse_args()

    outdoor = read(args.raw, "outdoor_temperature")
    solar = read(args.raw, "solar_radiation")
    supply = read(args.raw, "heating_circuit_input_temp")
    tables = []
    for room in ROOMS:
        table = pd.concat({
            "outdoor": outdoor,
            "solar": solar,
            "room": read(args.raw, f"{room}_temperature"),
            "target": read(args.raw, f"{room}_target_temperature"),
        }, axis=1)
        table["target"] = table["target"].ffill(limit=PER_DAY)
        table = table.dropna()
        difference = table["target"] - table["room"]
        linear = table.index < TANH_SINCE
        valve = np.where(linear, np.round((difference + 1) / 2 / 0.1) * 0.1,
                         np.tanh(args.steepness * difference))
        table["valve"] = np.clip(valve, 0, 1)
        table["formula"] = np.where(linear, "linear", "tanh")
        table["need"] = heating_need(table)
        table["supply"] = supply.reindex(table.index)  # empty before December 2024
        table = table[table.index.month.isin(HEATING_MONTHS)].dropna(subset=["need"])
        table.insert(0, "season", [f"{t.year - (t.month < 8)}-{(t.year - (t.month < 8) + 1) % 100:02d}"
                                   for t in table.index])
        table.insert(0, "room_name", room)
        tables.append(table)
        print(f"{room:10} {len(table):7} rows  {table.index[0].date()} -> {table.index[-1].date()}")

    result = pd.concat(tables)
    result.index.name = "time"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, float_format="%.5g", date_format="%Y-%m-%dT%H:%M:%SZ")
    print(f"\n{len(result)} rows written to {args.out}")


if __name__ == "__main__":
    main()
