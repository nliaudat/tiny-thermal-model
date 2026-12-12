#!/usr/bin/env python3
"""How slowly do the rooms react? Measured from data/raw_data, heating months Nov to Mar."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "raw_convert"))
from make_training_data import read  # noqa: E402

ROOMS = ["bathroom", "bedroom", "dining", "office"]
HOURS = [1, 3, 6, 12, 18, 24, 36, 48]


def main():
    raw = ROOT / "data" / "raw_data"
    signals = {"supply": read(raw, "heating_circuit_input_temp"),
               "outdoor": read(raw, "outdoor_temperature")}
    signals.update({room: read(raw, f"{room}_temperature") for room in ROOMS})
    data = pd.DataFrame(signals).resample("15min").mean()
    data = data[data.index.month.isin([11, 12, 1, 2, 3])]
    data = data.reindex(pd.date_range(data.index[0], data.index[-1], freq="15min"))

    print("Correlation of each temperature with itself, some hours later")
    for name in ROOMS + ["outdoor"]:
        print(f"  {name:9}" + "".join(f"  {h:2} h {data[name].autocorr(h * 4):.2f}" for h in [6, 24, 48, 96]))

    # Warm water in the circuit: supply clearly above the rooms
    on = (data.supply - data[ROOMS].mean(axis=1)) > 6
    quiet = on.astype(float).rolling(48, min_periods=48).sum().shift(1) <= 0  # none for 12 h
    starts = data.index[on & quiet]
    print(f"\nRoom temperature change after heating starts ({len(starts)} starts after 12 h off)")
    for room in ROOMS:
        changes = pd.DataFrame(
            [[data[room].get(t + pd.Timedelta(hours=h), np.nan) - data[room].get(t) for h in HOURS]
             for t in starts], columns=HOURS)
        print(f"  {room:9}" + "".join(f"  {h:2} h {v:+.2f}" for h, v in changes.median().items()))


if __name__ == "__main__":
    main()
