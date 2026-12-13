#!/usr/bin/env python3
"""Does the forecast get better when it knows the recorded valve openings?

Same features, network and winters as general.py, once without and once with the past
openings of the room's own valve. Only openings up to the moment of the prediction are
used: what the valve will do later is not an input.

The openings are recorded from 2024-04-20 (data/raw_data/ch<n>_valve_position.csv).
Older samples get zeros and a flag saying that the openings are unknown.
"""
import numpy as np
import pandas as pd
import torch

import forecast as f
import improve

CHANNEL = {"bathroom": 8, "bedroom": 7, "dining": 4, "office": 6}
WINDOWS = [(0, 3), (3, 12), (12, 24), (24, 48)]  # hours ago
TEST = ["2025-26", "2026-27"]
SEEDS = range(1, 6)


def valve_features():
    """Present and past average opening (0 to 1) for every sample of the training table."""
    rows = pd.read_parquet(improve.DATA, columns=["time", "room_name"])
    rows = rows[rows.time.dt.minute % 15 == 0].reset_index(drop=True)
    pieces = []
    for room, part in rows.groupby("room_name", sort=False):
        raw = pd.read_csv(f.ROOT / "data" / "raw_data" / f"ch{CHANNEL[room]}_valve_position.csv",
                          header=None, names=["time", "v"], parse_dates=["time"], index_col="time")["v"]
        # one minute late, so that nothing written after the prediction time is used
        opening = (raw.tz_localize("UTC") / 100).asfreq("1min").shift(1)
        columns = {"valve_now": opening}
        for near, far in WINDOWS:
            minutes = 60 * (far - near)
            columns[f"valve_{near}_{far}h"] = opening.rolling(
                minutes, min_periods=int(0.8 * minutes)).mean().shift(60 * near)
        at = pd.DataFrame(columns).reindex(part.time)
        pieces.append(at.set_index(part.index))
    valves = pd.concat(pieces).sort_index()
    valves["valve_known"] = valves.notna().all(axis=1)
    return valves.fillna(0).astype("float32")


def train(data, names, x, seasons, seed):
    used = np.isin(data.season, seasons)
    stop = (data.season == seasons[-1]) & np.isin(data.month, [3, 4])
    fit = used & ~stop
    return f.network(x[fit], data.change[fit], x[stop], data.change[stop], seed, hidden=(16, 8))


def main():
    torch.set_num_threads(6)
    data = improve.Data(15)
    valves = valve_features()
    base = data.inputs(improve.BASE)[1]
    with_valves = np.hstack([base, valves.to_numpy("float32")])

    test = np.isin(data.season, TEST)
    truth = data.change[test]
    zero = f.mae(np.zeros_like(truth), truth)
    print(f"test samples {test.sum()}, with valve data {100 * valves.valve_known[test].mean():.1f} %")

    for title, seasons in [("trained on 2022-23 to 2024-25", ["2022-23", "2023-24", "2024-25"]),
                           ("trained on 2024-25 only", ["2024-25"])]:
        print(f"\n{title}   (mean error °C, 5 networks merged)")
        print(f"{'':16}" + "".join(f"{h:>6} h " for h in f.HOURS) + "  vs no change   single networks")
        print(f"{'no change':16}" + "".join(f"  {v:.3f} " for v in zero))
        for label, x in [("without valves", base), ("with valves", with_valves)]:
            members = [train(data, None, x, seasons, seed) for seed in SEEDS]
            merged = improve.merge(members)(x[test])
            single = [100 * (np.mean(f.mae(m(x[test]), truth) / zero) - 1) for m in members]
            error = f.mae(merged, truth)
            print(f"{label:16}" + "".join(f"  {v:.3f} " for v in error)
                  + f"  {100 * (np.mean(error / zero) - 1):+7.1f} %    {min(single):+.1f} to {max(single):+.1f} %")
            for season in TEST:  # each test winter on its own
                mask = data.season[test] == season
                none = f.mae(np.zeros_like(truth[mask]), truth[mask])
                print(f"{'':16}  {season}: {100 * (np.mean(f.mae(merged[mask], truth[mask]) / none) - 1):+.1f} %")


if __name__ == "__main__":
    main()
