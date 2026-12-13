#!/usr/bin/env python3
"""A model that predicts the valve opening, trained on real data only.

The raw data has no valve readings, and the formulas in use (linear, then tanh) are
what should be improved on. So each example is corrected with hindsight:

    best opening = applied opening + gain * (target - room temperature `ahead` hours later)

A room that ended up too cold should have been opened more, one that ended up too warm
less. The target may be lowered by a small margin in this formula, against running warm. The model sees only what is known at the time.

Whether this controls better cannot be read from recorded data. It is tested in the
room model of controller.py, which is used for scoring only, never for training.

The model sees the present state only: outdoor temperature, solar radiation, room
temperature and target. No history and no clock.

Writes model/output/valve_model.h (plain C++) and valve.tflite, input [1, 4] in raw
values, output the opening (limit it to 0..1).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import controller as c
import forecast as f
import general
import improve

TRAIN = ["2022-23", "2023-24", "2024-25"]
TEST = ["2025-26", "2026-27"]
TANH_SINCE = pd.Timestamp("2024-10-01", tz="UTC")
AHEAD = [1, 3]                 # hours
GAINS = [0.5, 1.0, 2.0]        # opening per °C of later error
MARGINS = [0.0, 0.25, 0.5]     # aim this many °C below target, against running warm
MAX_OFFSET = 0.15              # °C: a chosen setting must average this close to target


def records():
    """Target and room temperature of every 15 minute sample, and the applied opening."""
    d = pd.read_parquet(improve.DATA, columns=["time", "room_name", "room", "target"])
    d = d[d.time.dt.minute % 15 == 0].reset_index(drop=True)
    error = d.target - d.room
    applied = np.where(d.time < TANH_SINCE, np.round((error + 1) / 2, 1), np.tanh(0.7 * error))
    d["applied"] = np.clip(applied, 0, 1).astype("float32")
    return d


def hindsight_labels(d, ahead, gain, margin=0.0):
    later = d[["time", "room_name", "room", "target"]].copy()
    later["time"] = later.time - pd.Timedelta(hours=ahead)
    joined = d[["time", "room_name"]].merge(later, on=["time", "room_name"], how="left")
    error = (joined.target - margin - joined.room).to_numpy("float32")
    return np.clip(d.applied.to_numpy() + gain * error, 0, 1).astype("float32")[:, None]


def raw_inputs(layers):
    """Fold the feature formulas into the first layer: the model then takes raw values.

    The features are room - 21, outdoor - room, solar / 500 and target - room.
    """
    #                    outdoor  solar  room  target
    matrix = np.array([[0, 0, 1, 0],          # room - 21
                       [1, 0, -1, 0],         # outdoor - room
                       [0, 1 / 500, 0, 0],    # solar / 500
                       [0, 0, -1, 1]], "float32")  # target - room
    offset = np.array([-21, 0, 0, 0], "float32")
    weight, bias = layers[0]
    return [(weight @ matrix, bias + weight @ offset)] + layers[1:]


def forward(layers, inputs):
    """What valve_model.h computes, limited to 0..1."""
    for i, (weight, bias) in enumerate(layers):
        inputs = inputs @ weight.T + bias
        if i < len(layers) - 1:
            inputs = np.maximum(inputs, 0)
    return np.clip(inputs[:, 0], 0, 1)


@torch.no_grad()
def simulate(controller, seed, rooms_count=600, days=16):
    """Comfort and heating of a controller in random floor heated rooms."""
    generator = torch.Generator().manual_seed(seed)
    rooms = c.make_rooms(rooms_count, generator)
    outdoor, solar, target = c.make_weather(rooms_count, days, generator)
    steps, warm = days * c.PER_DAY, 4 * c.PER_DAY  # the first days only settle the rooms
    air = target[0] - 2 + 3 * torch.rand(rooms_count, generator=generator)
    slab = air + 3 * torch.rand(rooms_count, generator=generator)
    state, errors, valves, losses = {}, [], [], []
    for k in range(steps):
        if k < warm:
            valve = c.tanh_curve(0.7)((None, None, air, target[k]), state)
        else:
            valve = controller(air, target[k], outdoor[k], solar[k], state)
            errors.append(air - target[k])
            valves.append(valve)
            losses.append(rooms["h_loss"] * (air - outdoor[k]) - rooms["solar"] * solar[k] - rooms["gains"])
        slab, air = c.room_step(rooms, slab, air, valve, outdoor[k], solar[k])
    error, valve = torch.stack(errors), torch.stack(valves)
    return {"mean_error": error.abs().mean().item(),
            "within_half_degree": (error.abs() <= 0.5).float().mean().item(),
            "offset": error.mean().item(),
            "heat": torch.stack(losses).mean().item(),
            "travel_per_day": (valve[1:] - valve[:-1]).abs().mean().item() * c.PER_DAY}


def tanh_controller(air, target, outdoor, solar, state):
    return torch.clamp(torch.tanh(0.7 * (target - air)), 0, 1)


def pi_controller(air, target, outdoor, solar, state):
    return c.pi_controller((None, None, air, target), state)


def model_controller(predict):
    layers = raw_inputs(general.raw_layers(predict))

    def control(air, target, outdoor, solar, state):
        inputs = torch.stack([outdoor, solar, air, target], dim=1).numpy()
        return torch.from_numpy(forward(layers, inputs).astype("float32"))
    return control


def train(data, x, labels, seed, hidden):
    used = np.isin(data.season, TRAIN) & ~np.isnan(labels[:, 0])
    stop = used & (data.season == TRAIN[-1]) & np.isin(data.month, [3, 4])
    fit = used & ~stop
    return f.network(x[fit], labels[fit], x[stop], labels[stop], seed, hidden=hidden, epochs=25)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=f.ROOT / "model" / "output")
    args = parser.parse_args()
    torch.set_num_threads(6)

    data = improve.Data(15)
    names = ["room_level", "outdoor", "solar", "target"]
    x = data.features[names].to_numpy("float32")
    d = records()
    test = np.isin(data.season, TEST)

    print("Choosing the correction, in simulated rooms (selection seed)")
    print(f"  {'ahead':>5} {'gain':>5} {'margin':>6} {'error':>7} {'within 0.5':>11} {'offset':>7} {'travel':>7}")
    scores = {}
    for ahead in AHEAD:
        for gain in GAINS:
            for margin in MARGINS:
                predict = train(data, x, hindsight_labels(d, ahead, gain, margin), 1, (32, 16))
                r = simulate(model_controller(predict), seed=11)
                scores[(ahead, gain, margin)] = r
                print(f"  {ahead:4}h {gain:5.2f} {margin:6.2f} {r['mean_error']:7.3f} {r['within_half_degree']:10.1%}"
                      f" {r['offset']:+7.2f} {r['travel_per_day']:7.2f}", flush=True)
    allowed = [k for k, r in scores.items() if abs(r["offset"]) <= MAX_OFFSET] or list(scores)
    ahead, gain, margin = min(allowed, key=lambda k: scores[k]["mean_error"])
    print(f"Chosen: {ahead} h ahead, gain {gain}, margin {margin} °C")

    labels = hindsight_labels(d, ahead, gain, margin)
    predict = improve.merge([train(data, x, labels, seed, (16, 8)) for seed in range(1, 6)])
    copy_only = train(data, x, hindsight_labels(d, ahead, 0.0), 1, (32, 16))  # no correction

    print("\nTest, other simulated rooms and weather (600 rooms, 12 days)")
    results = {name: simulate(controller, seed=22) for name, controller in [
        ("tanh 0.70", tanh_controller), ("PI", pi_controller),
        ("model copying your formulas", model_controller(copy_only)),
        ("model with hindsight", model_controller(predict))]}
    base = results["tanh 0.70"]["heat"]
    print(f"  {'':30}{'error':>7} {'within 0.5':>11} {'offset':>7} {'heat vs tanh':>13} {'travel/day':>11}")
    for name, r in results.items():
        print(f"  {name:30}{r['mean_error']:7.3f} {r['within_half_degree']:10.1%} {r['offset']:+7.2f}"
              f" {100 * (r['heat'] / base - 1):+12.1f}% {r['travel_per_day']:11.2f}")

    layers = raw_inputs(general.raw_layers(predict))
    args.out.mkdir(parents=True, exist_ok=True)
    header = args.out / "valve_model.h"
    general.write_header(layers, header, "thermal_valve",
                         "Raw values in the order outdoor, solar, room, target. See valve_opening().")
    text = header.read_text(encoding="utf-8").replace("}  // namespace thermal_valve", """
// Valve opening from 0 to 1.
inline float valve_opening(float outdoor, float solar, float room, float target) {
  const float inputs[INPUTS] = {outdoor, solar, room, target};
  float opening;
  predict(inputs, &opening);
  return opening < 0 ? 0 : opening > 1 ? 1 : opening;
}

}  // namespace thermal_valve""")
    header.write_text(text, encoding="utf-8")
    general.write_tflite(layers, args.out / "valve.tflite")

    known = test & ~np.isnan(labels[:, 0])
    rows = d[known]
    outdoor_solar = pd.read_parquet(improve.DATA, columns=["time", "outdoor", "solar"])
    outdoor_solar = outdoor_solar[outdoor_solar.time.dt.minute % 15 == 0]
    raw = np.stack([outdoor_solar.outdoor.to_numpy()[known], outdoor_solar.solar.to_numpy()[known],
                    rows.room.to_numpy(), rows.target.to_numpy()], axis=1).astype("float32")
    output = forward(layers, raw)
    applied = rows.applied.to_numpy()
    real = {"difference_to_hindsight_label": float(np.abs(output - labels[known, 0]).mean()),
            "formula_difference_to_label": float(np.abs(applied - labels[known, 0]).mean()),
            "mean_opening": float(output.mean()), "formula_mean_opening": float(applied.mean())}
    print("\nRecorded test winters:", json.dumps({k: round(v, 3) for k, v in real.items()}))

    print("\nOpening by gap to target (outdoor 2 °C, solar 50 W/m², room 21 °C)")
    gaps = [-1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 2.0]
    grid = np.array([[2, 50, 21, 21 + g] for g in gaps], "float32")
    print("  " + "  ".join(f"{g:+.2f}: {100 * u:.0f} %" for g, u in zip(gaps, forward(layers, grid))))

    report = {"ahead_hours": ahead, "gain": gain, "margin": margin, "inputs": ["outdoor", "solar", "room", "target"],
              "simulation": results, "real": real}
    (args.out / "valve_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
