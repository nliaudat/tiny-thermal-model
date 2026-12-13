#!/usr/bin/env python3
"""Every controller of this repository against linear, tanh and PI, under identical conditions.

All of them drive the same simulated floor heated rooms (the room model of
controller.py) with the same weather and targets. Two kinds of weather:
    synthetic   random winters, with night setback in half of the rooms
    measured    outdoor temperature, sun and targets of 2025/26 onwards, from data/

Run controller.py, calibrate.py and valve.py first: their models are read from
model/output/. The linear formula is that of heating_channel_linear.yaml in
floor-heating-controller; this home used it until September 2024.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import calibrate
import controller as c

SEEDS = [31, 32, 33]
ROOMS = 1000
DAYS = 14  # after the 4 days under PI that settle each room


def from_header(path):
    """The valve model exactly as the device runs it: read from valve_model.h."""
    text = path.read_text(encoding="utf-8")
    arrays = {name: np.array([float(v.rstrip("f")) for v in body.split(",")], "float32")
              for name, body in re.findall(r"float (\w+)\[\d+\] = \{([^}]*)\};", text)}
    layers = []
    for i in range(3):
        bias = arrays[f"BIAS_{i}"]
        layers.append((torch.from_numpy(arrays[f"WEIGHT_{i}"].reshape(len(bias), -1)),
                       torch.from_numpy(bias)))

    def control(observation, state):
        x = torch.stack(observation[:4], dim=1)  # outdoor, solar, room, target
        for i, (weight, bias) in enumerate(layers):
            x = x @ weight.T + bias
            if i < len(layers) - 1:
                x = torch.relu(x)
        return torch.clamp(x[:, 0], 0, 1)
    return control


def saved(path, variant):
    model = c.network(c.INPUTS[variant])
    model.load_state_dict(torch.load(path, weights_only=True))
    model.eval()
    return c.neural(model, variant)


def linear_formula(observation, state):
    return torch.clamp(torch.round((observation[3] - observation[2] + 1) / 2, decimals=1), 0, 1)


def measured_weather(data, seed):
    blocks = calibrate.segments(data, sorted(data.room_name.unique()), calibrate.TEST_SEASONS)
    generator = torch.Generator().manual_seed(seed)
    _, values = calibrate.windows(blocks, (c.WARMUP_DAYS + DAYS) * c.PER_DAY, ROOMS, generator)
    outdoor, solar, _, target, _ = values.unbind(-1)
    return outdoor, solar, target


@torch.no_grad()
def run(controllers, weather_of):
    results = {name: [] for name in controllers}
    for seed in SEEDS:
        rooms = c.make_rooms(ROOMS, torch.Generator().manual_seed(seed))
        weather = weather_of(seed + 100)
        start = (c.WARMUP_DAYS + 1) * c.PER_DAY
        outdoor, solar, target = (w[start:] for w in weather)
        for name, controller in controllers.items():
            temperature, valve = c.simulate(controller, rooms, weather,
                                            torch.Generator().manual_seed(seed + 200))
            temperature, valve = temperature[start:], valve[start:]
            error = temperature - target
            results[name].append({
                "error": error.abs().mean().item(),
                "within": (error.abs() <= 0.5).float().mean().item(),
                "offset": error.mean().item(),
                "heat": (rooms["h_loss"] * (temperature - outdoor)
                         - rooms["solar"] * solar - rooms["gains"]).mean().item(),
                "travel": (valve[1:] - valve[:-1]).abs().mean().item() * c.PER_DAY})
    return {name: {key: float(np.mean([r[key] for r in runs])) for key in runs[0]}
            for name, runs in results.items()}


def show(title, results):
    base = results["tanh 0.70"]["heat"]
    print(f"\n### {title}\n")
    print("| Controller | Mean error °C | Within 0.5 °C | Above target on average | Heat vs tanh | Valve travel per day |")
    print("|---|---|---|---|---|---|")
    for name, r in results.items():
        print(f"| {name} | {r['error']:.2f} | {100 * r['within']:.0f} % | {r['offset']:+.2f} °C |"
              f" {100 * (r['heat'] / base - 1):+.1f} % | {r['travel']:.2f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", type=Path, default=c.OUTPUT)
    parser.add_argument("--data", type=Path, default=calibrate.DATA)
    args = parser.parse_args()
    out = args.models
    controllers = {
        "tanh 0.70": c.tanh_curve(0.70),
        "tanh 2.0": c.tanh_curve(2.0),
        "PI": c.pi_controller,
        "Linear": linear_formula,
        "Valve model from real records": from_header(out / "valve_model.h"),
        "Simulated-room model, 4 inputs": saved(out / "controller.pt", "basic"),
        "Simulated-room model, with heating need": saved(out / "controller_need.pt", "need"),
        "The same, tuned to this home's rooms": saved(out / "controller_rooms.pt", "need"),
    }
    report = {"synthetic": run(controllers,
                               lambda seed: c.make_weather(ROOMS, c.WARMUP_DAYS + DAYS,
                                                           torch.Generator().manual_seed(seed)))}
    show("Synthetic weather", report["synthetic"])
    data = pd.read_csv(args.data, parse_dates=["time"])
    report["measured"] = run(controllers, lambda seed: measured_weather(data, seed))
    show("Measured weather and targets, 2025/26 onwards", report["measured"])
    (out / "comparison_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
