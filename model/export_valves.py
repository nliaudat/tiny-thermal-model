#!/usr/bin/env python3
"""Export the forecast with valve inputs, next to the one without (general.py).

Writes model/output/forecast_valves.tflite, forecast_valves_model.h,
forecast_valves_report.json and docs/forecast-valves-test-vectors.json, then prints the
numbers used to explain the model in docs/forecast-valves-model.md.
"""
import hashlib
import json

import numpy as np
import torch

import forecast as f
import general
import improve
import score
import with_valves as w

TRAIN = ["2022-23", "2023-24", "2024-25"]
OUT = f.ROOT / "model" / "output"
GROUPS = {"present room, outdoor, sun, target": lambda n: n in ("room_level", "outdoor", "solar", "target"),
          "past room temperature": lambda n: n.startswith("past_room"),
          "past target": lambda n: n.startswith("past_target"),
          "past weather": lambda n: n.startswith(("past_outdoor", "past_solar")),
          "clock and season": lambda n: n.startswith("time_"),
          "valve openings": lambda n: n.startswith("valve_")}


def main():
    torch.set_num_threads(6)
    data = improve.Data(15)
    valves = w.valve_features()
    base_names, base = data.inputs(improve.BASE)
    names = base_names + list(valves.columns)
    x = np.hstack([base, valves.to_numpy("float32")])

    members = [w.train(data, None, x, TRAIN, seed) for seed in w.SEEDS]
    predict = improve.merge(members)
    layers = general.raw_layers(predict)
    header = OUT / "forecast_valves_model.h"
    general.write_header(layers, header, namespace="thermal_valves")
    header.write_text(header.read_text(encoding="utf-8").replace("model/general.py", "model/export_valves.py"),
                      encoding="utf-8")
    general.write_tflite(layers, OUT / "forecast_valves.tflite")

    test = np.isin(data.season, w.TEST)
    truth = data.change[test]
    zero = f.mae(np.zeros_like(truth), truth)
    inputs = x[test]
    outputs = score.predict(OUT / "forecast_valves.tflite", inputs)
    if np.abs(outputs - predict(inputs)).max() > 1e-4:
        raise SystemExit("The TFLite model differs from the trained one")
    error = f.mae(outputs, truth)
    overall = lambda p: 100 * (np.mean(f.mae(p, truth) / zero) - 1)

    unknown = inputs.copy()
    unknown[:, len(base_names):] = 0
    without = general.f.mae(predict(unknown), truth)
    sha = hashlib.sha256((OUT / "forecast_valves.tflite").read_bytes()).hexdigest()
    report = {"inputs": names, "outputs_hours": f.HOURS, "test_error": [float(e) for e in error],
              "test_error_openings_unknown": [float(e) for e in without]}
    (OUT / "forecast_valves_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Test vectors: a constant case and a few recorded samples
    constant = np.zeros(len(names), "float32")
    for i, name in enumerate(names):
        if name == "room_level":
            constant[i] = 0.0
        elif name == "outdoor" or name.startswith("past_outdoor"):
            constant[i] = -16.0
        elif name == "target" or name.startswith("past_target"):
            constant[i] = 0.5
        elif name == "solar" or name.startswith("past_solar"):
            constant[i] = 0.2
        elif name.startswith("valve_") and name != "valve_known":
            constant[i] = 0.25
        elif name == "valve_known":
            constant[i] = 1.0
        elif name in ("time_day_cos",):
            constant[i] = -1.0
        elif name == "time_year_sin":
            constant[i] = 0.255353
        elif name == "time_year_cos":
            constant[i] = 0.966848
    cases = [("constant conditions, valve 25 % open", constant)]
    rng = np.random.default_rng(1)
    for i, row in enumerate(rng.choice(len(inputs), 4, replace=False)):
        cases.append((f"recorded sample {i + 1}", inputs[row]))
    vectors = np.stack([c for _, c in cases]).astype("float32")
    results = score.predict(OUT / "forecast_valves.tflite", vectors)
    (f.ROOT / "docs" / "forecast-valves-test-vectors.json").write_text(json.dumps(
        {"model_sha256": sha, "input_names": names, "output_hours": f.HOURS,
         "cases": [{"name": n, "inputs": [round(float(v), 6) for v in vectors[i]],
                    "outputs": [round(float(v), 6) for v in results[i]]}
                   for i, (n, _) in enumerate(cases)]}, indent=1), encoding="utf-8")

    print(f"sha256 {sha}")
    print("error            " + " ".join(f"{e:.3f}" for e in error) + f"   {overall(outputs):+.1f} %")
    print("openings unknown " + " ".join(f"{e:.3f}" for e in without) + f"   {overall(predict(unknown)):+.1f} %")

    print("\nWhat the model relies on: error increase when a group is shuffled between samples")
    for label, wanted in GROUPS.items():
        columns = [i for i, n in enumerate(names) if wanted(n) and n != "valve_known"]
        shuffled = inputs.copy()
        shuffled[:, columns] = inputs[rng.permutation(len(inputs))][:, columns]
        print(f"  {label:36} {100 * (np.mean(f.mae(predict(shuffled), truth) / error) - 1):+6.1f} %")

    print("\nSame situations, only the openings changed: mean predicted change in °C")
    for level in (0.0, 0.5, 1.0):
        forced = inputs.copy()
        forced[:, len(base_names):-1] = level
        print(f"  all openings {100 * level:3.0f} %: " + " ".join(f"{v:+.3f}" for v in predict(forced).mean(0)))


if __name__ == "__main__":
    main()
