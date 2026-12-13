#!/usr/bin/env python3
"""Score the exported forecast model on data it was not trained on.

Add new files to data/raw_data, rebuild the table, then run:
    python tools/raw_convert/make_training_data.py
    python model/score.py --since 2026-12-01

The model is model/output/forecast.tflite, written by general.py.
"""
import argparse
import json

import numpy as np
import pandas as pd
from ai_edge_litert.interpreter import Interpreter

import forecast as f


def predict(path, inputs):
    interpreter = Interpreter(model_path=str(path))
    interpreter.allocate_tensors()
    into = interpreter.get_input_details()[0]["index"]
    out = interpreter.get_output_details()[0]["index"]
    result = np.empty((len(inputs), len(f.HOURS)), "float32")
    for i, row in enumerate(inputs):
        interpreter.set_tensor(into, row[None])
        interpreter.invoke()
        result[i] = interpreter.get_tensor(out)[0]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--since", default="2025-10-01", help="first day scored (UTC)")
    parser.add_argument("--data", default=f.ROOT / "data" / "training" / "real_1min.parquet")
    parser.add_argument("--models", type=f.Path, default=f.ROOT / "model" / "output")
    args = parser.parse_args()

    names = json.loads((args.models / "forecast_report.json").read_text())["inputs"]
    features, change, _, _ = f.load(args.data)
    time = pd.read_parquet(args.data, columns=["time"])["time"]
    time = time[time.dt.minute % 15 == 0]
    used = (time >= pd.Timestamp(args.since, tz="UTC")).to_numpy()
    if not used.any():
        raise SystemExit(f"No data since {args.since}; the table ends on {time.max().date()}")
    inputs, truth = features[names].to_numpy("float32")[used], change[used]
    print(f"{used.sum()} samples from {time[used].min().date()} to {time[used].max().date()}\n")
    print(f"{'ahead':>6} {'model':>8} {'no change':>10} {'difference':>11}")
    ratios = []
    outputs = predict(args.models / "forecast.tflite", inputs)
    for j, hours in enumerate(f.HOURS):
        known = ~np.isnan(truth[:, j])
        if not known.any():
            continue
        error = np.abs(outputs[known, j] - truth[known, j]).mean()
        none = np.abs(truth[known, j]).mean()
        ratios.append(error / none)
        print(f"{hours:4} h {error:8.3f} {none:10.3f} {100 * (error / none - 1):+10.1f} %")
    print(f"\nOverall: {100 * (np.mean(ratios) - 1):+.1f} % compared with 'no change'")


if __name__ == "__main__":
    main()
