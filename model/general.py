#!/usr/bin/env python3
"""The forecast model used on the device: one model, all the times ahead at once.

Input: the 30 features of forecast.py. Output: the temperature change in °C after
1, 3, 6, 12, 24 and 48 hours. Five small networks are trained and merged into one,
as improve.py found best. Training and test winters are the same as there.

Writes to model/output/:
    forecast_model.h   the model as plain C++, what the ESPHome package runs
    forecast.tflite    the same model, input [1, 30], output [1, 6]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import forecast as f
import improve

TRAIN = ["2022-23", "2023-24", "2024-25"]
TEST = ["2025-26", "2026-27"]
CONFIG = {"groups": improve.BASE, "hidden": (16, 8)}


def raw_layers(predict):
    """Weights with the input and output scaling folded in: raw features to °C."""
    model, mean, std, scale = predict.parts
    layers = [(m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy())
              for m in model if isinstance(m, torch.nn.Linear)]
    weight, bias = layers[0]
    layers[0] = (weight / std, bias - weight @ (mean / std))
    weight, bias = layers[-1]
    layers[-1] = (weight * scale[:, None], bias * scale)
    return [(w.astype("float32"), b.astype("float32")) for w, b in layers]


def write_header(layers, path, namespace="thermal",
                 comment="change[k]: expected temperature change in °C after 1, 3, 6, 12, 24 and 48 hours."):
    def array(name, values):
        numbers = ", ".join(f"{v:.8e}f" for v in values.ravel())
        return f"static const float {name}[{values.size}] = {{{numbers}}};\n"

    inputs = layers[0][0].shape[1]
    sizes = [len(b) for _, b in layers]
    text = ("// Written by model/general.py. Trained on private data: do not publish.\n"
            f"#pragma once\n\nnamespace {namespace} {{\n\n"
            f"static const int INPUTS = {inputs};\nstatic const int OUTPUTS = {sizes[-1]};\n\n")
    for i, (weight, bias) in enumerate(layers):
        text += array(f"WEIGHT_{i}", weight) + array(f"BIAS_{i}", bias)
    text += f"""
inline void layer(const float *weight, const float *bias, const float *in, int n_in,
                  float *out, int n_out, bool relu) {{
  for (int o = 0; o < n_out; o++) {{
    float sum = bias[o];
    for (int i = 0; i < n_in; i++)
      sum += weight[o * n_in + i] * in[i];
    out[o] = relu && sum < 0 ? 0 : sum;
  }}
}}

// {comment}
inline void predict(const float *features, float *change) {{
  float first[{sizes[0]}], second[{sizes[1]}];
  layer(WEIGHT_0, BIAS_0, features, {inputs}, first, {sizes[0]}, true);
  layer(WEIGHT_1, BIAS_1, first, {sizes[0]}, second, {sizes[1]}, true);
  layer(WEIGHT_2, BIAS_2, second, {sizes[1]}, change, {sizes[2]}, false);
}}

}}  // namespace {namespace}
"""
    path.write_text(text, encoding="utf-8")


def write_tflite(layers, path):
    import keras
    import tensorflow as tf

    n = layers[0][0].shape[1]
    net = keras.Sequential([keras.Input((n,))] + [
        keras.layers.Dense(len(b), activation="relu" if i < 2 else None)
        for i, (_, b) in enumerate(layers)])
    for layer, (weight, bias) in zip(net.layers, layers):
        layer.set_weights([weight.T, bias])
    concrete = tf.function(lambda v: net(v)).get_concrete_function(tf.TensorSpec([1, n], tf.float32))
    path.write_bytes(tf.lite.TFLiteConverter.from_concrete_functions([concrete], net).convert())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=f.ROOT / "model" / "output")
    args = parser.parse_args()
    torch.set_num_threads(6)

    data = improve.Data(15)
    members = []
    for seed in range(1, 6):
        predict, x = improve.run(data, CONFIG, TRAIN, seed)
        members.append(predict)
        print(f"  network {seed} of 5 trained", flush=True)
    predict = improve.merge(members)
    names = data.inputs(CONFIG["groups"])[0]

    test = np.isin(data.season, TEST)
    truth = data.change[test]
    error = f.mae(predict(x[test]), truth)
    none = f.mae(np.zeros_like(truth), truth)
    print(f"\n{'ahead':>6} {'model':>8} {'no change':>10} {'difference':>11}")
    for hours, e, n in zip(f.HOURS, error, none):
        print(f"{hours:4} h {e:8.3f} {n:10.3f} {100 * (e / n - 1):+10.1f} %")
    print(f"\nOverall: {100 * (np.mean(error / none) - 1):+.1f} % compared with 'no change'")

    args.out.mkdir(parents=True, exist_ok=True)
    layers = raw_layers(predict)
    write_header(layers, args.out / "forecast_model.h")
    write_tflite(layers, args.out / "forecast.tflite")
    report = {"inputs": names, "outputs_hours": f.HOURS,
              "test_error": [float(e) for e in error]}
    (args.out / "forecast_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Written to {args.out}")


if __name__ == "__main__":
    main()
