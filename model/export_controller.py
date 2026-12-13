#!/usr/bin/env python3
"""Write the controller with heating need as plain C++, for the device.

Run controller.py first. Writes model/output/controller_need.h with
thermal_need::valve_opening(outdoor, solar, room, target, need).
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import controller as c


def layers_of(path):
    """Weights taking the raw values: the feature formulas are folded into layer one."""
    model = c.network(c.INPUTS["need"])
    model.load_state_dict(torch.load(path, weights_only=True))
    layers = [(m.weight.detach().numpy().astype("float64"), m.bias.detach().numpy().astype("float64"))
              for m in model if isinstance(m, torch.nn.Linear)]
    # features = matrix @ [outdoor, solar, room, target, need] + offset
    matrix = np.array([[0, 0, -0.5, 0.5, 0],
                       [0, 0, 1 / 3, 0, 0],
                       [0.1, 0, 0, 0, 0],
                       [0, 1 / 500, 0, 0, 0],
                       [0, 0, 0, 0, 50]])
    offset = np.array([0, -7, -0.7, 0, 0])
    weight, bias = layers[0]
    layers[0] = (weight @ matrix, bias + weight @ offset)
    return layers


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", type=Path, default=c.OUTPUT)
    args = parser.parse_args()
    layers = layers_of(args.models / "controller_need.pt")

    lines = ["// Written by model/export_controller.py. Trained on simulated rooms.",
             "#pragma once", "#include <cmath>", "", "namespace thermal_need {", ""]
    for i, (weight, bias) in enumerate(layers):
        for name, values in ((f"WEIGHT_{i}", weight), (f"BIAS_{i}", bias)):
            numbers = ", ".join(f"{v:.8e}f" for v in values.ravel())
            lines.append(f"static const float {name}[{values.size}] = {{{numbers}}};")
    lines.append("""
inline void layer(const float *weight, const float *bias, const float *in, int n_in,
                  float *out, int n_out) {
  for (int o = 0; o < n_out; o++) {
    float sum = bias[o];
    for (int i = 0; i < n_in; i++)
      sum += weight[o * n_in + i] * in[i];
    out[o] = sum;
  }
}

// Valve opening from 0 to 1. need: average opening (0..1) divided by the average
// indoor-outdoor difference in degrees, over about 2 days.
inline float valve_opening(float outdoor, float solar, float room, float target, float need) {
  const float input[5] = {outdoor, solar, room, target, need};
  float first[16], second[16], last;
  layer(WEIGHT_0, BIAS_0, input, 5, first, 16);
  for (float &v : first)
    v = v > 0 ? v : 0;
  layer(WEIGHT_1, BIAS_1, first, 16, second, 16);
  for (float &v : second)
    v = v > 0 ? v : 0;
  layer(WEIGHT_2, BIAS_2, second, 16, &last, 1);
  return 1.0f / (1.0f + expf(-last));
}

}  // namespace thermal_need
""")
    path = args.models / "controller_need.h"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Written to {path}")


if __name__ == "__main__":
    main()
