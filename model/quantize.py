#!/usr/bin/env python3
"""Quantize the controller to int8 for ESP-DL: plain, with TQT and with QAT, and compare.

TQT (Trained Quantization Thresholds) settings follow nliaudat/digit_recognizer,
config/quantization.py, target esp32. Run model/controller.py first.

QAT (Quantization Aware Training) continues the training with int8 rounding simulated,
on 8 bits and all layers as in digit_recognizer, before the same quantization.

The network is quantized on its scaled features, not on the raw values: an int8
input has one scale for all values, and solar radiation (0 to 800) would erase the
heating need (0 to 0.05). The device computes the features before the model.
"""
import argparse
import copy
import logging
from pathlib import Path

import torch
from esp_ppq import QuantizationSettingFactory
from esp_ppq.api import espdl_quantize_onnx
from esp_ppq.executor import TorchExecutor

import controller as c

VARIANT = "need"


def fake_int8(x):
    """Round as ESP-DL does (one power of two scale), keeping the gradient."""
    peak = x.detach().abs().max().clamp(min=1e-8)
    scale = 2.0 ** torch.ceil(torch.log2(peak / 127))
    rounded = torch.clamp(torch.round(x / scale), -128, 127) * scale
    return x + (rounded - x).detach()


class FakeQuantized(torch.nn.Module):
    """The same layers, with weights and activations rounded to int8."""

    def __init__(self, model):
        super().__init__()
        self.layers = model

    def forward(self, x):
        x = fake_int8(x)
        for layer in self.layers:
            if isinstance(layer, torch.nn.Linear):
                x = fake_int8(torch.nn.functional.linear(x, fake_int8(layer.weight), layer.bias))
            else:
                x = fake_int8(layer(x))
        return x


def calibration_samples(model, count, seed=7):
    """Features as they occur when the float controller runs in simulated rooms."""
    seen = []

    def recording(observation, state):
        features = c.features(observation, VARIANT)
        seen.append(features)
        return model(features)[:, 0]

    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        c.simulate(recording, c.make_rooms(64, generator),
                   c.make_weather(64, c.WARMUP_DAYS + 4, generator), generator)
    everything = torch.cat(seen)
    chosen = torch.randperm(len(everything), generator=generator)[:count]
    return [sample[None] for sample in everything[chosen]]


def quantize(onnx_path, espdl_path, samples, tqt):
    setting = QuantizationSettingFactory.espdl_setting()
    setting.tqt_optimization = tqt
    if tqt:
        s = setting.tqt_optimization_setting
        s.steps, s.lr, s.block_size, s.int_lambda, s.gamma = 200, 1e-6, 2, 0.10, 0.01
        s.is_scale_trainable, s.is_weight_trainable = True, False
        s.collecting_device = "cpu"
    graph = espdl_quantize_onnx(
        onnx_import_file=str(onnx_path), espdl_export_file=str(espdl_path),
        calib_dataloader=samples, calib_steps=min(300, len(samples)),
        input_shape=[1, c.INPUTS[VARIANT]], target="c", num_of_bits=8,
        setting=setting, device="cpu", error_report=False, verbose=0)
    executor = TorchExecutor(graph, device="cpu", fp16_mode=False)

    def run(observation, state):
        with torch.no_grad():
            return executor(c.features(observation, VARIANT))[0][:, 0]
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", type=Path, default=c.OUTPUT)
    parser.add_argument("--qat-iterations", type=int, default=200)
    args = parser.parse_args()
    logging.disable(logging.WARNING)

    model = c.network(c.INPUTS[VARIANT])
    model.load_state_dict(torch.load(args.models / "controller_need.pt", weights_only=True))
    model.eval()
    onnx_path = args.models / "controller_need.onnx"
    torch.onnx.export(model, torch.zeros(1, c.INPUTS[VARIANT]), onnx_path,
                      input_names=["features"], output_names=["valve"], opset_version=13,
                      dynamo=False)
    samples = calibration_samples(model, 500)

    print("QAT fine-tuning", flush=True)
    tuned = copy.deepcopy(model)
    c.train(VARIANT, args.qat_iterations, 2, model=FakeQuantized(tuned), lr=1e-3)
    tuned.eval()
    qat_onnx = args.models / "controller_need_qat.onnx"
    torch.onnx.export(tuned, torch.zeros(1, c.INPUTS[VARIANT]), qat_onnx,
                      input_names=["features"], output_names=["valve"], opset_version=13,
                      dynamo=False)
    torch.save(tuned.state_dict(), args.models / "controller_need_qat.pt")

    controllers = {
        "float32": c.neural(model, VARIANT),
        "int8": quantize(onnx_path, args.models / "controller_need_int8.espdl", samples, False),
        "int8 + TQT": quantize(onnx_path, args.models / "controller_need_tqt.espdl", samples, True),
        "int8 + QAT": quantize(qat_onnx, args.models / "controller_need_qat.espdl",
                               calibration_samples(tuned, 500), False),
    }
    results = c.evaluate(controllers)

    print(f"\n{'2000 unseen rooms':18} error  within 0.5  travel/day")
    for name, r in results.items():
        print(f"{name:18} {r['mean_error']:.3f}     {r['within_half_degree']:5.1%}      {r['travel_per_day']:.2f}")
    for name in ("controller_need_int8", "controller_need_tqt", "controller_need_qat"):
        print(f"{name}.espdl: {(args.models / (name + '.espdl')).stat().st_size} bytes")


if __name__ == "__main__":
    main()
